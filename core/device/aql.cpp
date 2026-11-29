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
#include "fault_marks.h"   /* tp8 loop D157 / D158 */
#include "cwsr_ram.h"     /* tp8 loop D200: lever CWR */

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
#include <set>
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
/* tp8 loop D156 (RADIANCE_AQL_STAMP_LIVE=1 beside RADIANCE_AQL_STAMP; DECODE round 125): a LIVE dispatch issued while a stamped pass is
 * in progress on its card -- a host step's launch between a tape's played stretches (the expert prefetch's / in-layer staging's
 * kernels, a route report's, kvram's ...) -- is stamped too, as seq -1 of that pass with the play index it followed. Unset: as
 * before (a played stretch's dispatches only; those launches showed as gaps). Defined with the stamps below. */
bool stamp_live_on();
bool stamp_live_take(int ord, hsa_signal_t* h, uint64_t* pass, uint32_t* play, uint32_t* records);
void stamp_live_note(int ord, hsa_signal_t h, bool used, uint32_t queue, uint64_t kernel, uint64_t pass, uint32_t play, uint32_t records);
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
    /* Lever CIK (DRAFTER track round 62, RADIANCE_AQL_CIK=1 while lever IKA is on): a self-acquiring kernel whose module was built
     * with the chain-capable IKA entry (libr4d R4D_IKA_CHAIN: exports r4d_ika_chain() = 1) is a chained kernel too: its entry waits
     * on the queue's chain counter when its record is on, every lane adds 1 at its exit -- so its record's unit is LANES. */
    bool        cik = false;
    /* The kernel's code READS the chain record (a chain-capable module's listed kernel, whatever the env): every live dispatch of
     * it writes a record, off unless it chains -- else its exit would act on a record an earlier chained kernel left in the slot
     * (r62e-h: such adds ran the queue counter ahead and let named chained kernels start early). */
    bool        cikcap = false;
};

struct ModuleImage {
    const void* co = nullptr;
    size_t      size = 0;
    std::string err;
    std::unordered_map<std::string, KernelMeta> meta;
    bool        parsed = false;
    /* lever COU (tp8 loop D165): the code object's key (code_key) and its first kernel's name, made once (image_key) */
    uint64_t    key = 0;
    bool        keyed = false;
    std::string first_kernel;
};

/* Lever COU (tp8 loop D165): `im`'s key and first kernel name, hashed once a module image (the caller holds the module's lock):
 * the bytes are hashed at the preload, at bring-up, never on a serving thread's minute line. */
uint64_t image_key(ModuleImage& im) {
    if (!im.keyed && im.co) {
        im.key = code_key(im.co, im.size);
        for (const auto& kv : im.meta)
            if (im.first_kernel.empty() || kv.first < im.first_kernel) im.first_kernel = kv.first;
        if (im.first_kernel.size() > 3 && im.first_kernel.compare(im.first_kernel.size() - 3, 3, ".kd") == 0)
            im.first_kernel.resize(im.first_kernel.size() - 3);
        if (im.first_kernel.size() > 64) im.first_kernel.resize(64);
        im.keyed = true;
    }
    return im.key;
}

struct Module {
    const void* bundle = nullptr;
    std::mutex  mu;
    std::unordered_map<std::string, ModuleImage> image;   /* by isa */
    hsa_executable_t exec[kMaxDevices] = {};
    bool        loaded[kMaxDevices] = {};
    std::string load_err[kMaxDevices];
    /* lever COU (tp8 loop D165; log only): a kernel of this module launched on the card (its first-launch resolve), and the
     * preload left it unloaded there (RADIANCE_AQL_PRELOAD_SKIP) */
    std::atomic<bool> used[kMaxDevices] = {};
    bool        skipped[kMaxDevices] = {};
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

/* Lever CHI (DRAFTER track round 52, 21.11.2026; start env RADIANCE_AQL_CHI=1, read only while lever IKA is on): a CHAINED kernel's
 * form (RadKernelChainFn, r4d_chain.h) fences itself whenever its record is on -- an agent acquire after its wait, an agent release
 * before its add -- so a chained record is captured as self-acquiring and plays as lever IKA's records do: release none, and acquire
 * none where Ctx::haz_mark allows (the scalar-cache rule). Today a chained record keeps the packet's agent acquire, and the packet
 * processor runs that acquire before it launches the next dispatch, so a chained kernel behind a chained one gains ~nothing over an
 * ordered one (drafter/kit/mes/mesc.cpp r52c / r52d, xeon card 1, 200 dependent packets: tiny 3.08 vs 3.01 us a dispatch ordered
 * with IKA, 64 x 256 8.62 vs 7.34) while the same chain with the packet's acquire none costs 1.85 / 5.27. One more condition, for the
 * argument slot (rewritten every play): the slot's previous use must lie before the queue's last ORDERED packet with an acquire. */
bool chi_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_AQL_CHI");
        const bool v = e && e[0] == '1';
        if (v) RAD_INFO("aql: lever CHI on (RADIANCE_AQL_CHI=1): a chained record plays as a self-acquiring one while lever IKA is on");
        return v;
    }();
    return on;
}

/* Lever CIK (DRAFTER track round 62): start env RADIANCE_AQL_CIK=1, read only while lever IKA is on. tp8 loop W8 (DECODE round
 * 50): 1 chains CIK's kernels only (dispatch: a KernelRec::cik kernel chains whatever rad_dev_chain_enabled says); 2 = 1 + the
 * engine's chain decision on (dispatch.cpp rad_dev_chain_decide: the plugins' chainable rows take their named chained forms --
 * the DRAFTER's round-62 form of 1). */
bool cik_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_AQL_CIK");
        const bool v = e && (e[0] == '1' || e[0] == '2') && ika_on();
        if (v) RAD_INFO("aql: lever CIK on (RADIANCE_AQL_CIK=%c): a self-acquiring kernel of a chain-capable module is a chained kernel%s",
                        e[0], e[0] == '2' ? "; the plugins' chainable rows take their chained forms" : "");
        return v;
    }();
    return on;
}

/* tp8 loop W9 (fn4 aql_cik = core switch 113): whether a chain-capable kernel (KernelRec::cik) chains NOW -- lever CIK on at start and
 * the switch at 1 (its start value where RADIANCE_AQL_CIK=1 / 2); at 0 it issues and plays as the IKA kernel it also is (record off). */
bool cik_live() { return cik_on() && rad::fn4::aql_cik() >= 1; }
/* Lever CKW (DRAFTER track round 108): fn4 aql_cik N >= 2 = lever CIK with an in-process width bound -- a chain-capable dispatch of
 * more than N work-items issues and plays as the IKA kernel it also is (its record off), as RADIANCE_AQL_CIK_LANES=N does from the
 * start (whose bound a recording keeps); 1 = no in-process bound. Why (drafter/kit/mes/ikh14.cpp, xeon GPU1, r108a-c): one queue's
 * chained run of WIDE memory-bound kernels delays IKA work on another queue by +3..+15 % (its blocks wait on the counter in wave
 * slots the other queue needs), while small chained kernels keep CIK's gain (-0.76 us a 16 x 256 link at a bound of 8,192). */
uint64_t cik_max_live() {
    const int v = rad::fn4::aql_cik();
    return v >= 2 ? (uint64_t)v : UINT64_MAX;
}

/* Lever CTA (DRAFTER track round 63): start env RADIANCE_AQL_CTA=1, read only while lever CIK is on. A chained record that plays
 * WITH its barrier bit (target 0 under CIK: behind a plain kernel, the first of a run) reads its arguments and its record from a
 * block of the tape's own copy, written once when the tape is placed, instead of from the queue's argument slot the host writes
 * at every play: the first read of a slot line the host just wrote through the BAR is on the critical path of an ordered dispatch
 * (drafter/kit/mes/ikh9.cpp, xeon GPU2, r63b: the gap from the previous kernel's end to a chained kernel's first instruction is
 * 2.60-2.88 us behind an IKA kernel vs 1.88-1.96 for an IKA kernel behind one; 2.04 when the same kernel plays unchained from
 * the tape). The block's record is constant (target 0, the queue's counter), so concurrent plays may share it. */
bool cta_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_AQL_CTA");
        const bool v = e && e[0] == '1' && cik_on();
        if (v) RAD_INFO("aql: lever CTA on (RADIANCE_AQL_CTA=1): an ordered chained record plays its arguments from the tape's copy");
        return v;
    }();
    return on;
}

/* tp8 loop R48 (PREFILL round 48): lever CIK's width bound (aql.h cik_lanes_of) and what CIK did, so one card run reads it. */
uint64_t cik_lanes_max() {
    static const uint64_t m = [] {
        const uint64_t v = cik_lanes_of(std::getenv("RADIANCE_AQL_CIK_LANES"));
        if (cik_on() && v != UINT64_MAX)
            RAD_INFO("aql: lever CIK chains a dispatch of at most %llu work-items (RADIANCE_AQL_CIK_LANES; tp8 loop R48): a wider one "
                     "plays as lever IKA's", (unsigned long long)v);
        return v;
    }();
    return m;
}
/* Per thread (a rank's issue thread owns its counts: no shared line on the issue path), summed by the minute line. */
struct CikTl {
    std::atomic<int64_t>  live{0}, live_lanes{0}, wide{0}, wide_lanes{0}, played{0}, played_lanes{0};
    std::atomic<uint64_t> widest{0};
    /* lever CKO (DRAFTER round 105): overlap records played chained to the ahead base (a), overlap records that kept their bit behind
     * a record that went out ahead (a), barrier-bit packets that kept their acquire behind one (b) */
    std::atomic<int64_t>  cko_chain{0}, cko_order{0}, cko_acq{0};
    uint32_t              tick = 0;
};
std::mutex            g_cik_tl_mu;
std::vector<CikTl*>   g_cik_tls;   /* never freed: a thread's counts outlive it until the process ends */
CikTl& cik_tl() {
    thread_local CikTl* t = [] {
        CikTl* c = new CikTl();
        std::lock_guard<std::mutex> lk(g_cik_tl_mu);
        g_cik_tls.push_back(c);
        return c;
    }();
    return *t;
}
inline void cik_bump(std::atomic<int64_t>& a, int64_t v) { a.store(a.load(std::memory_order_relaxed) + v, std::memory_order_relaxed); }
/* One stderr line a minute at most, while CIK is on: dispatches issued live chained (their work-items = the chain counter's adds
 * at one a lane; wave adds = work-items / 32), kept unchained by RADIANCE_AQL_CIK_LANES, and tape plays chained. */
void cik_line() {
    using clk = std::chrono::steady_clock;
    static std::atomic<int64_t> next_ms{0};
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(clk::now().time_since_epoch()).count();
    int64_t n = next_ms.load(std::memory_order_relaxed);
    if (now < n || !next_ms.compare_exchange_strong(n, now + 60000, std::memory_order_relaxed)) return;
    if (n == 0) return;   /* the first call arms the minute */
    int64_t live = 0, live_lanes = 0, wide = 0, wide_lanes = 0, played = 0, played_lanes = 0, ck_c = 0, ck_o = 0, ck_a = 0;
    uint64_t widest = 0;
    {
        std::lock_guard<std::mutex> lk(g_cik_tl_mu);
        for (const CikTl* c : g_cik_tls) {
            live += c->live.load(std::memory_order_relaxed);
            live_lanes += c->live_lanes.load(std::memory_order_relaxed);
            wide += c->wide.load(std::memory_order_relaxed);
            wide_lanes += c->wide_lanes.load(std::memory_order_relaxed);
            played += c->played.load(std::memory_order_relaxed);
            played_lanes += c->played_lanes.load(std::memory_order_relaxed);
            widest = std::max(widest, c->widest.load(std::memory_order_relaxed));
            ck_c += c->cko_chain.load(std::memory_order_relaxed);
            ck_o += c->cko_order.load(std::memory_order_relaxed);
            ck_a += c->cko_acq.load(std::memory_order_relaxed);
        }
    }
    const uint64_t b = cik_lanes_max();
    std::fprintf(stderr,
                 "aql: CIK since start: %lld dispatches issued live chained (%lld work-items, widest %llu), %lld kept unchained "
                 "by the bound (%lld work-items; bound %s), %lld chained tape plays (%lld work-items) (tp8 loop R48)\n",
                 (long long)live, (long long)live_lanes, (unsigned long long)widest, (long long)wide, (long long)wide_lanes,
                 b == UINT64_MAX ? "none" : std::to_string(b).c_str(), (long long)played, (long long)played_lanes);
    std::fprintf(stderr,
                 "aql: CKO since start: behind a chained record that went out ahead of its recorded order, %lld overlap records played "
                 "chained to the counter before it, %lld kept their barrier bit, %lld barrier-bit packets kept their acquire (DRAFTER "
                 "round 105)\n", (long long)ck_c, (long long)ck_o, (long long)ck_a);
}

/* Lever CBL (DRAFTER track round 64): fn4 aql_ika 3 with lever CIK on -- core's device-local copies and fills (aql_blit.hip) launch their
 * chain-capable forms (cbl_live_now): in a DeepSeek decode pass the core's ~91 copies / fills a pass (scaling-1113 S1 stamps, tp4) sit
 * between chained kernels and end their runs. */

/* Lever CRD (DRAFTER track round 64): start env RADIANCE_AQL_CRD=D (1..1023; unset / 0 = no cap): a queue plays at most D chained
 * packets in a row without the barrier bit (PlayRun::put, dispatch). */
std::atomic<int> g_crd_test{-1};
int crd_cap() {
    static const int cap = [] {
        const char* e = std::getenv("RADIANCE_AQL_CRD");
        const int v = e ? std::atoi(e) : 0;
        const int c = v > 0 && v < 1024 ? v : 0;
        if (c) RAD_INFO("aql: lever CRD on (RADIANCE_AQL_CRD=%d): at most %d chained packets in a row play without the barrier bit", c, c);
        return c;
    }();
    const int t = g_crd_test.load(std::memory_order_relaxed);
    return t >= 0 ? t : cap;
}

/* Lever CRB (DRAFTER track round 64): start env RADIANCE_AQL_CRB=B (blocks, 1..1048575; unset / 0 = no cap): lever CRD's cap counted in
 * the run's blocks. */
uint64_t crb_cap() {
    static const uint64_t cap = [] {
        const char* e = std::getenv("RADIANCE_AQL_CRB");
        const long v = e ? std::atol(e) : 0;
        const uint64_t c = v > 0 && v < (1L << 20) ? (uint64_t)v : 0;
        if (c) RAD_INFO("aql: lever CRB on (RADIANCE_AQL_CRB=%llu): a chained run ends before its blocks pass %llu", (unsigned long long)c, (unsigned long long)c);
        return c;
    }();
    return cap;
}

/* Lever CBL: whether `m` is core's own object and lists `name` as chain-capable (rad_aql_blit_cik_kernels). */
bool core_cik_listed(const Module* m, const std::string& name) {
    if (!m || !m->bundle) return false;
    Dl_info di{}, self{};
    if (!dladdr(m->bundle, &di) || !di.dli_fbase) return false;
    if (!dladdr(reinterpret_cast<void*>(&rad_aql_blit_cik_kernels), &self) || self.dli_fbase != di.dli_fbase) return false;
    int n = 0;
    const char* const* v = rad_aql_blit_cik_kernels(&n);
    return ika_listed(name, v, n);
}

/* Whether the module holding `m`'s code was built with the chain-capable IKA entry: its OWN object exports
 * `int r4d_ika_chain(void)` returning 1 (libr4d / exl3r4d built with R4D_IKA_CHAIN). Core's own blit kernels never are. */
bool cik_module(const Module* m) {
    if (!m || !m->bundle) return false;
    Dl_info di{};
    if (!dladdr(m->bundle, &di) || !di.dli_fbase) return false;
    void* h = di.dli_fname ? dlopen(di.dli_fname, RTLD_LAZY | RTLD_NOLOAD) : nullptr;
    if (!h) return false;
    using FlagFn = int (*)(void);
    auto fn = reinterpret_cast<FlagFn>(dlsym(h, "r4d_ika_chain"));
    Dl_info fi{};
    if (!fn || !dladdr(reinterpret_cast<void*>(fn), &fi) || fi.dli_fbase != di.dli_fbase) return false;
    return fn() == 1;
}

bool ika_kernel_listed(const Module* m, const std::string& name);
/* Lever CIK-X (tp8 loop R49c): whether the module holding `m`'s code lists `name` among the kernels that keep IKA's plain entry in
 * its CHAIN build (`r4d_ika_nochain_kernels`, the module's OWN object's export; a module without it lists nothing). */
bool ika_nochain_listed(const Module* m, const std::string& name) {
    if (!m || !m->bundle) return false;
    Dl_info di{};
    if (!dladdr(m->bundle, &di) || !di.dli_fbase) return false;
    void* h = di.dli_fname ? dlopen(di.dli_fname, RTLD_LAZY | RTLD_NOLOAD) : nullptr;
    if (!h) return false;
    using ListFn = const char* const* (*)(int*);
    auto fn = reinterpret_cast<ListFn>(dlsym(h, "r4d_ika_nochain_kernels"));
    Dl_info fi{};
    if (!fn || !dladdr(reinterpret_cast<void*>(fn), &fi) || fi.dli_fbase != di.dli_fbase) return false;
    int n = 0;
    const char* const* v = fn(&n);
    return ika_listed(name, v, n);
}
bool ika_kernel(const Module* m, const std::string& name) { return ika_on() && ika_kernel_listed(m, name); }
/* Whether the module holding `m`'s code lists `name` as self-acquiring (r4d_ika_kernels), whatever RADIANCE_AQL_IKA says. */
bool ika_kernel_listed(const Module* m, const std::string& name) {
    if (!m || !m->bundle) return false;
    Dl_info di{};
    if (!dladdr(m->bundle, &di) || !di.dli_fbase) return false;
    /* DRAFTER round 51: a fat binary of core's own object (aql_blit.hip's copies / fills) is named by core's list */
    Dl_info self{};
    if (dladdr(reinterpret_cast<void*>(&rad_aql_blit_ika_kernels), &self) && self.dli_fbase == di.dli_fbase) {
        int nc = 0;
        const char* const* vc = rad_aql_blit_ika_kernels(&nc);
        return ika_listed(name, vc, nc);
    }
    void* h = di.dli_fname ? dlopen(di.dli_fname, RTLD_LAZY | RTLD_NOLOAD) : nullptr;
    if (!h) h = dlopen(nullptr, RTLD_LAZY);
    if (!h) return false;
    using ListFn = const char* const* (*)(int*);
    auto fn = reinterpret_cast<ListFn>(dlsym(h, "r4d_ika_kernels"));
    Dl_info fi{};
    /* the list must be the module's own object's, not a dependency's */
    if (!fn || !dladdr(reinterpret_cast<void*>(fn), &fi) || fi.dli_fbase != di.dli_fbase) return false;
    int n = 0;
    const char* const* v = fn(&n);
    return ika_listed(name, v, n);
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
        if (m->skipped[ord])   /* lever COU (tp8 loop D165): a module the preload left unloaded is used after all */
            RAD_WARN("device: card %d: kernel %s launched from a module RADIANCE_AQL_PRELOAD_SKIP left unloaded at start (key "
                     "%012llx, %s of code); it loaded now in %.0f ms -- that key does not belong in this form's list (lever COU, tp8 "
                     "loop D165)", ord, fn->name.c_str(), (unsigned long long)(im->keyed ? im->key : code_key(im->co, im->size)),
                     humanb((int64_t)im->size).c_str(), ms);
        else if (ms >= 1000.0)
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
    k->ika = ika_kernel(m, k->name);
    {   /* lever CIK-X (tp8 loop R49c): a CHAIN module's nochain-listed kernel is not chain-capable (its code has IKA's plain entry) */
        const bool cmod = !k->chained && cik_module(m), listed = cmod && ika_kernel_listed(m, k->name);
        k->cikcap = cik_capable(k->chained, cmod, listed, listed && ika_nochain_listed(m, k->name),
                                !k->chained && core_cik_listed(m, k->name));
    }
    k->cik = k->cikcap && k->ika && cik_on();   /* lever CIK (a named chained form keeps its own block-count done) */
    if (k->cik) k->chained = true;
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
    /* lever COU (tp8 loop D165; log only): a launch on this card looked its kernel up (once a thread and kernel: the cache) */
    if (fn->mod && ord >= 0 && ord < kMaxDevices) fn->mod->used[ord].store(true, std::memory_order_relaxed);
    c = { stub, ord, k };
    return k;
}

/* ------------------------------------------------------------------ streams */

/* Lever ASK (tp8 loop P155): set once by streams_seal (Engine::serve); streams created after it are late. */
std::atomic<bool> g_streams_sealed{false};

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
    /* Lever CHI (DRAFTER track round 52): the latest packet that went out ORDERED (barrier bit) with an acquire of agent scope or
     * wider -- the packet processor ran its acquire after everything before it had completed, so no scalar cache line of an
     * argument slot written before it can survive it. */
    int64_t         last_oacq = -2 * (int64_t)kQueuePackets;
    uint64_t        epoch = 0;                /* host epoch at the last system acquire */
    hsa_signal_t    ride{};                   /* rad_ride: the next dispatch's completion signal */
    bool            agent_only = false;       /* rad_xp_stream_create: never a system-scope acquire */
    bool            late = false;             /* lever ASK (tp8 loop P155): created after the engine sealed its streams (streams_seal) */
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
    /* Lever CKO (DRAFTER round 105; the pair's lq235-b7 DEFECT: lever CIK not exact, not repeatable): a played record the recording
     * ORDERED (Ctx::haz_mark: everything before it has finished, a new in-flight set starts at it) that went out UNORDERED as a
     * chained kernel behind a chained one (PlayRun::put) launches while the kernels before it still run, so two of the recording's
     * assumptions at it fail for the packets behind it: (a) an overlap record behind it was proved independent of the packets from
     * it on only -- not of those before it, which may still run when its packet starts; (b) its packet acquire (the start of an
     * acquire-rule window) ran before those kernels ended, so a scalar-cache line they read and the next ones wrote may survive it.
     * Set while such a record may run with no barrier-bit packet since; `ahead_base` = chain_issued before the latest one (every
     * chained lane issued before it: with no plain packet in flight there, the counter reaching it = all of them done). */
    bool            ahead = false;
    uint64_t        ahead_base = 0;
    /* Lever CRD (DRAFTER round 64): unordered packets since this queue's last ordered one (a played plain overlap record counts too:
     * it runs ahead as well); the cap applies to chained packets only. */
    int             chain_run = 0;
    uint64_t        chain_run_blocks = 0;   /* lever CRB: blocks of those packets */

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

/* tp8 loop D157 / D158 (DECODE round 127): the engine's pass marks (fault_marks.h); read only by on_system_event */
rad::FaultMarks g_fault_marks;
int a_fault_mark(RadStream rs, const char* text) {
    Stream* s = ours(rs);
    if (!s || !s->q) return RAD_E_INVAL;
    g_fault_marks.add(s->q, hsa_queue_load_write_index_relaxed(s->q), steady_ns(), text);
    return RAD_OK;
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
        /* tp8 loop D157 / D158 (RADIANCE_FAULT_MARKS=1): the passes around that packet, as the engine marked them */
        if (g_fault_marks.marked() > 0) {
            const std::vector<std::string> fm = g_fault_marks.around(s->q, rd, steady_ns(), 3);
            if (fm.empty()) RAD_ERR("device %d: queue %p has no pass marks (RADIANCE_FAULT_MARKS)", card, (void*)s->q);
            else RAD_ERR("device %d: queue %p packet %" PRIu64 "'s passes (RADIANCE_FAULT_MARKS):", card, (void*)s->q, rd);
            for (const std::string& l : fm) RAD_ERR("%s", l.c_str());
        }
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
    /* tp8 loop W3s: the acquire rule's mark under IKA's windows (tape_set_noacq bit 2); `noacq` stays the rule's own (bit 0), so
     * fn4 aql_ika 0 plays exactly the packets of a start without the lever and 1 IKA's (aql.h ika_play_mark). */
    uint8_t  noacq_ika = 0;
    /* Lever CIK: a chained record whose kernel counts LANES (KernelRec::cik) -- its share of the chain counter is its grid's
     * work-items, not its blocks; and an overlap record (haz_mark: touches nothing in flight) plays unchained (stays unordered). */
    uint8_t  lanes = 0;
    /* Lever CTA (RADIANCE_AQL_CTA=1): a chained record's block in the tape's copy -- its arguments and, at RAD_CHAIN_KARG_OFF, a
     * chain record with target 0 on its queue's counter -- played when the record goes out with its barrier bit. */
    char*    karg_t0 = nullptr;
};

struct Tape {
    uint64_t             magic = kTapeMagic;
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
                        const unsigned char* ka, uint32_t n, uint8_t fence, bool chain, bool ika = false, bool lanes = false) {
    Tape* t = t_tape;
    TapeRec r;
    r.kind = kTapeDispatch;
    r.fence = fence;
    r.chain = chain ? 1 : 0;
    r.ika = ika ? 1 : 0;
    r.lanes = lanes ? 1 : 0;
    r.s = s;
    r.pkt = *p;
    r.pkt.header = 0;
    r.pkt.setup = setup;
    const size_t off = (t->karg_host.size() + 63) & ~size_t(63);
    t->karg_host.resize(off + n);
    std::memcpy(t->karg_host.data() + off, ka, n);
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
inline void chain_record(Stream* s, char* slot, bool on, bool ordered = false, bool to_ahead_base = false) {
    uint64_t rec[4];
    rec[0] = on ? RAD_CHAIN_MAGIC : 0;
    /* Lever CIK (DRAFTER round 62): a chained kernel issued WITH its barrier bit starts behind everything before it, so its record
     * names target 0 (r4d_chain_wait: no poll) -- only under RADIANCE_AQL_CIK=1, else the record as before. Lever CKO (a): an
     * overlap record behind a record that went out ahead waits for every chained lane issued before that record (Stream::ahead). */
    rec[1] = (ordered && cik_on()) ? 0 : to_ahead_base ? s->ahead_base : s->chain_issued;
    rec[2] = (uint64_t)(uintptr_t)s->chain_ctr;
    rec[3] = rec[0] ^ rec[1] ^ rec[2] ^ RAD_CHAIN_CHECK;
    std::memcpy(slot + RAD_CHAIN_KARG_OFF, rec, sizeof rec);
}
inline uint64_t blocks_of(const hsa_kernel_dispatch_packet_t* p) {
    auto n = [](uint32_t g, uint16_t b) { return b ? (uint64_t)((g + b - 1u) / b) : 1u; };
    return n(p->grid_size_x, p->workgroup_size_x) * n(p->grid_size_y, p->workgroup_size_y) *
           n(p->grid_size_z, p->workgroup_size_z);
}
/* Lever CIK: a chain-capable IKA kernel adds one a work-item (its lanes' exits), so its share of the counter is the grid's size. */
inline uint64_t lanes_of(const hsa_kernel_dispatch_packet_t* p) {
    return (uint64_t)p->grid_size_x * p->grid_size_y * p->grid_size_z;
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
    s->ahead = false;   /* lever CKO: a barrier packet (barrier bit) starts behind everything before it */
    s->chain_run = 0;
    s->chain_run_blocks = 0;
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

/* tp8 loop D195 (DECODE round 142; RADIANCE_AQL_SCRATCH_LOG=1, log only): one line the first time a kernel with a private segment
 * is dispatched (live or recorded) on a queue -- the card, the stream, the kernel, its bytes a work-item, the scratch ROCr keeps on
 * that queue for it (rocr_small_scratch at the card's KFD topology) and whether that exceeds HSA_SCRATCH_SINGLE_LIMIT (then ROCr runs
 * every such dispatch use-once: scratch allocated for it and released after); plus one line a card with the limit and the geometry.
 * Why: ROCr reserves the limit (140 MiB unless set) on a card's first queue for the whole process (FINDINGS DECODE NOTE 02:48 28.11.),
 * and whether a served kernel needs scratch decides the price of setting it lower (QUEUE D194). Off: one load of k->private_size a
 * dispatch, nothing else. */
static bool scratch_log_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_AQL_SCRATCH_LOG");
        return e && e[0] == '1' && !e[1];
    }();
    return on;
}
static void scratch_log_note(const Stream* s, const KernelRec* k) {
    /* The dispatching thread's own record first, without a lock: a (kernel, queue) it has seen costs one set lookup. */
    thread_local std::set<std::pair<const KernelRec*, uint32_t>> mine;
    if (!mine.insert({ k, s->id }).second) return;
    static std::mutex mu;
    static std::vector<std::pair<const KernelRec*, uint32_t>> seen;
    static std::vector<int> cards_said;
    struct Geo { uint32_t slots = 0, simds = 0, simd_cu = 0; };
    static std::map<int, Geo> geo;
    std::lock_guard<std::mutex> lk(mu);
    const uint32_t sid = s->id;
    for (const auto& p : seen) if (p.first == k && p.second == sid) return;
    seen.emplace_back(k, sid);
    const char* le = std::getenv("HSA_SCRATCH_SINGLE_LIMIT");
    const uint64_t lim = rocr_scratch_single_limit(le);
    auto it = geo.find(s->ord);
    if (it == geo.end()) {
        Geo g{};
        const uint32_t gpu_id = s->ord >= 0 && s->ord < (int)G().dev.size() ? G().dev[(size_t)s->ord].kfd_id : 0;
        const int n = gpu_id ? topo_node(gpu_id) : -1;
        if (n >= 0) {
            char path[128];
            std::snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%d/properties", n);
            if (FILE* f = std::fopen(path, "r")) {
                char key[128];
                unsigned long long v = 0;
                while (std::fscanf(f, "%127s %llu", key, &v) == 2) {
                    if (!std::strcmp(key, "max_slots_scratch_cu")) g.slots = (uint32_t)v;
                    else if (!std::strcmp(key, "simd_count")) g.simds = (uint32_t)v;
                    else if (!std::strcmp(key, "simd_per_cu")) g.simd_cu = (uint32_t)v;
                }
                std::fclose(f);
            }
        }
        it = geo.emplace(s->ord, g).first;
        std::fprintf(stderr, "radiance: aql: card %d: scratch geometry max_slots_scratch_cu %u, simd_count %u, simd_per_cu %u; "
                             "HSA_SCRATCH_SINGLE_LIMIT %s = %.1f MiB (ROCr reserves it on the card's first queue and runs a dispatch "
                             "whose kept scratch exceeds it use-once; RADIANCE_AQL_SCRATCH_LOG, tp8 loop D195)\n", s->ord, g.slots,
                     g.simds, g.simd_cu, le ? le : "unset", (double)lim / 1048576.0);
    }
    const uint64_t small = rocr_small_scratch(k->private_size, it->second.slots, it->second.simds, it->second.simd_cu);
    /* HSA_NO_SCRATCH_RECLAIM=1 (ROCr: exactly "1"): every allocation is kept by its queue, none runs use-once */
    const char* nr = std::getenv("HSA_NO_SCRATCH_RECLAIM");
    const bool keep_all = nr && !std::strcmp(nr, "1");
    std::fprintf(stderr, "radiance: aql: card %d stream %u: kernel %s dispatched with %u B of scratch a work-item (first on this "
                         "queue): ROCr keeps %.1f MiB on the queue for it%s (RADIANCE_AQL_SCRATCH_LOG, tp8 loop D195)\n", s->ord, sid,
                 k->name.c_str(), k->private_size, (double)small / 1048576.0,
                 small <= lim ? "" : keep_all ? " -- above HSA_SCRATCH_SINGLE_LIMIT, kept anyway (HSA_NO_SCRATCH_RECLAIM=1)"
                                              : " -- ABOVE HSA_SCRATCH_SINGLE_LIMIT: every such dispatch runs use-once");
}

int dispatch(Stream* s, const KernelRec* k, dim3 g, dim3 b, void** args, size_t shm, uint8_t fence) {
    if (k->private_size && scratch_log_on()) scratch_log_note(s, k);   /* tp8 loop D195, log only */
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

    /* tp8 loop D156: a stamp for a live dispatch inside a stamped pass (RADIANCE_AQL_STAMP_LIVE=1; nothing otherwise) */
    hsa_signal_t lv_sig{};
    uint64_t lv_pass = 0;
    uint32_t lv_play = 0, lv_rec = 0;
    const bool lv = stamp_live_on() && !capturing() && stamp_live_take(s->ord, &lv_sig, &lv_pass, &lv_play, &lv_rec);
    bool lv_used = false;
    s->lock();
    uint64_t idx = 0;
    const int rc = reserve(s, &idx);
    if (rc < 0) {
        s->unlock();
        if (lv) stamp_live_note(s->ord, lv_sig, false, 0, 0, 0, 0, 0);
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
    /* A chained kernel (RadKernelChainFn, named r4dchain*): its record in the slot's tail. A lever CIK kernel (KernelRec::cik)
     * chains whatever the plugins were told (tp8 loop W8: RADIANCE_AQL_CIK=1 leaves rad_dev_chain_enabled to the engine).
     * tp8 loop R48: a CIK kernel's dispatch wider than RADIANCE_AQL_CIK_LANES goes out with its record off (cik_too_wide; unset =
     * no bound), as an IKA kernel -- a property of the dispatch, so its recording holds it unchained too. */
    const bool wide = cik_too_wide(k->cik, gx * gy * gz, cik_lanes_max());
    const bool chain_cap = k->chained && !wide && (k->cik || rad_dev_chain_enabled()) && s->chain_ctr &&
                           n <= RAD_CHAIN_KARG_OFF;
    /* tp8 loop W9: fn4 aql_cik 0 -- a chain-capable kernel issues as the IKA kernel it also is; a tape records the capability and
     * its plays read the switch (PlayRun::put) */
    const bool chain = chain_cap && (!k->cik || (cik_live() && (uint64_t)(gx * gy * gz) <= cik_max_live()));
    if (k->cik) {   /* tp8 loop R48: CIK's counts (live chained / kept unchained by the bound) */
        CikTl& c = cik_tl();
        const int64_t lanes = (int64_t)(gx * gy * gz);
        if (chain) {
            cik_bump(c.live, 1);
            cik_bump(c.live_lanes, lanes);
            if ((uint64_t)lanes > c.widest.load(std::memory_order_relaxed)) c.widest.store((uint64_t)lanes, std::memory_order_relaxed);
        } else if (wide || (chain_cap && cik_live())) {   /* the start's bound, or lever CKW's in process */
            cik_bump(c.wide, 1);
            cik_bump(c.wide_lanes, lanes);
        }
        if ((++c.tick & 255u) == 0) cik_line();
    }
    if (capturing()) tape_note_dispatch(s, p, setup, ka, n, fence, chain_cap, k->ika || (chain_cap && ika_on() && chi_on()), k->cik);
    /* tp8 loop W1: an aside packet (kFenceAside, lever WAITK's wait kernel) carries no ride and leaves the acquire
     * bookkeeping to the next real packet; everything else as for any dispatch. */
    const bool aside = (fence & kFenceAside) != 0;
    /* Attach the ride after the tape copied the packet: a recorded packet carries no signal, and
     * a play attaches whichever ride is pending then (PlayRun::put). */
    if (s->ride.handle && !aside) {
        p->completion_signal = s->ride;
        s->ride.handle = 0;
    }
    const int acq = aside ? HSA_FENCE_SCOPE_AGENT : acquire_scope(s, idx, (fence & kFenceAcquireSystem) != 0);
    const int rel = (fence & kFenceReleaseSystem) ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT;
    /* Behind another chained kernel a chained one waits in its prologue; a completion signal keeps
     * the bit, since its completion must cover everything before it. */
    bool keep = !(chain && s->prev_chained && !s->plain_inflight && !p->completion_signal.handle);
    /* Lever CRD: a chained run longer than the cap starts a new one (the packet keeps its barrier bit). */
    if (!keep && crd_cap() && s->chain_run >= crd_cap()) keep = true;
    if (!keep && crb_cap() && s->chain_run_blocks + blocks_of(p) > crb_cap()) keep = true;
    s->chain_run = keep ? 0 : s->chain_run + 1;
    s->chain_run_blocks = keep ? 0 : s->chain_run_blocks + blocks_of(p);
    /* Lever CKO: an issued (live) packet is ordered unless it is a chained kernel behind a chained one; the latter goes ahead (a
     * played overlap record behind it must not take it for an ordering point: PlayRun::put) */
    if (keep) s->ahead = false;
    else { s->ahead = true; s->ahead_base = s->chain_issued; }
    if (k->chained || k->cikcap) chain_record(s, slot, chain, keep);
    /* tp8 loop D156: the live stamp only on a plain packet with no signal of its own (the barrier bit and the chain were decided
     * above as without it) */
    if (lv && !chain && !aside && !p->completion_signal.handle) {
        p->completion_signal = lv_sig;
        lv_used = true;
    }
    publish(s, idx, header(HSA_PACKET_TYPE_KERNEL_DISPATCH, acq, rel, keep), setup);
    if (chain) s->chain_issued += k->cik ? lanes_of(p) : blocks_of(p);
    s->prev_chained = chain;
    s->plain_inflight = keep ? !chain : s->plain_inflight || !chain;
    const uint32_t lv_q = s->id;
    s->unlock();
    if (lv) stamp_live_note(s->ord, lv_sig, lv_used, lv_q, k->object, lv_pass, lv_play, lv_rec);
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
        /* The record's ordering (tp8 loop W37: the decision is rad::aql::play_order in aql.h, a pure function the host test drives;
         * its rules, in its order):
         *  - chain: a chain-capable record with a tape plays chained when the queue has a counter and its arguments leave room for the
         *    record; tp8 loop W9: fn4 aql_cik 0 -- a CIK record plays as the IKA kernel it also is (unchained, from the tape's copy);
         *    lever CIK: an overlap record (it touches nothing in flight) keeps its overlap -- played unchained, from the tape's copy
         *    (whose tail no chain record check accepts), so it neither waits nor counts, as a plain kernel; lever CKO (a): except
         *    behind a record that went out ahead (Stream::ahead), where it plays chained to every chained lane issued before that
         *    record (its recorded in-flight set starts there).
         *  - ordered: a dispatch carrying a record keeps the bit (its completion must cover everything before it on the queue, which
         *    an unordered dispatch's does not); lever CKO (a): behind a record that went out ahead, an overlap record that does not
         *    wait in-kernel keeps its bit. A chained kernel behind another chained one on this queue waits in its prologue instead --
         *    not while a plain packet may still run: a played plain kernel the overlap analysis let start early (it touched nothing in
         *    flight) adds nothing to the counter, so a chained kernel that reads its output and sits behind a chained one (a cache
         *    read beside a collective, say) would wait for the chained blocks only.
         *  - Lever CRD (DRAFTER round 64, RADIANCE_AQL_CRD=D): at most D unordered chained packets in a row -- the next keeps its
         *    barrier bit (and so, under CIK, plays as an ordered target-0 record). Unbounded, a queue of chained kernels runs ahead
         *    until the card's wave slots are full of blocks waiting on the counter, and the next wide kernel's blocks land where slots
         *    free up, unevenly: drafter/kit/mes/ikh11.cpp (xeon GPU2, r64c, 64 x 256 kernels with a tiny chained kernel every third):
         *    up to 5 blocks of one kernel on one WGP (2 when ordered or uniform), its body tail 3.5-4.2 us vs 2.3-2.6. Lever CRB
         *    (RADIANCE_AQL_CRB=B): the same with the run's blocks as the measure. */
        const PlayKnobs knobs{ cik_live(), cik_on(), crd_cap(), crb_cap(), cik_max_live() };
        PlayRec rec;
        rec.chain_ok = r.chain && tape && s->chain_ctr && r.karg_len <= RAD_CHAIN_KARG_OFF;
        rec.lanes = r.lanes != 0;
        rec.overlap = r.overlap != 0;
        rec.foreign = foreign;
        rec.done = done.handle != 0;
        rec.adds = r.lanes ? lanes_of(p) : blocks_of(p);
        rec.blocks = blocks_of(&r.pkt);
        PlayQ pq;
        pq.prev_chained = s->prev_chained;
        pq.plain_inflight = s->plain_inflight;
        pq.ahead = s->ahead;
        pq.ahead_base = s->ahead_base;
        pq.chain_issued = s->chain_issued;
        pq.chain_run = s->chain_run;
        pq.chain_run_blocks = s->chain_run_blocks;
        const PlayOut po = play_order(pq, rec, knobs);
        const bool chain = po.chain, ahead_chain = po.ahead_chain, ordered = po.ordered;
        if (po.cko_order) cik_bump(cik_tl().cko_order, 1);
        /* counted when it plays chained to the ahead base: not when lever CRD / CRB turned it ordered (PREFILL NOTE 16:39's remark) */
        if (ahead_chain && !ordered) cik_bump(cik_tl().cko_chain, 1);
        /* Lever CTA: an ordered chained record (target 0) plays from its block in the tape's copy (constant record), else from
         * the queue's slot with the record written now. */
        const bool cta = chain && ordered && r.karg_t0 && cta_on();
        if (chain) {
            char* slot = s->karg + (size_t)(idx & s->mask) * kKargSlot;
            if (cta) {
                p->kernarg_address = r.karg_t0;
            } else {
                std::memcpy(slot, tape->karg_host.data() + r.karg_off, r.karg_len);
                p->kernarg_address = slot;
                chain_record(s, slot, true, ordered, ahead_chain && !ordered);   /* = po.target (play_order) */
            }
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
        /* Lever IKA (tp8 loop W3s): fn4 aql_ika picks the recording's marks at play -- 1 IKA's, 0 the rule's own (as without the
         * lever); with RADIANCE_AQL_IKA unset no record is self-acquiring and the switch reads 0. */
        const bool ika_live = ika_on() && rad::fn4::aql_ika() >= 1;   /* 2 = 1 + lever IKB (launch-time only) */
        const bool mark = ika_play_mark(ika_live, r.noacq != 0, r.noacq_ika != 0, r.ika != 0, r.ikaok != 0);
        /* Lever CHI (DRAFTER round 52, re-based on W3s in round 53): a chained record (its record on at this play) takes lever IKA's
         * own drop while IKA plays, when the slot's previous use is older than the queue's last ordered packet with an acquire (its
         * scalar-cache lines of the slot cannot be stale); the rule's marks never drop a chained record's acquire, as before. */
        const bool chi_ok = ika_live && r.chain && chain && chi_on() && r.ika && r.ikaok &&
                            (int64_t)idx - (int64_t)(s->mask + 1) < s->last_oacq;
        /* Lever CTA: a record played from the tape's copy (never rewritten) takes lever IKA's own drop, as an IKA record does; so does
         * a chain-capable (IKA) record played unchained (tp8 loop W9: the overlap rule, fn4 aql_cik 0) -- it reads the tape's copy too
         * and acquires itself. A named chained form played unchained keeps the acquire (no in-kernel fence with its record off). */
        if (acq == HSA_FENCE_SCOPE_AGENT &&
            (aql_acq_none_() || (((mark && (!r.chain || (r.lanes && !chain) || (cta && ika_live))) || chi_ok) && !foreign &&
                                 aql_acq_mode() == 1)))
            acq = HSA_FENCE_SCOPE_NONE;
        int rel = (r.fence & kFenceReleaseSystem) ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT;
        /* Lever IKA: the kernel released its writes at agent scope before its waves ended, so the packet's own agent
         * release adds nothing; a packet a record or a ride completes keeps it (its signal orders other queues / the
         * host after it). */
        if (rel == HSA_FENCE_SCOPE_AGENT && ika_play_release_none(ika_live, r.ika != 0, done.handle != 0))
            rel = HSA_FENCE_SCOPE_NONE;
        if (rel < rel_min) rel = rel_min;
        /* Lever CKO (b): the first barrier-bit packet behind a record that went out ahead keeps its acquire -- the packet processor
         * runs it after everything before has completed, the invalidation the recording's acquire-rule window took that record's
         * acquire for (lines read by the kernels before it and written behind it can sit in a scalar cache past an early acquire).
         * The records in between wait in-kernel (a chained wait empties its WGP's scalar cache) or keep their bit (a). */
        if (play_keep_acquire(ordered, s->ahead, acq == HSA_FENCE_SCOPE_NONE, aql_acq_none_())) {
            acq = HSA_FENCE_SCOPE_AGENT;
            cik_bump(cik_tl().cko_acq, 1);
        }
        if (stamp) {
            stamp->ordered = ordered;
            stamp->chained = chain;
        }
        const uint16_t h = header(HSA_PACKET_TYPE_KERNEL_DISPATCH, acq, rel, ordered);
        if (ordered && acq >= HSA_FENCE_SCOPE_AGENT) s->last_oacq = (int64_t)idx;   /* lever CHI */
        __atomic_store_n(reinterpret_cast<uint32_t*>(p), (uint32_t)h | ((uint32_t)r.pkt.setup << 16),
                         __ATOMIC_RELEASE);
        foreign = false;
        /* The queue's state after it (play_advance): lever CKO -- a recorded ordering point that went out unordered (a chained kernel
         * behind a chained one) goes ahead, a barrier-bit packet ends it; the counter, the chained run, a plain packet in flight. */
        play_advance(pq, rec, po, knobs);
        s->ahead = pq.ahead;
        s->ahead_base = pq.ahead_base;
        s->chain_issued = pq.chain_issued;
        if (chain && r.lanes) {   /* tp8 loop R48: CIK's counts */
            CikTl& c = cik_tl();
            cik_bump(c.played, 1);
            cik_bump(c.played_lanes, (int64_t)lanes_of(p));
            if ((++c.tick & 255u) == 0) cik_line();
        }
        s->prev_chained = pq.prev_chained;
        s->plain_inflight = pq.plain_inflight;
        s->chain_run = pq.chain_run;
        s->chain_run_blocks = pq.chain_run_blocks;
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

int64_t card_available(int ord);   /* below ("device allocations") */

/* ---- lever CWR (tp8 loop D200, DECODE round 144; cwsr_ram.h): a new queue's context save area moved to host memory ----------
 * RADIANCE_QUEUE_CWSR_RAM=1 (unset = today): rad_stream_create reads /proc/self/maps before and after hsa_queue_create (under
 * g_cwr_mu, so two cards' queues are told apart), and each range the call mapped that cwsr_ram.h's size rule takes AND whose SVM
 * attributes are the thunk's save area for this card (prefetch location = this card's gpu_id, preferred location = system memory;
 * libhsakmt queues.c register_svm_range) gets its prefetch location set to system memory (AMDKFD_IOC_SVM, the driver migrates it
 * there in the call). Nothing else is touched: a range of another card, a non-SVM range (UNDEFINED), a mixed one is left. A stream
 * made after the engine serves (lever ASK's late ones: the second compute lane is built on first use) is moved too, since the budget
 * charges every queue at the size it measured with the lever on; its migration quiesces the process's queues once, a few ms. */
std::mutex g_cwr_mu;

bool cwr_on() {
    static const bool v = [] {
        const char* e = std::getenv("RADIANCE_QUEUE_CWSR_RAM");
        bool bad = false;
        const bool on = cwr::env_parse(e, &bad);
        if (bad)
            RAD_WARN("RADIANCE_QUEUE_CWSR_RAM=%s is not 0 or 1: lever CWR (tp8 loop D200) stays off, the queues' context save "
                     "areas stay where the driver put them", e);
        return on;
    }();
    return v;
}

std::string self_maps() {
    std::string s;
    if (FILE* f = std::fopen("/proc/self/maps", "re")) {
        char buf[1 << 16];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
        std::fclose(f);
    }
    return s;
}

/* AMDKFD_IOC_SVM on the core's driver handle (the same process as the thunk's); attribute values are gpu_ids, 0 = system memory. */
int cwr_svm(uint32_t op, uint64_t lo, uint64_t bytes, kfd_ioctl_svm_attribute* at, uint32_t n) {
    if (G().kfd < 0 || n > 4) return -EINVAL;
    alignas(8) unsigned char buf[sizeof(kfd_ioctl_svm_args) + 4 * sizeof(kfd_ioctl_svm_attribute)];
    std::memset(buf, 0, sizeof buf);
    auto* a = reinterpret_cast<kfd_ioctl_svm_args*>(buf);
    a->start_addr = lo;
    a->size = bytes;
    a->op = op;
    a->nattr = n;
    std::memcpy(buf + sizeof(kfd_ioctl_svm_args), at, n * sizeof(kfd_ioctl_svm_attribute));
    /* the driver copies the attributes with the arguments: their bytes ride in the command's size field (libhsakmt svm.c) */
    const unsigned long cmd = (unsigned long)AMDKFD_IOC_SVM + ((unsigned long)(n * sizeof(kfd_ioctl_svm_attribute)) << _IOC_SIZESHIFT);
    if (ioctl(G().kfd, cmd, buf) < 0) return -errno;
    std::memcpy(at, buf + sizeof(kfd_ioctl_svm_args), n * sizeof(kfd_ioctl_svm_attribute));
    return 0;
}

struct CwrCard { int queues = 0, moved = 0, none = 0, refused = 0; int64_t bytes = 0, avail_delta = 0; };
CwrCard g_cwr[64];

/* Moves every save area of card `ord` among `cand` (the size rule, then the SVM attributes); counts into the out-parameters.
 * `rt`: the runtime's route may be tried -- only when the core's driver handle answered no attribute query at all (an old driver
 * without the SVM ioctl): the runtime's query reads an unset value when the driver refuses it (a range unmapped meanwhile by
 * another thread), so it is never asked about ranges the core's handle could have classified. */
struct CwrTake { int moved = 0, refused = 0, via_rt = 0, queried = 0; int64_t bytes = 0; uint64_t at0 = 0; };
CwrTake cwr_take(int ord, const std::vector<cwr::Range>& cand, bool rt) {
    CwrTake t;
    const uint32_t gid = G().dev[(size_t)ord].kfd_id;
    for (const cwr::Range& r : cand) {
        if (!cwr::size_ok(r)) continue;
        kfd_ioctl_svm_attribute q[2] = { { KFD_IOCTL_SVM_ATTR_PREFETCH_LOC, 0 }, { KFD_IOCTL_SVM_ATTR_PREFERRED_LOC, 0 } };
        if (cwr_svm(KFD_IOCTL_SVM_OP_GET_ATTR, r.lo, r.bytes(), q, 2) < 0) continue;
        ++t.queried;
        if (!gid || q[0].value != gid || q[1].value != KFD_IOCTL_SVM_LOCATION_SYSMEM) continue;
        kfd_ioctl_svm_attribute m[1] = { { KFD_IOCTL_SVM_ATTR_PREFETCH_LOC, KFD_IOCTL_SVM_LOCATION_SYSMEM } };
        if (cwr_svm(KFD_IOCTL_SVM_OP_SET_ATTR, r.lo, r.bytes(), m, 1) < 0) {
            ++t.refused;
            continue;
        }
        ++t.moved;
        t.bytes += (int64_t)r.bytes();
        if (!t.at0) t.at0 = r.lo;
    }
    /* The same through the runtime (the thunk's own driver handle), only when the core's handle could not query at all. */
    if (rt && t.queried == 0 && t.moved == 0 && t.refused == 0) {
        for (const cwr::Range& r : cand) {
            if (!cwr::size_ok(r)) continue;
            hsa_amd_svm_attribute_pair_t q[1] = { { HSA_AMD_SVM_ATTRIB_PREFETCH_LOCATION, 0 } };
            if (hsa_amd_svm_attributes_get((void*)r.lo, (size_t)r.bytes(), q, 1) != HSA_STATUS_SUCCESS) continue;
            if (q[0].value != G().dev[(size_t)ord].agent.handle) continue;
            hsa_signal_t sig{};
            if (hsa_signal_create(1, 0, nullptr, &sig) != HSA_STATUS_SUCCESS) break;
            bool ok = hsa_amd_svm_prefetch_async((void*)r.lo, (size_t)r.bytes(), G().cpu, 0, nullptr, sig) == HSA_STATUS_SUCCESS;
            bool pending = false;
            if (ok) {
                const auto t_end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                while (hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_LT, 1, 100000000ull, HSA_WAIT_STATE_BLOCKED) >= 1)
                    if (std::chrono::steady_clock::now() > t_end) { ok = false; pending = true; break; }
            }
            if (!pending) hsa_signal_destroy(sig);   /* a prefetch still pending past 10 s keeps its signal (it decrements it later) */
            if (!ok) { ++t.refused; continue; }
            ++t.moved;
            ++t.via_rt;
            t.bytes += (int64_t)r.bytes();
            if (!t.at0) t.at0 = r.lo;
        }
    }
    return t;
}

void cwr_move(int ord, const std::vector<cwr::Range>& before) {
    if (ord < 0 || ord >= 64 || ord >= (int)G().dev.size()) return;
    const std::vector<cwr::Range> after = cwr::anon_rw(self_maps());
    /* the card's first queue here also sweeps what was mapped before it: the runtime's own queues on the card (HIP's, made at the
     * first device call) carry the same save area; later queues look only at what their own call mapped */
    const bool sweep = g_cwr[ord].queues == 0;
    const std::vector<cwr::Range> add = sweep ? after : cwr::added(before, after);
    const int64_t a0 = card_available(ord);
    const CwrTake t = cwr_take(ord, add, true);
    const int64_t a1 = card_available(ord);
    CwrCard& c = g_cwr[ord];
    const bool first = c.queues++ == 0;
    c.moved += t.moved;
    c.refused += t.refused;
    c.none += t.moved == 0 ? 1 : 0;
    c.bytes += t.bytes;
    if (a0 >= 0 && a1 >= 0) c.avail_delta += a1 - a0;
    if (first && t.moved > 0)
        RAD_INFO("lever CWR (RADIANCE_QUEUE_CWSR_RAM=1, tp8 loop D200): card %d: %d queue context save area(s) (%.2f MiB, the first "
                 "at 0x%llx: this queue's and any the runtime made on the card before it) moved to host memory%s; the driver's "
                 "available VRAM %+.2f MiB (every queue the core makes does the same; the budget's 'hardware queues' line "
                 "measures the rest)", ord, t.moved, (double)t.bytes / 1048576.0, (unsigned long long)t.at0,
                 t.via_rt ? " through the runtime's SVM prefetch" : "", a0 >= 0 && a1 >= 0 ? (double)(a1 - a0) / 1048576.0 : 0.0);
    if (t.moved == 0 && (c.none == 1 || t.refused > 0))
        RAD_WARN("lever CWR (RADIANCE_QUEUE_CWSR_RAM=1, tp8 loop D200): card %d: queue %d's context save area was %s (%zu new "
                 "range(s) the queue call mapped); it stays in VRAM", ord, c.queues,
                 t.refused > 0 ? "refused by the driver's SVM call" : "not found as an SVM range of this card", add.size());
}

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
    s->late = g_streams_sealed.load(std::memory_order_acquire);   /* lever ASK (tp8 loop P155) */
    /* lever CWR (tp8 loop D200): the maps before the queue, under the lock that keeps another card's queue out of the diff */
    const bool cwr = cwr_on();
    std::unique_lock<std::mutex> cwr_lk;
    std::vector<cwr::Range> cwr_before;
    if (cwr) {
        cwr_lk = std::unique_lock<std::mutex>(g_cwr_mu);
        cwr_before = cwr::anon_rw(self_maps());
    }
    if (hsa_queue_create(d.agent, kQueuePackets, HSA_QUEUE_TYPE_SINGLE, on_queue_error, s.get(),
                         UINT32_MAX, UINT32_MAX, &s->q) != HSA_STATUS_SUCCESS) {
        device_set_error("rad_stream_create: hsa_queue_create failed on device %d", ord);
        return RAD_E_DEVICE;
    }
    if (cwr) {
        cwr_move(ord, cwr_before);
        cwr_lk.unlock();
    }
    s->mask = s->q->size - 1;
    hsa_amd_profiling_set_profiler_enabled(s->q, 1);
    if (high_priority) hsa_amd_queue_set_priority(s->q, HSA_AMD_QUEUE_PRIORITY_HIGH);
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
std::atomic<int64_t> g_waitk_kernels{0}, g_waitk_met{0}, g_waitk_captured{0}, g_waitk_late{0};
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
    /* tp8 loop W1s (PREFILL round 42): fn4 aql_waitk (106) once set, so a start A / Bs the lever in process; unset it is
     * RADIANCE_AQL_WAITK's same parse (fn4_switch.cpp env_aql_waitk = waitk_mode_of), i.e. m. */
    const int sw = rad::fn4::aql_waitk();
    return sw >= 0 ? sw : m;
}
void waitk_line(int mode) {
    using clk = std::chrono::steady_clock;
    static std::atomic<int64_t> next_ms{0};
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(clk::now().time_since_epoch()).count();
    int64_t n = next_ms.load(std::memory_order_relaxed);
    if (now < n || !next_ms.compare_exchange_strong(n, now + 60000, std::memory_order_relaxed)) return;
    if (n == 0) return;                               /* the first wait arms the minute */
    std::fprintf(stderr, "aql: WAITK %d since start: %lld wait kernels (%lld on late streams: lever ASK, mode 3), %lld waits met at enqueue, "
                 "%lld in a tape capture (tp8 loop W1)\n",
                 mode, (long long)g_waitk_kernels.load(std::memory_order_relaxed), (long long)g_waitk_late.load(std::memory_order_relaxed),
                 (long long)g_waitk_met.load(std::memory_order_relaxed),
                 (long long)g_waitk_captured.load(std::memory_order_relaxed));
}
void wait_ahead(Stream* s, hsa_signal_t h, int need) {
    const int mode0 = waitk_mode();
    if (mode0 <= 0 || !h.handle) return;
    const int mode = waitk_eff(mode0, need, s->late);   /* lever ASK (tp8 loop P155): mode 3 = event waits on late streams only */
    if (mode < need) return;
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
        if (rc == 0) {
            g_waitk_kernels.fetch_add(1, std::memory_order_relaxed);
            if (s->late) g_waitk_late.fetch_add(1, std::memory_order_relaxed);
        }
    }
    waitk_line(mode0);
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
        /* Lever CTA: a block a chained record past the packed blocks (and their pad slot), packed densely: a group's blocks start
         * 64 bytes apart (o_j), each one's arguments end by RAD_CHAIN_KARG_OFF and its record sits at o_j + RAD_CHAIN_KARG_OFF, so
         * no block's arguments meet another's record (15 blocks of <= 64-byte arguments in 2 KB, not 15 KB: fewer pages read). */
        const size_t cta_base = ((t->karg_host.size() + kKargSlot + kKargSlot - 1) / kKargSlot) * kKargSlot;
        std::vector<size_t> cta_off;   /* a chained record's block, from cta_base, in rec order */
        size_t cta_end = 0;
        if (cta_on()) {   /* aql.h cta_pack (tp8 loop W8: the same places, checked on the host by device_test) */
            std::vector<uint32_t> lens;
            for (const TapeRec& r : t->rec)
                if (r.kind == kTapeDispatch && r.chain && r.s->chain_ctr && r.karg_len <= RAD_CHAIN_KARG_OFF) lens.push_back(r.karg_len);
            cta_off.resize(lens.size());
            cta_end = cta_pack(lens.data(), lens.size(), RAD_CHAIN_KARG_OFF, RAD_CHAIN_REC_BYTES, cta_off.data());
        }
        const size_t ncta = cta_off.size();
        const size_t kbytes = ncta ? cta_base + ((cta_end + 63) & ~size_t(63)) : t->karg_host.size() + kKargSlot;
        /* Padded by a slot: a chained kernel played from here reads its record's place
         * (RAD_CHAIN_KARG_OFF) past its own arguments. */
        hsa_amd_memory_pool_t pool = d.host_kargs ? G().host_fine : d.vram;
        hsa_agent_t peer = d.host_kargs ? d.agent : G().cpu;
        if (hsa_amd_memory_pool_allocate(pool, kbytes, 0, &ka) !=
                HSA_STATUS_SUCCESS ||
            hsa_amd_agents_allow_access(1, &peer, nullptr, ka) != HSA_STATUS_SUCCESS) {
            if (ka) hsa_amd_memory_pool_free(ka);
            device_set_error("the pass cannot be recorded: %zu bytes of kernel arguments could "
                             "not be placed in %s", t->karg_host.size(),
                             d.host_kargs ? "pinned host memory" : "VRAM");
            tape_free(t);
            return nullptr;
        }
        std::memcpy(ka, t->karg_host.data(), t->karg_host.size());
        t->karg = static_cast<char*>(ka);
        /* The pad past the packed blocks is zeroed: memory a freed tape's blocks or a freed queue's argument ring held may come
         * back here, and a stale record in it would be accepted by an unchained play of the last packed record (its tail reads
         * the pad). tp8 loop W8: always (was: under lever CIK only) -- a chain-capable module's kernel reads the tail with CIK
         * off too, and so does a named chained form played unchained; ~1 KB a placed tape. */
        std::memset(t->karg + t->karg_host.size(), 0, (ncta ? cta_base : t->karg_host.size() + kKargSlot) - t->karg_host.size());
        if (ncta) {
            std::vector<unsigned char> img((cta_end + 63) & ~size_t(63), 0);
            size_t j = 0;
            for (TapeRec& r : t->rec) {
                if (!(r.kind == kTapeDispatch && r.chain && r.s->chain_ctr && r.karg_len <= RAD_CHAIN_KARG_OFF)) continue;
                const size_t o = cta_off[j++];
                std::memcpy(img.data() + o, t->karg_host.data() + r.karg_off, r.karg_len);
                uint64_t rec[4];
                rec[0] = RAD_CHAIN_MAGIC;
                rec[1] = 0;
                rec[2] = (uint64_t)(uintptr_t)r.s->chain_ctr;
                rec[3] = rec[0] ^ rec[1] ^ rec[2] ^ RAD_CHAIN_CHECK;
                std::memcpy(img.data() + o + RAD_CHAIN_KARG_OFF, rec, sizeof rec);
                r.karg_t0 = t->karg + cta_base + o;
            }
            std::memcpy(t->karg + cta_base, img.data(), img.size());
        }
        _mm_sfence();
        note_alloc(ka, (int64_t)(ncta ? kbytes : t->karg_host.size()), -1);
        for (TapeRec& r : t->rec)
            if (r.kind == kTapeDispatch) r.pkt.kernarg_address = t->karg + r.karg_off;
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
    return r.kind == kTapeDispatch && r.ika ? 1 : 0;
}

int a_tape_set_noacq(RadTape rt, int i, int on) {
    Tape* t = tape_of(rt);
    if (!t || i < 0 || i >= (int)t->rec.size() || t->rec[(size_t)i].kind != kTapeDispatch)
        return RAD_E_INVAL;
    /* bit 0: the acquire rule's mark (any kernel); bit 1: lever IKA's (only a self-acquiring kernel, TapeRec::ika); bit 2 (tp8 loop
     * W3s): the rule's mark under IKA's windows */
    t->rec[(size_t)i].noacq = (on & 1) ? 1 : 0;
    t->rec[(size_t)i].ikaok = (on & 2) ? 1 : 0;
    t->rec[(size_t)i].noacq_ika = (on & 4) ? 1 : 0;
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
};

struct Stamps {
    std::mutex   mu;
    int          every = 0;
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
    /* DRAFTER round 77 (lever STG, RADIANCE_AQL_STAMP_GATE=PATH): a pass is stamped only while PATH exists, so one start can
     * hold stamped and unstamped cells. A stamp costs its dispatch +2.5..+3.4 us of card time when the dispatch waits for the
     * one before it (r77: the packet's completion signal; out/r77a / r77c), so a stamped cell is not a speed cell. Looked at
     * when a pass begins, at most once in kGateNs; -1 = not looked at yet. */
    std::string  gate;
    int          gate_open = -1;
    uint64_t     gate_next_ns = 0;
    int          ord = 0;            /* tp8 loop D83: the card these stamps are of */
};
constexpr uint64_t kGateNs = 20000000;   /* 20 ms */
/* tp8 loop D83 (RADIANCE_AQL_STAMP_CARDS=N, 1 .. kStampCards; unset / 1 = card 0 alone, as before): the same stamps on cards
 * 0 .. N - 1 of the process, one Stamps a card -- its own pass count (every rank plays the same passes, so pass p is the same
 * pass on every card), signals, drain thread and gate read -- into one file a card: card 0 RADIANCE_AQL_STAMP_OUT's (or the
 * default) file as before, card k the same name with "-c<k>" before ".csv" (after it, without one). The times are read from
 * that card's agent; HSA gives them in the system-time domain, so a dispatch's start / end compare across the cards: the
 * per-rank profile card 0's stamps cannot give (an all-reduce's wait for the last rank, a rank's longer expert chain). Card
 * 0's instance is built exactly as before; a card past N (or past kStampCards) gets an instance with every = 0. */
constexpr int kStampCards = 8;

void stamps_at_exit();
void stamps_drain_loop(Stamps* st);

/* tp8 loop D83: card k's file name from card 0's */
std::string stamps_card_path(const std::string& p0, int k) {
    const size_t n = p0.size();
    if (n >= 4 && p0.compare(n - 4, 4, ".csv") == 0) return p0.substr(0, n - 4) + fmt("-c%d.csv", k);
    return p0 + fmt("-c%d", k);
}

Stamps& stamps(int ord = 0) {
    /* kStampCards + 1: the last stays off, for a card past the table */
    static Stamps** all = [] {
        Stamps** a = new Stamps*[kStampCards + 1]();
        const char* n = std::getenv("RADIANCE_AQL_STAMP");
        const int every = n ? std::max(0, std::atoi(n)) : 0;
        const char* o = std::getenv("RADIANCE_AQL_STAMP_OUT");
        const std::string p0 = o && *o ? std::string(o) : fmt("/tmp/radiance-stamps-%d.csv", (int)getpid());
        int cards = 1;
        if (const char* c = std::getenv("RADIANCE_AQL_STAMP_CARDS")) {
            const int v = std::atoi(c);
            if (v >= 1 && v <= kStampCards) cards = v;
            else RAD_WARN("device: RADIANCE_AQL_STAMP_CARDS=%s is not 1 .. %d: card 0 alone (tp8 loop D83)", c, kStampCards);
        }
        for (int k = 0; k <= kStampCards; ++k) {
            Stamps* x = new Stamps();
            x->ord = k;
            x->every = k < cards ? every : 0;
            x->path = k == 0 ? p0 : stamps_card_path(p0, k);
            a[k] = x;
            if (!x->every) continue;
            if (k == 0)
                RAD_WARN("device: RADIANCE_AQL_STAMP times every dispatch of one pass in %d on card 0, "
                         "into %s", x->every, x->path.c_str());
            else
                RAD_WARN("device: RADIANCE_AQL_STAMP_CARDS=%d -- card %d's dispatches too, the same passes, into %s "
                         "(tp8 loop D83)", cards, k, x->path.c_str());
            /* tp8 loop D43: the reading off the plays' thread (the thread never calls stamps(): it is given x) */
            const char* d = std::getenv("RADIANCE_AQL_STAMP_DRAIN");
            x->drain_th = d && std::atoi(d) > 0;
            if (x->drain_th) {
                x->th = std::thread(stamps_drain_loop, x);
                if (k == 0)
                    RAD_WARN("device: RADIANCE_AQL_STAMP_DRAIN=1 -- a thread of its own reads the stamps' signals and writes "
                             "the lines; card 0's plays only take signals (tp8 loop D43)");
            }
            const char* g = std::getenv("RADIANCE_AQL_STAMP_GATE");
            if (g && *g) {
                x->gate = g;
                if (k == 0)
                    RAD_WARN("device: RADIANCE_AQL_STAMP_GATE=%s -- a pass is stamped only while that file exists (looked at "
                             "once in 20 ms at most; DRAFTER round 77, lever STG)", g);
            }
        }
        if (every) std::atexit(stamps_at_exit);
        return a;
    }();
    return *all[ord >= 0 && ord < kStampCards ? ord : kStampCards];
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
    if (std::ftell(st.out) == 0)
        std::fputs("pass,seq,queue,kernel,ordered,chained,start_ns,end_ns,play,records\n", st.out);
    return true;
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

/* With st.mu held (lever STG): whether the pass that begins now may be stamped. No gate = always; else the gate file's
 * presence, looked at once in kGateNs at most; each change is told with the pass count, so a reader can split the cells. */
bool stamps_gate(Stamps& st) {
    if (st.gate.empty()) return true;
    const uint64_t now = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch()).count();
    if (st.gate_open < 0 || now >= st.gate_next_ns) {
        const int open = ::access(st.gate.c_str(), F_OK) == 0 ? 1 : 0;
        if (open != st.gate_open)
            RAD_WARN("device: RADIANCE_AQL_STAMP_GATE %s: stamps %s at pass %" PRIu64, st.gate.c_str(),
                     open ? "ON" : "OFF", st.passes);
        st.gate_open = open;
        st.gate_next_ns = now + kGateNs;
    }
    return st.gate_open == 1;
}

uint64_t stamps_ns(uint64_t t) {
    return (uint64_t)((unsigned __int128)t * 1000000000u / G().ts_freq);
}

/* With st.mu held. Rows are read in issue order, so one still running holds back the rows after
 * it, which a later call reads. */
void stamps_read(Stamps& st, bool wait) {
    bool wrote = false;
    while (!st.rows.empty()) {
        const StampRow w = st.rows.front();
        if (hsa_signal_load_scacquire(w.h) != 0 &&
            (!wait || G().faulted.load(std::memory_order_acquire) ||
             hsa_signal_wait_scacquire(w.h, HSA_SIGNAL_CONDITION_EQ, 0, G().ts_freq / 10,
                                       HSA_WAIT_STATE_ACTIVE) != 0))
            break;
        hsa_amd_profiling_dispatch_time_t t{};
        const bool timed = hsa_amd_profiling_get_dispatch_time(G().dev[(size_t)st.ord].agent, w.h, &t) ==
                           HSA_STATUS_SUCCESS;
        if (w.own) st.free.push_back(w.h);
        else stamp_hold(w.h, false);
        st.rows.pop_front();
        if (!stamps_file(st)) continue;
        std::fprintf(st.out, "%" PRIu64 ",%d,%u,%s,%d,%d,", w.pass, w.seq, w.queue,
                     stamps_kernel(st, w.kernel).c_str(), (int)w.ordered, (int)w.chained);
        if (timed) std::fprintf(st.out, "%" PRIu64 ",%" PRIu64, stamps_ns(t.start), stamps_ns(t.end));
        else std::fputc(',', st.out);
        std::fprintf(st.out, ",%u,%u\n", w.play, w.records);
        wrote = true;
    }
    if (wrote) std::fflush(st.out);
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
        const bool file = stamps_file(st);
        for (const StampRow& w : got) {
            hsa_amd_profiling_dispatch_time_t t{};
            const bool timed = hsa_amd_profiling_get_dispatch_time(G().dev[(size_t)st.ord].agent, w.h, &t) ==
                               HSA_STATUS_SUCCESS;
            if (!file) continue;
            std::fprintf(st.out, "%" PRIu64 ",%d,%u,%s,%d,%d,", w.pass, w.seq, w.queue,
                         stamps_kernel(st, w.kernel).c_str(), (int)w.ordered, (int)w.chained);
            if (timed) std::fprintf(st.out, "%" PRIu64 ",%" PRIu64, stamps_ns(t.start), stamps_ns(t.end));
            else std::fputc(',', st.out);
            std::fprintf(st.out, ",%u,%u\n", w.play, w.records);
        }
        {
            std::lock_guard<std::mutex> lk(st.mu);
            for (const StampRow& w : got)
                if (w.own) st.free.push_back(w.h);
        }
        for (const StampRow& w : got)
            if (!w.own) stamp_hold(w.h, false);
        if (file) std::fflush(st.out);
    }
}

void stamps_at_exit() {
    for (int k = 0; k < kStampCards; ++k) {   /* tp8 loop D83: every card's (card 0's alone unless STAMP_CARDS) */
        Stamps& st = stamps(k);
        if (!st.every) continue;
        if (st.th.joinable()) {   /* tp8 loop D43: the thread's last lines first; then the rest as before */
            st.th_stop.store(true, std::memory_order_release);
            st.th.join();
        }
        std::lock_guard<std::mutex> lk(st.mu);
        stamps_read(st, true);
        if (st.out) std::fclose(st.out);
        st.out = nullptr;
        st.out_failed = true;
    }
}

/* The stamping of one play: a signal for each of its dispatches, taken up front so the play
 * takes the lock twice rather than once a dispatch. */
struct StampRun {
    bool     on = false;
    int      ord = 0;                /* tp8 loop D83: the card of the play */
    uint64_t pass = 0;
    uint32_t play = 0;
    uint32_t records = 0;
    std::vector<hsa_signal_t> sig;
    size_t   used = 0;
    std::vector<StampRow> rows;

    void begin(const Tape* t, int from, int to) {
        if (!stamps(0).every || from >= to) return;
        ord = t->rec[(size_t)from].s->ord;   /* tp8 loop D83: card 0 alone unless RADIANCE_AQL_STAMP_CARDS */
        Stamps& st = stamps(ord);
        if (!st.every) return;
        std::lock_guard<std::mutex> lk(st.mu);
        if (!st.drain_th) stamps_read(st, false);   /* tp8 loop D43: with the drain thread, the thread reads them */
        if (from == 0) {
            st.tape = ++st.passes % (uint64_t)st.every == 0 && stamps_gate(st) ? t : nullptr;
            st.play = 0;
        }
        if (!st.tape || st.tape != t) return;
        size_t n = 0;
        for (int i = from; i < to; ++i) n += t->rec[(size_t)i].kind == kTapeDispatch;
        while (sig.size() < n) {
            hsa_signal_t h{};
            if (!st.free.empty()) {
                h = st.free.back();
                st.free.pop_back();
            } else if (st.made < kStampSignals &&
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
            st.tape = nullptr;
            if (!st.full_told) {
                st.full_told = true;
                RAD_WARN("device: RADIANCE_AQL_STAMP: %zu signals are in flight, pass %" PRIu64
                         " and any pass that finds them so are stamped in part", st.made, st.passes);
            }
        }
        on = true;
        pass = st.passes;
        play = st.play++;
        records = (uint32_t)t->rec.size();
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
        w.queue = r.s->id;
        w.seq = seq;
        w.play = play;
        w.records = records;
        w.pass = pass;
        w.kernel = r.pkt.kernel_object;
        rows.push_back(w);
    }
    void end() {
        if (sig.empty()) return;
        Stamps& st = stamps(ord);
        std::lock_guard<std::mutex> lk(st.mu);
        st.free.insert(st.free.end(), sig.begin() + (std::ptrdiff_t)used, sig.end());
        st.rows.insert(st.rows.end(), rows.begin(), rows.end());
    }
};

/* tp8 loop D156 (RADIANCE_AQL_STAMP_LIVE=1): see the declaration above dispatch(). */
bool stamp_live_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_AQL_STAMP_LIVE");
        const bool v = e && std::atoi(e) > 0;
        if (v && stamps(0).every)
            RAD_WARN("device: RADIANCE_AQL_STAMP_LIVE=1 -- a live dispatch inside a stamped pass is stamped too (seq -1, the play "
                     "index it followed; tp8 loop D156)");
        return v;
    }();
    return on;
}

bool stamp_live_take(int ord, hsa_signal_t* h, uint64_t* pass, uint32_t* play, uint32_t* records) {
    Stamps& st = stamps(ord);
    if (!st.every) return false;
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.tape) return false;   /* no stamped pass in progress on this card */
    if (!st.free.empty()) {
        *h = st.free.back();
        st.free.pop_back();
    } else if (st.made < kStampSignals &&
               hsa_amd_signal_create(1, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, h) == HSA_STATUS_SUCCESS) {
        ++st.made;
    } else {
        return false;
    }
    hsa_signal_silent_store_relaxed(*h, 1);
    *pass = st.passes;
    *play = st.play;
    *records = (uint32_t)st.tape->rec.size();
    return true;
}

void stamp_live_note(int ord, hsa_signal_t h, bool used, uint32_t queue, uint64_t kernel, uint64_t pass, uint32_t play,
                     uint32_t records) {
    Stamps& st = stamps(ord);
    std::lock_guard<std::mutex> lk(st.mu);
    if (!used) {
        st.free.push_back(h);
        return;
    }
    StampRow w;
    w.h = h;
    w.own = true;
    w.queue = queue;
    w.seq = -1;
    w.play = play;
    w.records = records;
    w.pass = pass;
    w.kernel = kernel;
    st.rows.push_back(w);
}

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
};
constexpr uint32_t kDmaEnds = 4096;
DmaQueue g_dma[kMaxDevices];
DmaQueue g_dma_xp[kMaxDevices];   /* the expert prefetch's, on the card's second engine */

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

/* Whether card `ord`'s prefetch queue has finished list `k`, or a later one: its lists finish in
 * order, so the engine is then past every packet list `k` holds. */
bool xp_list_finished(int ord, uint32_t k) {
    if (ord < 0 || ord >= kMaxDevices) return true;
    const DmaQueue& q = g_dma_xp[ord];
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

/* Waits for the mark, then for the card's link gate if a collective has ever held it (under TP
 * the all-reduce shares the link and the step waits on it, not on these copies), copies, writes
 * `done`, then the list's number. RAD_XP_NO_YIELD skips the gate (rad_xp_list). */
int a_xp_list(int ord, void* mark, int n, const uint64_t* src, const uint64_t* dst, const uint64_t* bytes,
              uint32_t* done, uint32_t done_val, unsigned flags) {
    DmaQueue* dq = xp_queue(ord);
    if (!dq) return RAD_E_UNSUPPORTED;
    Sig* in = (Sig*)mark;
    DmaQueue* lane = dma_queue_open(ord);
    std::lock_guard<std::mutex> lk(dq->mu);
    int rc = RAD_OK;
    if (in) {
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
            in->xp_dev.store(ord, std::memory_order_release);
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
    for (int i = 0; rc == RAD_OK && i < n; ++i)
        for (uint64_t o = 0; rc == RAD_OK && o < bytes[i]; o += kSdmaMaxCopy) {
            const uint64_t len = std::min(kSdmaMaxCopy, bytes[i] - o);
            const uint64_t sa = src[i] + o, da = dst[i] + o;
            const uint32_t cp[7] = { kSdmaCopy, (uint32_t)(len - 1), 0u, (uint32_t)sa, (uint32_t)(sa >> 32),
                                     (uint32_t)da, (uint32_t)(da >> 32) };
            rc = dma_put(dq, cp, 7);
        }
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

/* tp8 loop D198 (lever SDK, DECODE round 143; DRAFTER NOTE 03:38 ADDENDUM 03:43 28.11.): RADIANCE_AQL_LIST_SDMA=0 (read once; unset /
 * 1 = today) runs every copy list (the mover's stage, fill and move lists, rad_memcpy_list_async) as the core's link-copy kernels on
 * the list's own stream instead of the card's SDMA queue, in list order, each waiting for the link gate before every 1-MiB piece
 * when the list yields (RAD_COPY_YIELD) and a collective has held the link -- the SDMA list's own pacing. Why (M, Xeon GPU1 r280i /
 * r280j and a pair card): a resident MXF chain at 3,009 rows runs +35..+50 % (Xeon) / +8..+18 % (pair) beside SDMA H2D copies,
 * -1 / -3 % beside the same copies as kernels; the link-copy kernel is one workgroup with 32 KiB in flight (28.9 GB/s, aql_blit.hip).
 * Same bytes (rule A). The next-layer prefetch's lists (a_xp_list, their own SDMA queue) are unchanged. */
extern "C" int rad_aql_blit_copy_gated(void* dst, const void* src, uint64_t bytes, void* stream, const void* gate,
                                       uint64_t piece_bytes);   /* aql_blit.hip (declared here, not in aql.h: fn4_switch.h includes it) */
extern "C" int rad_aql_blit_copy_gated_w(void* dst, const void* src, uint64_t bytes, void* stream, const void* gate,
                                         uint64_t piece_bytes, unsigned wgs);   /* dev1129 XPF lever XKP: W workgroups (aql_blit.hip) */
bool list_sdma_off() {
    static const bool off = [] {
        const char* e = std::getenv("RADIANCE_AQL_LIST_SDMA");
        const bool v = e && e[0] == '0' && !e[1];
        if (v)
            std::fprintf(stderr, "radiance: aql: RADIANCE_AQL_LIST_SDMA=0 -- copy lists run as the core's link-copy kernels on their "
                                 "stream, paced by the link gate, not on the SDMA queue (lever SDK, tp8 loop D198)\n");
        else if (e && *e && !(e[0] == '1' && !e[1]))
            std::fprintf(stderr, "radiance: aql: RADIANCE_AQL_LIST_SDMA=%s is not 0 / 1: copy lists stay on the SDMA queue\n", e);
        return v;
    }();
    return off;
}

/* One list segment as a link-copy kernel (lever SDK): a_memcpy_async's fences, the gated link kernel when either side is off the
 * card, the full-grid copy when both are on it (no link to share). */
int memcpy_link_gated(void* dst, const void* src, int64_t bytes, RadStream rs, const void* gate, int wgs = 1) {
    Stream* s = ours(rs);
    if (!s) return RAD_E_INVAL;
    const void* gd = nullptr;
    const void* gs = nullptr;
    const Loc ld = locate(dst, s, &gd);
    const Loc ls = locate(src, s, &gs);
    if (ld == kPageable || ls == kPageable) return a_memcpy_async(dst, src, bytes, rs);
    const uint8_t fence = (ls != kDevLocal ? kFenceAcquireSystem : 0) | (ld != kDevLocal ? kFenceReleaseSystem : 0);
    if (fence == 0) return blit_copy(s, (void*)gd, gs, bytes, 0);
    set_next_fence(fence);
    /* lever XKP (dev1129 XPF): more than one workgroup only when the list asked for it; one = lever SDK's launch as it was */
    const int rc = wgs > 1 ? rad_aql_blit_copy_gated_w((void*)gd, gs, (uint64_t)bytes, s, gate, kYieldBytes, (unsigned)wgs)
                           : rad_aql_blit_copy_gated((void*)gd, gs, (uint64_t)bytes, s, gate, kYieldBytes);
    set_next_fence(0);
    return rc < 0 ? RAD_E_DEVICE : RAD_OK;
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
        /* lever SDK (tp8 loop D198): kernels on this stream, paced as the SDMA list would be; lever XKP (dev1129 XPF): the same for a
         * list its caller marked RAD_COPY_KERNEL, with RAD_COPY_KWG workgroups a copy (SDK alone: one) */
        if (list_sdma_off() || (flags & RAD_COPY_KERNEL)) {
            const int wgs = (flags & RAD_COPY_KERNEL) ? RAD_COPY_KWG_OF(flags) : 1;
            const void* gate = nullptr;
            if (flags & RAD_COPY_YIELD) {
                std::lock_guard<std::mutex> lk(dq->mu);
                if (dq->ever_held && dq->gate.handle)
                    gate = (const void*)((uint64_t)dq->gate.handle + offsetof(amd_signal_t, value));
            }
            for (const Dma& c : dma) RAD_TRY(memcpy_link_gated(c.seg->dst, c.seg->src, c.seg->bytes, rs, gate, wgs));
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
            const uint64_t ia = sig_value_addr(in), oa = sig_value_addr(out);
            const uint32_t poll[6] = { kSdmaPoll | (3u << 28) /* equal */ | (1u << 31) /* memory */,
                                       (uint32_t)ia, (uint32_t)(ia >> 32), 0u, 0xffffffffu,
                                       10u /* interval */ | (0xfffu << 16) /* retry forever */ };
            rc = dma_put(dq, poll, 6);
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
    c.late_kernels = g_waitk_late.load(std::memory_order_relaxed);
    return c;
}
void waitk_set_for_test(int mode) { g_waitk_test.store(mode < 0 ? -1 : mode >= 3 ? 3 : mode, std::memory_order_relaxed); }
void streams_seal() {
    if (g_streams_sealed.exchange(true, std::memory_order_acq_rel)) return;
    size_t live = 0;
    {
        std::lock_guard<std::mutex> lk(G().streams_mu);
        live = G().streams.size();
    }
    std::fprintf(stderr, "aql: the engine's streams sealed at serve (%zu live): a stream made from here on is late -- fn4 aql_waitk 3 (lever ASK, "
                         "tp8 loop P155) puts WAITK's kernel ahead of a pending event wait on a late stream only\n", live);
}
bool waitk_stream_late(const void* rs) {
    const Stream* s = ours(rs);
    return s && s->late;
}
/* Lever CWR (tp8 loop D200): at bring-up's end (Engine, before the settle check) every card's save areas still in VRAM -- a queue
 * the runtime made after the card's first core queue (a copy or fill queue of its own, made at first use) -- moved too, so the
 * settle lines see them free; one line a card (also when none is left: the census). A no-op unless RADIANCE_QUEUE_CWSR_RAM=1. */
void cwsr_settle_sweep() {
    if (!cwr_on()) return;
    std::lock_guard<std::mutex> lk(g_cwr_mu);
    const std::vector<cwr::Range> all = cwr::anon_rw(self_maps());
    for (int ord = 0; ord < (int)G().dev.size() && ord < 64; ++ord) {
        const int64_t a0 = card_available(ord);
        const CwrTake t = cwr_take(ord, all, false);
        const int64_t a1 = card_available(ord);
        const CwrCard& c = g_cwr[ord];
        RAD_INFO("lever CWR (RADIANCE_QUEUE_CWSR_RAM=1, tp8 loop D200): card %d at bring-up's end: %d more save area(s) in VRAM moved "
                 "(%.2f MiB%s, %d refused; the driver's available VRAM %+.2f MiB); so far %d core queue(s) made, %d area(s) moved at "
                 "them (%.2f MiB), %d queue(s) with none found", ord, t.moved, (double)t.bytes / 1048576.0,
                 t.via_rt ? ", through the runtime" : "", t.refused, a0 >= 0 && a1 >= 0 ? (double)(a1 - a0) / 1048576.0 : 0.0,
                 c.queues, c.moved, (double)c.bytes / 1048576.0, c.none);
    }
}
int waitk_mode_now() { return waitk_mode(); }
bool ika_live_now() { return ika_on() && rad::fn4::aql_ika() >= 1; }
bool ikb_live_now() { return ika_on() && rad::fn4::aql_ika() >= 2; }
bool cbl_live_now() { return cik_on() && ika_on() && rad::fn4::aql_ika() == 3; }
void crd_set_for_test(int cap) { g_crd_test.store(cap < 0 ? -1 : cap > 1023 ? 1023 : cap, std::memory_order_relaxed); }
}  // namespace aql

size_t aql_code_registered(void) { return a_code_mark(); }

/* tp8 loop F24: every registered fat binary's code object on card `device` now, as its first launch would load it (resolve ->
 * module_load: the same image choice, the same executable), so that no module is loaded while the engine serves. */
/* Lever COU (tp8 loop D165): RADIANCE_AQL_PRELOAD_SKIP's keys, read once (the text, or the file an '@' names); the words that
 * are not keys warned about once. */
static const std::vector<uint64_t>& preload_skip_set() {
    static const std::vector<uint64_t> keys = [] {
        std::vector<uint64_t> k;
        const char* e = std::getenv("RADIANCE_AQL_PRELOAD_SKIP");
        if (!e || !*e) return k;
        std::string text = e;
        if (text[0] == '@') {
            FILE* f = std::fopen(text.c_str() + 1, "rb");
            if (!f) {
                RAD_WARN("RADIANCE_AQL_PRELOAD_SKIP=%s: the file cannot be read; every module is preloaded (lever COU, tp8 loop D165)", e);
                return k;
            }
            text.clear();
            char buf[4096];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
            std::fclose(f);
        }
        std::string bad;
        k = aql::preload_skip_keys(text, &bad);
        if (!bad.empty())
            RAD_WARN("RADIANCE_AQL_PRELOAD_SKIP: '%s' %s not a module key (1-12 hex digits); ignored (lever COU, tp8 loop D165)",
                     bad.c_str(), bad.find(' ') == std::string::npos ? "is" : "are");
        return k;
    }();
    return keys;
}

int aql_code_preload(int device, AqlPreload* out) {
    using namespace aql;
    if (out) *out = AqlPreload{};
    if (!G().ok || device < 0 || (size_t)device >= G().dev.size()) return RAD_E_UNSUPPORTED;
    const std::vector<uint64_t>& skip = preload_skip_set();
    /* lever COU: under RADIANCE_AQL_CODE_USE=1 every module's key is made here, at bring-up (one hash a module image) */
    static const bool cou_keys = [] {
        const char* e = std::getenv("RADIANCE_AQL_CODE_USE");
        return e && !std::strcmp(e, "1");
    }();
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
        if (cou_keys) (void)image_key(im);
        if (!skip.empty()) {   /* lever COU (tp8 loop D165): a named module stays unloaded; its first launch loads it */
            const uint64_t key = image_key(im);
            if (std::find(skip.begin(), skip.end(), key) != skip.end()) {
                m->skipped[device] = true;
                ++p.skipped;
                p.skipped_bytes += (int64_t)im.size;
                continue;
            }
        }
        std::string why;
        if (module_load(m, device, im, &why)) { ++p.loaded; p.bytes += (int64_t)im.size; }
        else ++p.failed;
    }
    p.skip_keys = (int64_t)skip.size();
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

/* Lever COU (tp8 loop D165; log only): card `device`'s modules by load and use (device.h). */
int aql_code_use(int device, AqlCodeUse* out, std::vector<AqlModuleRef>* never) {
    using namespace aql;
    if (out) *out = AqlCodeUse{};
    if (never) never->clear();
    if (!G().ok || device < 0 || (size_t)device >= G().dev.size() || device >= kMaxDevices) return RAD_E_UNSUPPORTED;
    const std::vector<std::string>& isas = G().dev[(size_t)device].isas;
    if (isas.empty()) return RAD_E_UNSUPPORTED;
    std::vector<Module*> mods;
    {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        for (Module* m : r.order)
            if (m && std::find(mods.begin(), mods.end(), m) == mods.end()) mods.push_back(m);
        for (const auto& kv : r.by_handle)
            if (kv.second && std::find(mods.begin(), mods.end(), kv.second) == mods.end()) mods.push_back(kv.second);
    }
    AqlCodeUse u;
    for (Module* m : mods) {
        std::lock_guard<std::mutex> lk(m->mu);
        const bool used = m->used[device].load(std::memory_order_relaxed);
        auto it = m->image.find(isas.front());
        ModuleImage* im = it != m->image.end() && it->second.co ? &it->second : nullptr;
        const int64_t bytes = im ? (int64_t)im->size : 0;
        if (m->skipped[device]) {
            ++u.skipped;
            u.skipped_bytes += bytes;
            if (m->loaded[device]) ++u.skipped_late;
        }
        if (!m->loaded[device] || !m->load_err[device].empty() || !im) continue;
        ++u.loaded;
        u.loaded_bytes += bytes;
        if (used) {
            ++u.used;
            u.used_bytes += bytes;
        } else if (never) {
            AqlModuleRef r;
            r.key = image_key(*im);   /* made at the preload under RADIANCE_AQL_CODE_USE=1: no hashing here */
            r.bytes = bytes;
            r.name = im->first_kernel;
            never->push_back(std::move(r));
        }
    }
    if (never)
        std::sort(never->begin(), never->end(), [](const AqlModuleRef& a, const AqlModuleRef& b) {
            return a.bytes != b.bytes ? a.bytes > b.bytes : a.key < b.key;
        });
    if (out) *out = u;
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
        g_aql.fault_mark = a_fault_mark;   /* tp8 loop D157 / D158 */
        g_aql.tape_destroy = a_tape_destroy;
        g_aql.stream_gate = a_stream_gate;
        g_aql.gate_open = a_gate_open;
        g_aql.gate_room = a_gate_room;
        g_aql.event_dma = a_event_dma;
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

}  // extern "C"

#else

#include "aql.h"

namespace rad {
namespace aql {
/* A build without the AQL backend hands out no ride. */
bool ride_reusable(void*) { return false; }
/* ... and issues no wait kernel (tp8 loop W1). */
WaitkCounts waitk_counts() { return WaitkCounts{}; }
void waitk_set_for_test(int) {}
int waitk_mode_now() { return 0; }
void streams_seal() {}
bool waitk_stream_late(const void*) { return false; }
void cwsr_settle_sweep() {}
bool ika_live_now() { return false; }
bool ikb_live_now() { return false; }
bool cbl_live_now() { return false; }
void crd_set_for_test(int) {}
}  // namespace aql
}  // namespace rad

#endif /* RAD_HAVE_HIP */
