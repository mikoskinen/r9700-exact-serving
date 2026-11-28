/* device_test.cpp -- the device layer against its own contract.
 *
 * The ordering tests matter most. A backend whose "async" calls execute inline lets every ordering
 * bug above it (a missing rad_event_wait, a staging buffer reused before the mover's copy landed)
 * pass on the host backend and corrupt weights on a card. The event tests make out-of-order
 * execution produce wrong bytes, not just odd timestamps, and run each race several times.
 */
#include "rad_test.h"
#include "host_kargs_main.h"

#include "rad_internal.h"
#include "device/aql.h"
#include "device/device.h"
#include "device/directio.h"
#include "device/fault_marks.h"   /* tp8 loop D157 / D158 */
#include "runtime/xprefetch.h"     /* tp8 loop D158: rad::xo_cut */
#include "runtime/xo_dev.h"        /* tp8 loop D197: lever XOD's switch and library lookup */
#include "device/cwsr_ram.h"       /* tp8 loop D200: lever CWR */
#include "sched/advance.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <dirent.h>
#include <unistd.h>

using rad::DirectFile;
using rad::RAD_DIO_READ;
using rad::RAD_DIO_WRITE;
using rad::RAD_DIO_CREATE;
using rad::RAD_DIO_TRUNC;
using rad::RAD_DIO_ALLOW_BUFFERED;

namespace {

struct Stream {
    RadStream s = nullptr;
    explicit Stream(int hi = 0) { rad_stream_create(&s, hi); }
    ~Stream() { if (s) rad_stream_destroy(s); }
};

struct Event {
    RadEvent e = nullptr;
    Event() { rad_event_create(&e); }
    ~Event() { if (e) rad_event_destroy(e); }
};

/* A rad_dev_alloc allocation of `kind`, freed when it leaves scope (an early return included).
 * It converts to its pointer, so it reads like one. */
template <class T> struct DevBuf {
    T* p;
    int kind;
    DevBuf(int64_t bytes, int k) : p((T*)rad_dev_alloc(bytes, k)), kind(k) {}
    ~DevBuf() { if (p) rad_dev_free(p, kind); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    operator T*() const { return p; }
    T* operator->() const { return p; }
};

/* Deterministic filler, so a torn copy shows up as a mismatch at a known index. */
void fill(uint8_t* p, int64_t n, uint32_t seed) {
    uint32_t x = seed | 1u;
    for (int64_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        p[i] = (uint8_t)(x >> 24);
    }
}

/* False, with the case marked skipped, unless the backend has virtual memory management, and (with
 * `host_visible`) the elastic memory is host memory a test can read back. */
bool need_vmem(bool host_visible = false) {
    if (rad::VMem::supported() && (!host_visible || rad::device_is_host())) return true;
    radtest::skip("%s", host_visible ? "needs host-visible elastic memory"
                                     : "no virtual memory management on this backend");
    return false;
}

/* False, with the case marked skipped, on a card. */
bool need_host_backend() {
    if (rad::device_is_host()) return true;
    radtest::skip("host backend only");
    return false;
}

std::string temp_path(const char* tag) {
    /* The working directory (ctest's build directory), not /tmp: /tmp is usually tmpfs, which
     * refuses O_DIRECT, so only the buffered fallback would be exercised. */
    return rad::fmt("./rad_%s_test_%d.bin", tag, (int)getpid());
}

}  /* namespace */

/* ------------------------------------------------------------------ identity */

TEST(backend_reports_itself) {
    const char* name = rad::device_backend_name();
    CHECK(name && *name);
    CHECK_EQ(rad::device_is_host(), std::strcmp(name, "host") == 0);

    const int n = rad_dev_count();
    CHECK(n >= 1);

    RadDeviceProps p{};
    CHECK_OK(rad_dev_props(0, &p));
    CHECK(p.name[0] != '\0');
    CHECK(p.arch[0] != '\0');
    CHECK(p.vram_bytes > 0);
    CHECK(p.vram_free >= 0);
    CHECK(p.n_cu >= 1);
    CHECK(p.warp_size >= 1);
    CHECK_EQ(p.device_id, 0);
    if (rad::device_is_host()) {
        CHECK_EQ(p.is_host_backend, 1);
        CHECK_EQ(std::string(p.arch), std::string("host"));
    }
    /* Out of range is refused, not clamped: clamping a bad rank index would put two ranks on one
     * card. */
    CHECK(rad_dev_props(n, &p) < 0);
    CHECK(rad_dev_set(-1) < 0);
    CHECK_OK(rad_dev_set(0));
}

/* Chained launches are on only where the engine says the model's plugin measured a gain with its
 * drafter (rad_dev_chain_infer) and the backend is AQL, which writes the record a chained form
 * reads: on the host backend a plugin's ask leaves them off. Ends with them off again. */
TEST(chained_launches_follow_the_plugins_ask_on_the_aql_backend_only) {
    const bool aql = std::strcmp(rad::device_backend_name(), "aql") == 0;
    rad_dev_chain_infer(0);
    CHECK_EQ(rad_dev_chain_enabled(), 0);
    rad_dev_chain_infer(1);
    CHECK_EQ(rad_dev_chain_enabled(), aql ? 1 : 0);
    rad_dev_chain_infer(0);
    CHECK_EQ(rad_dev_chain_enabled(), 0);
}

TEST(host_vram_budget_comes_from_the_environment) {
    /* A real card reports its own VRAM. */
    if (!need_host_backend()) return;
    const char* old = std::getenv("RADIANCE_HOST_VRAM_MIB");
    const std::string saved = old ? old : "";

    setenv("RADIANCE_HOST_VRAM_MIB", "777", 1);
    RadDeviceProps p{};
    CHECK_OK(rad_dev_props(0, &p));
    CHECK_EQ(p.vram_bytes, (int64_t)777 << 20);

    unsetenv("RADIANCE_HOST_VRAM_MIB");
    CHECK_OK(rad_dev_props(0, &p));
    /* The default derives from physical RAM, so only a plausible lower bound can be checked. */
    CHECK(p.vram_bytes > (int64_t)64 << 20);

    if (!saved.empty()) setenv("RADIANCE_HOST_VRAM_MIB", saved.c_str(), 1);
}

/* ------------------------------------------------------------------ allocation */

TEST(alloc_free_roundtrip) {
    const int kinds[] = { RAD_MEM_DEVICE, RAD_MEM_HOST_PINNED, RAD_MEM_HOST, RAD_MEM_HOST_MAPPED };
    const int64_t n = 64 * 1024 + 17;   /* deliberately not a page multiple */

    for (int k : kinds) {
        void* p = rad_dev_alloc(n, k);
        CHECK(p != nullptr);
        if (!p) continue;

        /* Host-visible kinds are writable from here; a device allocation on a real card is not. */
        if (rad::device_is_host() || k != RAD_MEM_DEVICE) {
            auto* b = (uint8_t*)p;
            fill(b, n, (uint32_t)k + 5u);
            uint8_t expect[64];
            fill(expect, 64, (uint32_t)k + 5u);
            CHECK_EQ(std::memcmp(b, expect, 64), 0);
        }
        if (k == RAD_MEM_HOST_MAPPED) {
            /* The zero-copy site of spec §5.1: one allocation, addressable from both sides. */
            CHECK(rad_dev_host_ptr(p) != nullptr);
            CHECK(rad_dev_device_ptr(p) != nullptr);
            /* Invariant: both views are the same address on every backend. Ctx::bind_buffers
             * stores one base pointer per buffer, and the host activation arena is
             * RAD_MEM_HOST_MAPPED so a host-site op and a device kernel share it. HIP's unified
             * addressing guarantees this; where it fails, Ctx refuses to start. */
            CHECK_EQ(rad_dev_host_ptr(p), rad_dev_device_ptr(p));
            CHECK_EQ(rad_dev_host_ptr(p), p);
        }
        /* Host-visible allocations are page-aligned, so a pinned buffer can be an O_DIRECT target
         * with no bounce (directio.h). A device allocation only needs RAD_ALIGN_SUB, the
         * container's sub-block. */
        CHECK_EQ((uintptr_t)p % (k == RAD_MEM_DEVICE && !rad::device_is_host() ? 256u : 4096u), 0u);
        rad_dev_free(p, k);
    }

    CHECK(rad_dev_alloc(0, RAD_MEM_HOST) == nullptr);
    CHECK(rad_dev_alloc(-1, RAD_MEM_HOST) == nullptr);
    CHECK(rad_dev_alloc(16, 99) == nullptr);
    rad_dev_free(nullptr, RAD_MEM_HOST);   /* must not fault */
    CHECK(rad_dev_host_ptr(nullptr) == nullptr);
}

/* A pinned range larger than one pin is locked in pieces (core/device/aql.cpp, pin_pieces),
 * invisibly above the device layer: one base, every byte at the same address on the card, and
 * copies and fills across a piece boundary land whole. A fill of pageable memory is refused, so the
 * fill also checks no piece is treated as pageable. 2.5 GiB is a single-pin size an Intel VT-d host
 * refused; the crossed boundaries are whole GiBs. Under HSA_USE_SVM=0 (ctest's device_test_nosvm)
 * the range is one host-pool allocation and the same checks apply. */
TEST(a_pinned_range_larger_than_one_pin_is_one_range_on_the_card) {
    const int64_t gib = (int64_t)1 << 30;
    const int64_t n = 5 * (gib / 2) + 4096 + 17;
    const int64_t w = 8 << 20;
    Stream st;
    DevBuf<uint8_t> h(n, RAD_MEM_HOST_MAPPED);
    DevBuf<uint8_t> d(w, RAD_MEM_DEVICE);
    CHECK(h != nullptr);
    CHECK(d != nullptr);
    if (!h || !d) return;
    /* The host backend resolves only an allocation's base; interior addresses are checked on a
     * card only. */
    CHECK_EQ(rad_dev_device_ptr(h), (void*)h);
    if (!rad::device_is_host())
        for (int64_t off : { gib - 1, gib, 2 * gib - 4096, 2 * gib, n - 1 })
            CHECK_EQ(rad_dev_device_ptr(h + off), (void*)(h + off));

    std::string expect((size_t)w, '\0');
    for (int64_t b : { gib, 2 * gib }) {
        uint8_t* span = h + b - w / 2;
        fill(span, w, (uint32_t)(b >> 20));
        std::memcpy(expect.data(), span, (size_t)w);
        CHECK_OK(rad_memcpy_async(d, span, w, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        std::memset(span, 0, (size_t)w);
        CHECK_OK(rad_memcpy_async(span, d, w, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        CHECK_EQ(std::memcmp(span, expect.data(), (size_t)w), 0);
        CHECK_OK(rad_memset_async(span, 0xA5, w, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        CHECK(span[0] == 0xA5 && span[w / 2 - 1] == 0xA5 && span[w / 2] == 0xA5 && span[w - 1] == 0xA5);
    }
}

/* A device allocation the card cannot take is an error, even after a queue was destroyed. ROCm
 * 7.2's runtime handles a driver-refused VRAM allocation by walking every queue the process ever
 * created, destroyed ones included, and segfaults; the backend refuses such a request itself
 * (core/device/aql.cpp, "the room check"). The test destroys a stream first, then asks for the
 * whole card: more than the driver has left, but not more than one allocation may be, so without
 * the check it would reach the driver. */
TEST(an_allocation_the_card_cannot_take_is_refused_after_a_queue_was_destroyed) {
    if (rad::device_is_host()) SKIP("a card only");
    { Stream st; CHECK(st.s != nullptr); }
    RadDeviceProps p{};
    CHECK_OK(rad_dev_props(0, &p));
    void* d = rad_dev_alloc(p.vram_bytes, RAD_MEM_DEVICE);
    CHECK(d == nullptr);
    const char* why = rad_dev_last_error();
    CHECK(std::strstr(why, "on card 0: the driver has") != nullptr);
    CHECK(std::strstr(why, "this process") != nullptr);
    if (d) rad_dev_free(d, RAD_MEM_DEVICE);

    /* The card still serves an allocation it can take. */
    void* ok = rad_dev_alloc(8 << 20, RAD_MEM_DEVICE);
    CHECK(ok != nullptr);
    rad_dev_free(ok, RAD_MEM_DEVICE);
}

TEST(device_allocation_moves_vram_free) {
    /* On a card, other processes move it too. */
    if (!need_host_backend()) return;
    RadDeviceProps before{}, during{};
    CHECK_OK(rad_dev_props(0, &before));
    const int64_t n = 32 << 20;
    void* p = rad_dev_alloc(n, RAD_MEM_DEVICE);
    CHECK(p != nullptr);
    CHECK_OK(rad_dev_props(0, &during));
    /* The host backend must track vram_free, or a plan that overcommits a real card would pass
     * here. */
    CHECK_EQ(before.vram_free - during.vram_free, n);
    rad_dev_free(p, RAD_MEM_DEVICE);
    CHECK_OK(rad_dev_props(0, &during));
    CHECK_EQ(before.vram_free, during.vram_free);
}

/* ------------------------------------------------------------------ transfers */

TEST(memcpy_async_then_stream_sync) {
    const int64_t n = 4 << 20;
    Stream st;
    CHECK(st.s != nullptr);

    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(n, RAD_MEM_HOST);
    CHECK(src && dst);
    if (!src || !dst) return;

    fill(src, n, 0xC0FFEEu);
    std::memset(dst, 0, (size_t)n);

    CHECK_OK(rad_memcpy_async(dst, src, n, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(std::memcmp(dst, src, (size_t)n), 0);

    /* Zero bytes is a no-op, not an error, so callers need no branch for an empty span. */
    CHECK_OK(rad_memcpy_async(dst, src, 0, st.s));
}

/* A list copy hands many copies to the card's DMA engine at once, so errors appear at segment
 * boundaries: a copy offset, short, or overrunning its neighbour. Dozens of copies, 16 B to ~200
 * KiB, sources out of order, destinations separated by sentinel gaps, odd lengths and unaligned
 * sources; the result is read back by an ordinary copy on the same stream, which must wait for the
 * list. */
TEST(memcpy_list_async_copies_every_segment_and_nothing_else) {
    const int nseg = 77;
    const int64_t gap = 48, slab = 16 << 20;
    Stream st;
    DevBuf<uint8_t> src(slab, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dev(slab, RAD_MEM_DEVICE);
    DevBuf<uint8_t> back(slab, RAD_MEM_HOST_PINNED);
    CHECK(src && dev && back);
    if (!src || !dev || !back) return;
    fill(src, slab, 0x5EC5u);

    std::vector<RadCopySeg> segs;
    std::vector<int64_t> s_off, d_off, len;
    int64_t d = 0, s = slab;
    for (int i = 0; i < nseg; ++i) {
        int64_t n = 16 * (1 + (int64_t)((i * 2654435761u) % 13000));   /* 16 B .. ~200 KiB */
        if (i % 19 == 7) n += 5;                                       /* an odd length */
        s -= n + 64;                                                   /* sources backwards */
        if (i % 23 == 11) s -= 4;                                      /* an unaligned source */
        s_off.push_back(s);
        d_off.push_back(d);
        len.push_back(n);
        d = (d + n + gap + 15) & ~(int64_t)15;
    }
    CHECK(s > 0 && d < slab);
    CHECK_OK(rad_memset_async(dev, 0xA7, slab, st.s));
    for (int i = 0; i < nseg; ++i) segs.push_back(RadCopySeg{src + s_off[i], dev + d_off[i], len[i]});
    segs.push_back(RadCopySeg{src, dev, 0});                           /* nothing to copy */
    CHECK_OK(rad_memcpy_list_async(segs.data(), (int)segs.size(), 0, st.s));
    CHECK_OK(rad_memcpy_async(back, dev, slab, st.s));
    CHECK_OK(rad_stream_sync(st.s));

    int bad = 0, smashed = 0;
    for (int i = 0; i < nseg; ++i) {
        if (std::memcmp(back + d_off[i], src + s_off[i], (size_t)len[i]) != 0) ++bad;
        const int64_t end = i + 1 < nseg ? d_off[i + 1] : d;
        for (int64_t j = d_off[i] + len[i]; j < end; ++j)
            if (back[j] != 0xA7) { ++smashed; break; }
    }
    CHECK_EQ(bad, 0);
    CHECK_EQ(smashed, 0);
}

/* The DMA queue's ring wraps. Thousands of small-copy lists write several rings' worth of packets,
 * so lists straddle the wrap and wait behind a full ring; every copy must still land in place.
 * Every other list yields, so the gate's checks wrap too. */
TEST(memcpy_list_async_survives_its_ring_wrapping) {
    const int lists = 1500, per = 64;
    const int64_t each = 256, total = (int64_t)lists * per * each;
    Stream st;
    DevBuf<uint8_t> src(total, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dev(total, RAD_MEM_DEVICE);
    DevBuf<uint8_t> back(total, RAD_MEM_HOST_PINNED);
    CHECK(src && dev && back);
    if (!src || !dev || !back) return;
    fill(src, total, 0x3A11u);
    CHECK_OK(rad_memset_async(dev, 0, total, st.s));
    std::vector<RadCopySeg> segs((size_t)per);
    for (int k = 0; k < lists; ++k) {
        for (int i = 0; i < per; ++i) {
            const int64_t at = ((int64_t)k * per + i) * each;
            segs[(size_t)i] = RadCopySeg{src + (total - each - at), dev + at, each};   /* mirrored */
        }
        CHECK_OK(rad_memcpy_list_async(segs.data(), per, k & 1 ? RAD_COPY_YIELD : 0, st.s));
    }
    CHECK_OK(rad_memcpy_async(back, dev, total, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    int64_t bad = 0;
    for (int64_t at = 0; at < total; at += each)
        bad += std::memcmp(back + at, src + (total - each - at), (size_t)each) != 0;
    CHECK_EQ(bad, (int64_t)0);
}

/* List copies are coherent with the L2 both ways. A buffer small enough to stay in L2 is read by a
 * kernel, overwritten by a list, and read again on the same stream: the second read must see the
 * list's bytes, not stale lines. Conversely, a list copying to the host must read bytes a kernel
 * just wrote, still dirty in L2. Twelve rounds with new bytes; the inbound list yields, which
 * splits its copy into pieces that must join exactly. */
TEST(memcpy_list_async_is_ordered_against_the_l2_both_ways) {
    const int64_t n = 4 << 20;
    Stream st;
    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> back(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> a(n, RAD_MEM_DEVICE);
    DevBuf<uint8_t> b(n, RAD_MEM_DEVICE);
    CHECK(src && back && a && b);
    if (!src || !back || !a || !b) return;
    int stale = 0, lost = 0;
    for (int r = 0; r < 12; ++r) {
        fill(src, n, 0x1000u + (uint32_t)r);
        CHECK_OK(rad_memset_async(a, 0x40 + r, n, st.s));
        CHECK_OK(rad_memcpy_async(b, a, n, st.s));                  /* a's lines into the L2 */
        const RadCopySeg in{src, a, n};
        CHECK_OK(rad_memcpy_list_async(&in, 1, RAD_COPY_YIELD, st.s));   /* in pieces */
        CHECK_OK(rad_memcpy_async(b, a, n, st.s));                  /* must read the list's bytes */
        CHECK_OK(rad_memcpy_async(back, b, n, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        stale += std::memcmp(back, src, (size_t)n) != 0;

        CHECK_OK(rad_memset_async(b, 0x80 + r, n, st.s));          /* dirty in the L2 */
        const RadCopySeg out{b, back, n};
        CHECK_OK(rad_memcpy_list_async(&out, 1, 0, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        for (int64_t i = 0; i < n; i += 4093)
            if (back[i] != (uint8_t)(0x80 + r)) { ++lost; break; }
    }
    CHECK_EQ(stale, 0);
    CHECK_EQ(lost, 0);
}

/* A held link stops a yielding list until released. Stream `c` holds the link and waits on a long
 * chain of fills on `slow` before releasing, so a yielding list on `t` behind the hold finishes
 * only after the chain. Without the gate the 64 MiB list (a few ms) would finish well before the
 * fills (tens of ms). A backend without a DMA engine holds nothing and accepts a second hold. */
TEST(link_hold_stops_a_yielding_list_until_released) {
    const int64_t n = 64 << 20, big = 256 << 20;
    Stream c, t, slow;
    Event held, chain;
    CHECK_OK(rad_memcpy_list_async(nullptr, 0, 0, t.s));   /* the card's DMA queue, if it has one */
    CHECK_OK(rad_link_hold(c.s, 1));
    if (rad_link_hold(c.s, 1) == RAD_OK) return;   /* nothing to hold on this backend */
    (void)rad_dev_last_error();
    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(n, RAD_MEM_DEVICE);
    DevBuf<uint8_t> back(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> fat(big, RAD_MEM_DEVICE);
    CHECK(src && dst && back && fat);
    if (!src || !dst || !back || !fat) { (void)rad_link_hold(c.s, 0); return; }
    fill(src, n, 0x6A7Eu);
    for (int k = 0; k < 40; ++k) CHECK_OK(rad_memset_async(fat, k, big, slow.s));
    CHECK_OK(rad_event_record(chain.e, slow.s));
    CHECK_OK(rad_event_record(held.e, c.s));
    CHECK_OK(rad_event_wait(c.s, chain.e));
    CHECK_OK(rad_link_hold(c.s, 0));
    CHECK_EQ(rad_link_hold(c.s, 0), RAD_E_STATE);   /* a release must follow a hold */
    (void)rad_dev_last_error();

    CHECK_OK(rad_event_wait(t.s, held.e));
    const RadCopySeg seg{src, dst, n};
    CHECK_OK(rad_memcpy_list_async(&seg, 1, RAD_COPY_YIELD, t.s));
    CHECK_OK(rad_stream_sync(t.s));
    CHECK_EQ(rad_event_query(chain.e), 1);
    CHECK_OK(rad_memcpy_async(back, dst, n, t.s));
    CHECK_OK(rad_stream_sync(t.s));
    CHECK(std::memcmp(back, src, (size_t)n) == 0);
    CHECK_OK(rad_stream_sync(c.s));
    CHECK_OK(rad_stream_sync(slow.s));
}

/* A hold ended by the work it covered: a collective that knows when its peers' bytes have landed
 * decrements the gate word (rad_link_gate) itself, and the stream records mode 2, so no barrier
 * follows. The host plays the collective here: the word is odd while held and even once ended, a
 * yielding list behind it runs, and a second end is refused since nothing is held. */
TEST(link_gate_word_ends_a_hold_from_the_work_it_covers) {
    const int64_t n = 4 << 20;
    Stream c, t;
    CHECK_OK(rad_memcpy_list_async(nullptr, 0, 0, t.s));   /* the card's DMA queue, if it has one */
    volatile long long* g = (volatile long long*)rad_link_gate(c.s);
    if (!g) return;                                  /* nothing to hold on this backend */
    CHECK_OK(rad_link_hold(c.s, 1));
    CHECK_OK(rad_stream_sync(c.s));
    CHECK_EQ((int)(*g & 1), 1);
    *g = *g - 1;                                     /* what the launch does once its bytes land */
    CHECK_OK(rad_link_hold(c.s, 2));
    CHECK_EQ((int)(*g & 1), 0);
    CHECK_EQ(rad_link_hold(c.s, 2), RAD_E_STATE);
    (void)rad_dev_last_error();

    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(n, RAD_MEM_DEVICE);
    DevBuf<uint8_t> back(n, RAD_MEM_HOST_PINNED);
    CHECK(src && dst && back);
    if (!src || !dst || !back) return;
    fill(src, n, 0x9A7Eu);
    const RadCopySeg seg{src, dst, n};
    CHECK_OK(rad_memcpy_list_async(&seg, 1, RAD_COPY_YIELD, t.s));
    CHECK_OK(rad_memcpy_async(back, dst, n, t.s));
    CHECK_OK(rad_stream_sync(t.s));
    CHECK(std::memcmp(back, src, (size_t)n) == 0);
}

TEST(memset_async) {
    const int64_t n = 1 << 20;
    Stream st;
    /* Pinned, not RAD_MEM_HOST: rad_memset_async needs a device-accessible destination, and
     * hipMemsetAsync refuses pageable memory. The host backend cannot reproduce that refusal, so a
     * pageable target here would pass code that fails on a card. See core/device/device.h. */
    DevBuf<uint8_t> p(n, RAD_MEM_HOST_PINNED);
    CHECK(p != nullptr);
    if (!p) return;

    std::memset(p, 0, (size_t)n);
    CHECK_OK(rad_memset_async(p, 0x5A, n, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    bool all = true;
    for (int64_t i = 0; i < n; ++i) if (p[i] != 0x5A) { all = false; break; }
    CHECK(all);

    /* Only the low byte of `value` is written, matching hipMemsetAsync and memset. */
    CHECK_OK(rad_memset_async(p, 0x1FF, n, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ((int)p[0], 0xFF);
    CHECK_EQ((int)p[n - 1], 0xFF);
}

TEST(memset_of_pageable_host_memory_is_refused_on_a_card) {
    /* The one documented asymmetry between backends. On a card the destination must be
     * device-accessible and RAD_MEM_HOST is not; on the host backend every kind is the same
     * memory, so nothing is refused. */
    Stream st;
    DevBuf<uint8_t> p(4096, RAD_MEM_HOST);
    CHECK(p != nullptr);
    if (!p) return;
    int s = rad_memset_async(p, 0, 4096, st.s);
    if (rad::device_is_host()) {
        CHECK_OK(s);
        CHECK_OK(rad_stream_sync(st.s));
    } else {
        CHECK_EQ(s, RAD_E_UNSUPPORTED);
        CHECK(std::strstr(rad_dev_last_error(), "device-accessible") != nullptr);
    }
}

TEST(memcpy_2d_respects_the_pitch) {
    /* A KV block's rows are strided by the pool's pitch, so the padding between rows belongs to
     * someone else and must survive the copy. */
    const int64_t W = 48, H = 7, DP = 64, SP = 55;
    Stream st;
    DevBuf<uint8_t> s(SP * H, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> d(DP * H, RAD_MEM_HOST_PINNED);
    CHECK(s && d);
    if (!s || !d) return;

    fill(s, SP * H, 0xBEEF);
    CHECK_OK(rad_memset_async(d, 0xCC, DP * H, st.s));
    CHECK_OK(rad_memcpy_2d_async(d, DP, s, SP, W, H, st.s));
    CHECK_OK(rad_stream_sync(st.s));

    bool rows_ok = true, pad_ok = true;
    for (int64_t r = 0; r < H; ++r) {
        if (std::memcmp(d + r * DP, s + r * SP, (size_t)W) != 0) rows_ok = false;
        for (int64_t c = W; c < DP; ++c) if (d[r * DP + c] != 0xCC) pad_ok = false;
    }
    CHECK(rows_ok);
    CHECK(pad_ok);

    /* A pitch shorter than the row is a caller bug and is refused, not clamped. */
    CHECK(rad_memcpy_2d_async(d, W - 1, s, SP, W, H, st.s) < 0);
}

/* Three laps of the kernel argument ring with no host wait. A backend that keeps kernel arguments
 * in host-rewritten memory must make each slot's new contents visible to its kernel; a stale slot
 * silently reruns the previous lap's arguments. Each copy moves a distinct 64-byte piece, so a
 * stale argument misplaces a piece and the comparison finds it. */
TEST(twelve_thousand_copies_each_land_where_their_own_arguments_say) {
    const int64_t piece = 64, n = 12000, bytes = piece * n;
    Stream st;
    DevBuf<uint8_t> host(bytes, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> back(bytes, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> src(bytes, RAD_MEM_DEVICE);
    DevBuf<uint8_t> dst(bytes, RAD_MEM_DEVICE);
    CHECK(host && back && src && dst);
    if (!host || !back || !src || !dst) return;

    fill(host, bytes, 0xA11CE);
    CHECK_OK(rad_memcpy_async(src, host, bytes, st.s));
    /* Piece i of dst comes from piece (i * 7919) mod n of src, a permutation since 7919 is prime
     * and does not divide n, so no two copies share arguments. */
    for (int64_t i = 0; i < n; ++i)
        CHECK_OK(rad_memcpy_async(dst + i * piece, src + ((i * 7919) % n) * piece, piece, st.s));
    CHECK_OK(rad_memcpy_async(back, dst, bytes, st.s));
    CHECK_OK(rad_stream_sync(st.s));

    int64_t wrong = 0, first = -1;
    for (int64_t i = 0; i < n; ++i)
        if (std::memcmp(back + i * piece, host + ((i * 7919) % n) * piece, (size_t)piece) != 0) {
            if (first < 0) first = i;
            ++wrong;
        }
    CHECK_EQ(wrong, (int64_t)0);
    if (wrong) std::fprintf(stderr, "    first misplaced piece: %lld\n", (long long)first);
}

/* ------------------------------------------------------------------ lever PWD's premise (PREFILL TEAM 1126 build round 2)
 *
 * perf_pwd_*: lever PRB's first chunk on one card. A transfer stream copies L "layers" of host-pinned bytes (one copy list a layer,
 * RAD_COPY_YIELD, one event a layer, as Mover::prompt_swap does); the compute stream puts K waits on each layer's event (K = 1: lever
 * PWD; K = 1,536: today, 4 weights x 384 units a layer a rank) and then a layer's "compute" (a device-to-device copy of C MB on the
 * compute stream). The whole is timed from an event on the compute stream before the first wait to one after the last compute, and
 * also with every copy landed first (the waits' own cost on a satisfied event). Card-only, the numbers go to stderr:
 * RADIANCE_PWD_BENCH="L K1,K2,... MB_COPY MB_COMPUTE REPS" (default "12 1,64,384,1536 128 512 3"). */
static void pwd_bench_one(int L, int K, int64_t copy_b, int64_t comp_b, bool landed, RadStream cs, RadStream ms,
                          const std::vector<uint8_t*>& hsrc, const std::vector<uint8_t*>& ddst, uint8_t* da, uint8_t* db,
                          std::vector<RadEvent>& lev, double* ms_out, double* host_ms = nullptr) {
    RadEvent t0 = nullptr, t1 = nullptr;
    rad_event_create(&t0);
    rad_event_create(&t1);
    CHECK_OK(rad_stream_sync(cs));
    CHECK_OK(rad_stream_sync(ms));
    /* the copies, one list and one event a layer */
    for (int l = 0; l < L; ++l) {
        std::vector<RadCopySeg> segs;
        const int64_t piece = 4 << 20;   /* ~4.6 MB units in the engine; 4 MiB pieces here */
        for (int64_t o = 0; o < copy_b; o += piece)
            segs.push_back(RadCopySeg{ hsrc[(size_t)l] + o, ddst[(size_t)l] + o, std::min(piece, copy_b - o) });
        CHECK_OK(rad_memcpy_list_async(segs.data(), (int)segs.size(), RAD_COPY_YIELD, ms));
        CHECK_OK(rad_event_record(lev[(size_t)l], ms));
    }
    if (landed) CHECK_OK(rad_stream_sync(ms));
    CHECK_OK(rad_event_record(t0, cs));
    const auto h0 = std::chrono::steady_clock::now();
    for (int l = 0; l < L; ++l) {
        for (int k = 0; k < K; ++k) CHECK_OK(rad_event_wait(cs, lev[(size_t)l]));
        CHECK_OK(rad_memcpy_async(db, da, comp_b, cs));
    }
    CHECK_OK(rad_event_record(t1, cs));
    if (host_ms) *host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - h0).count();
    CHECK_OK(rad_stream_sync(cs));
    CHECK_OK(rad_stream_sync(ms));
    float t = -1.0f;
    CHECK_OK(rad_event_elapsed_ms(t0, t1, &t));
    *ms_out = t;
    rad_event_destroy(t0);
    rad_event_destroy(t1);
}

TEST(perf_pwd_one_wait_a_layer_event_vs_one_a_weight) {
    if (rad::device_is_host()) { radtest::skip("card only"); return; }
    int L = 12, reps = 3;
    long mbc = 128, mbk = 512;
    std::vector<int> ks = { 1, 64, 384, 1536 };
    if (const char* e0 = std::getenv("RADIANCE_PWD_BENCH")) {
        std::string es(e0);
        for (char& c : es) if (c == '_') c = ' ';   /* '_' separates too, for a command line without quotes */
        const char* e = es.c_str();
        char kbuf[256] = {};
        if (std::sscanf(e, "%d %255s %ld %ld %d", &L, kbuf, &mbc, &mbk, &reps) >= 2) {
            ks.clear();
            for (char* t = std::strtok(kbuf, ","); t; t = std::strtok(nullptr, ",")) ks.push_back(std::atoi(t));
        }
    }
    const int64_t cb = (int64_t)mbc << 20, kb = (int64_t)mbk << 20;
    Stream cs, ms;
    std::vector<uint8_t*> hsrc, ddst;
    std::vector<RadEvent> lev((size_t)L, nullptr);
    for (int l = 0; l < L; ++l) {
        hsrc.push_back((uint8_t*)rad_dev_alloc(cb, RAD_MEM_HOST_PINNED));
        ddst.push_back((uint8_t*)rad_dev_alloc(cb, RAD_MEM_DEVICE));
        CHECK(hsrc.back() && ddst.back());
        if (!hsrc.back() || !ddst.back()) return;
        std::memset(hsrc.back(), 0x5A + l, (size_t)cb);
        rad_event_create(&lev[(size_t)l]);
    }
    DevBuf<uint8_t> da(kb, RAD_MEM_DEVICE), db(kb, RAD_MEM_DEVICE);
    CHECK(da && db);
    if (!da || !db) return;
    CHECK_OK(rad_memset_async(da, 0x11, kb, cs.s));
    CHECK_OK(rad_stream_sync(cs.s));
    double warm = 0;
    pwd_bench_one(L, 1, cb, kb, false, cs.s, ms.s, hsrc, ddst, da, db, lev, &warm);   /* warm-up */
    std::fprintf(stderr, "PWDBENCH layers %d copy %ld MB a layer compute %ld MB d2d a layer reps %d (ms, card events)\n", L, mbc, mbk,
                 reps);
    for (int landed = 0; landed < 2; ++landed)
        for (int K : ks) {
            std::string v, hv;
            double best = 1e30, sum = 0;
            for (int r = 0; r < reps; ++r) {
                double t = 0, h = 0;
                pwd_bench_one(L, K, cb, kb, landed != 0, cs.s, ms.s, hsrc, ddst, da, db, lev, &t, &h);
                v += rad::fmt(" %.2f", t);
                hv += rad::fmt(" %.2f", h);
                best = std::min(best, t);
                sum += t;
            }
            std::fprintf(stderr, "PWDBENCH %s K %d waits a layer (%d a pass): card ms%s  min %.2f mean %.2f; host enqueue ms%s\n",
                         landed ? "landed" : "inflight", K, K * L, v.c_str(), best, sum / reps, hv.c_str());
        }
    /* the bytes arrived */
    const int64_t nb = std::min<int64_t>(cb, 1 << 20);
    DevBuf<uint8_t> back(nb, RAD_MEM_HOST_PINNED);
    CHECK(back);
    if (back) {
        CHECK_OK(rad_memcpy_async(back, ddst[0], nb, cs.s));
        CHECK_OK(rad_stream_sync(cs.s));
        CHECK_EQ((int)back[nb - 1], 0x5A);
    }
    for (int l = 0; l < L; ++l) {
        rad_dev_free(hsrc[(size_t)l], RAD_MEM_HOST_PINNED);
        rad_dev_free(ddst[(size_t)l], RAD_MEM_DEVICE);
        rad_event_destroy(lev[(size_t)l]);
    }
}

/* ------------------------------------------------------------------ ordering */

TEST(event_on_one_stream_orders_work_on_another) {
    const int64_t n = 4 << 20;
    const int     chain = 8;    /* copies stream A does before it records */
    const int     rounds = 3;   /* the race, run more than once */

    Stream a, b;
    CHECK(a.s && b.s);

    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> mid(n, RAD_MEM_DEVICE);
    DevBuf<uint8_t> dst(n, RAD_MEM_HOST);
    CHECK(src && mid && dst);
    if (!src || !mid || !dst) return;

    for (int round = 0; round < rounds; ++round) {
        Event e_a, e_b;
        CHECK(e_a.e && e_b.e);

        fill(src, n, 0x51ED0000u + (uint32_t)round);

        /* Poison the intermediate from a synchronised point, so a read that jumps the queue sees
         * 0xEE rather than a stale copy of the right answer. */
        CHECK_OK(rad_memset_async(mid, 0xEE, n, b.s));
        CHECK_OK(rad_stream_sync(b.s));

        /* Enough work on A that an unordered reader on B lands in the middle of it. */
        CHECK_OK(rad_memset_async(mid, 0x00, n, a.s));
        for (int i = 0; i < chain; ++i) CHECK_OK(rad_memcpy_async(mid, src, n, a.s));
        CHECK_OK(rad_event_record(e_a.e, a.s));

        /* B waits on the event, not the host (no rad_stream_sync(a)): spec §5.4 requires
         * transfers without host synchronisation. */
        CHECK_OK(rad_event_wait(b.s, e_a.e));
        CHECK_OK(rad_memcpy_async(dst, mid, n, b.s));
        CHECK_OK(rad_event_record(e_b.e, b.s));

        CHECK_OK(rad_stream_sync(b.s));
        CHECK_EQ(std::memcmp(dst, src, (size_t)n), 0);

        /* Each timestamp is taken when its stream reaches the record, so B's precedes A's only if
         * the wait did nothing. */
        float ms = -1.0f;
        CHECK_OK(rad_event_elapsed_ms(e_a.e, e_b.e, &ms));
        CHECK(ms >= 0.0f);

        CHECK_OK(rad_stream_sync(a.s));
        CHECK_EQ(rad_event_query(e_a.e), 1);
        CHECK_EQ(rad_event_query(e_b.e), 1);
    }
}

/* Two streams joining each other hundreds of times, the host far ahead and one stream lagging, as
 * a model's two compute lanes meet every layer. A backend that reuses an event's completion object
 * before a wait on its previous record is reached turns that wait into one on a later record,
 * behind a join the lagging stream has not reached: a deadlock (this test would hang). The bytes
 * are checked too, since the joins also order the copies. */
TEST(two_streams_joining_each_other_hundreds_of_times_neither_deadlock_nor_reorder) {
    const int64_t big = 1 << 20, small = 4096;
    const int     joins = 400;
    Stream a, b;
    Event ea, eb;
    DevBuf<uint8_t> d0(big, RAD_MEM_DEVICE);
    DevBuf<uint8_t> d1(big, RAD_MEM_DEVICE);
    DevBuf<uint8_t> h(big, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> r(small, RAD_MEM_HOST_PINNED);
    CHECK(d0 && d1 && h && r);
    if (!d0 || !d1 || !h || !r) return;
    fill(h, big, 0x5EED);
    CHECK_OK(rad_memcpy_async(d0, h, big, a.s));
    for (int i = 0; i < joins; ++i) {
        /* b lags: 1 MiB per round against a's 4 KiB. */
        CHECK_OK(rad_event_record(ea.e, a.s));
        CHECK_OK(rad_event_wait(b.s, ea.e));
        CHECK_OK(rad_memcpy_async(d1, d0, big, b.s));
        CHECK_OK(rad_event_record(eb.e, b.s));
        CHECK_OK(rad_event_wait(a.s, eb.e));
        CHECK_OK(rad_memcpy_async(d0, d1, small, a.s));
    }
    CHECK_OK(rad_memcpy_async(r, d0, small, a.s));
    CHECK_OK(rad_stream_sync(a.s));
    CHECK_OK(rad_stream_sync(b.s));
    CHECK_EQ(std::memcmp(r, h, (size_t)small), 0);
}

TEST(an_event_destroyed_while_queued_work_names_it_still_orders_that_work) {
    /* Teardown (the mover's included) may destroy events whose record or wait has not run yet,
     * as HIP allows. Queued work must behave as if the handle were alive: the wait waits, the copy
     * behind it sees the bytes, and neither stream wedges. Events are churned between rounds so
     * memory freed too early is reused and overwritten. */
    const int64_t n = 4 << 20;
    Stream a, b;
    CHECK(a.s && b.s);
    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> mid(n, RAD_MEM_DEVICE);
    DevBuf<uint8_t> dst(n, RAD_MEM_HOST);
    CHECK(src && mid && dst);
    if (!src || !mid || !dst) return;

    for (int round = 0; round < 4; ++round) {
        fill(src, n, 0xDE570000u + (uint32_t)round);
        CHECK_OK(rad_memset_async(mid, 0xEE, n, b.s));
        CHECK_OK(rad_stream_sync(b.s));

        RadEvent ga = nullptr, eb = nullptr;
        CHECK_OK(rad_event_create(&ga));
        CHECK_OK(rad_event_create(&eb));
        for (int i = 0; i < 8; ++i) CHECK_OK(rad_memcpy_async(mid, src, n, a.s));
        CHECK_OK(rad_event_record(ga, a.s));
        CHECK_OK(rad_event_wait(b.s, ga));
        CHECK_OK(rad_memcpy_async(dst, mid, n, b.s));
        CHECK_OK(rad_event_record(eb, b.s));
        rad_event_destroy(eb);
        rad_event_destroy(ga);
        for (int k = 0; k < 4; ++k) {
            Event churn;
            CHECK_OK(rad_event_record(churn.e, b.s));
        }

        CHECK_OK(rad_stream_sync(b.s));
        CHECK_OK(rad_stream_sync(a.s));
        CHECK_EQ(std::memcmp(dst, src, (size_t)n), 0);
    }
}

TEST(waiting_on_an_unrecorded_event_is_a_no_op) {
    /* The mover relies on this: a weight with no transfer in flight has an unrecorded event, and
     * an error here would force a branch on the issue path. */
    Stream st;
    Event e;
    CHECK_EQ(rad_event_query(e.e), 1);
    CHECK_OK(rad_event_wait(st.s, e.e));
    CHECK_OK(rad_stream_sync(st.s));
}

/* ------------------------------------------------------------------ lever WAITK (tp8 loop W1)
 *
 * RADIANCE_AQL_WAITK puts a one-wave wait kernel ahead of a pending wait's unchanged barrier-AND (core/device/aql.h).
 * The start value and the per-wait choice are pure and run on any backend; the card cases switch the lever on for
 * this process (rad::aql::waitk_set_for_test) and check that the waiting stream is still held behind the producer,
 * that the kernel goes out only for a wait pending at enqueue, and that it never takes a ride pending on the waiting
 * stream (a ride is completed by the next REAL dispatch). On a card: RAD_TEST_FILTER=waitk tests/device_test. */
struct WaitkScope {
    explicit WaitkScope(int mode) { rad::aql::waitk_set_for_test(mode); }
    ~WaitkScope() { rad::aql::waitk_set_for_test(-1); }
};

TEST(waitk_reads_its_start_value_and_plans_a_kernel_only_for_a_pending_wait) {
    using namespace rad::aql;
    CHECK_EQ(waitk_mode_of(nullptr), 0);
    CHECK_EQ(waitk_mode_of(""), 0);
    CHECK_EQ(waitk_mode_of("0"), 0);
    CHECK_EQ(waitk_mode_of("-1"), 0);
    CHECK_EQ(waitk_mode_of("on"), 0);
    CHECK_EQ(waitk_mode_of("1"), 1);
    CHECK_EQ(waitk_mode_of("2"), 2);
    CHECK_EQ(waitk_mode_of("7"), 2);
    /* need 1 = an event wait, 2 = a ride wait; value = the awaited signal's value at enqueue */
    for (int mode = 0; mode <= 2; ++mode)
        for (int need = 1; need <= 2; ++need)
            for (int cap = 0; cap <= 1; ++cap)
                for (int64_t value : {int64_t(0), int64_t(1)}) {
                    const int p = waitk_plan(mode, need, cap != 0, value);
                    const int want = (mode < need || cap) ? kWaitkOff : value == 0 ? kWaitkMet : kWaitkKernel;
                    CHECK_EQ(p, want);
                }
    /* the off state is every start without the env: no wait kernel for any wait */
    CHECK_EQ(waitk_plan(0, 1, false, 1), kWaitkOff);
    CHECK_EQ(waitk_plan(1, 2, false, 1), kWaitkOff);
    CHECK_EQ(waitk_plan(2, 2, false, 1), kWaitkKernel);
    /* lever ASK (tp8 loop P155, fn4 aql_waitk 3): the effective mode -- modes 0 .. 2 as before on any stream; 3 = mode 1 for an EVENT
     * wait on a late stream (made after serve sealed the engine's streams: libr4d's side streams), 0 for every other wait */
    for (int mode = 0; mode <= 2; ++mode)
        for (int need = 1; need <= 2; ++need)
            for (int late = 0; late <= 1; ++late) CHECK_EQ(waitk_eff(mode, need, late != 0), mode);
    CHECK_EQ(waitk_eff(3, 1, true), 1);
    CHECK_EQ(waitk_eff(3, 1, false), 0);    /* the engine's own streams: plain barriers */
    CHECK_EQ(waitk_eff(3, 2, true), 0);     /* ride waits never (waitk 2's last-tail cost) */
    CHECK_EQ(waitk_eff(3, 2, false), 0);
    CHECK_EQ(waitk_plan(waitk_eff(3, 1, true), 1, false, 1), kWaitkKernel);   /* ASH's pending `packed` wait on its side stream */
    CHECK_EQ(waitk_plan(waitk_eff(3, 1, true), 1, false, 0), kWaitkMet);
    CHECK_EQ(waitk_plan(waitk_eff(3, 1, true), 1, true, 1), kWaitkOff);       /* a tape capture keeps it plain */
    CHECK_EQ(waitk_plan(waitk_eff(3, 1, false), 1, false, 1), kWaitkOff);
    CHECK_EQ(waitk_plan(waitk_eff(3, 2, true), 2, false, 1), kWaitkOff);
    CHECK(!waitk_stream_late(nullptr));
    waitk_set_for_test(3);
    CHECK_EQ(waitk_mode_now(), 3);
    waitk_set_for_test(7);
    CHECK_EQ(waitk_mode_now(), 3);
    waitk_set_for_test(-1);
}

TEST(a_waitk_wait_on_a_pending_event_or_ride_holds_the_waiting_stream_behind_the_producer) {
    if (rad::device_is_host()) SKIP("a card only");
    const int64_t n = 1 << 20;
    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> mid(n, RAD_MEM_DEVICE);
    DevBuf<uint8_t> dst(n, RAD_MEM_HOST_PINNED);
    REQUIRE(src && mid && dst);
    for (int mode = 0; mode <= 2; ++mode) {
        WaitkScope on(mode);
        for (int ride = 0; ride <= 1; ++ride) {
            Stream a, b;
            Event ea;
            REQUIRE(a.s && b.s && ea.e);
            fill(src, n, 0x3A170000u + (uint32_t)(mode * 2 + ride));
            CHECK_OK(rad_memset_async(dst, 0xEE, n, b.s));
            CHECK_OK(rad_stream_sync(b.s));
            /* the producer is held behind a closed gate, so the wait is pending when it is enqueued */
            void* gate = nullptr;
            REQUIRE_EQ(rad_stream_gate(a.s, &gate), RAD_OK);
            const rad::aql::WaitkCounts c0 = rad::aql::waitk_counts();
            if (ride) {
                void* mark = nullptr;
                REQUIRE_EQ(rad_ride(a.s, &mark), RAD_OK);
                CHECK_OK(rad_memcpy_async(mid, src, n, a.s));     /* completes the ride */
                CHECK_OK(rad_ride_wait(b.s, mark));
            } else {
                CHECK_OK(rad_memcpy_async(mid, src, n, a.s));
                CHECK_OK(rad_event_record(ea.e, a.s));
                CHECK_OK(rad_event_wait(b.s, ea.e));
            }
            CHECK_OK(rad_memcpy_async(dst, mid, n, b.s));
            const rad::aql::WaitkCounts c1 = rad::aql::waitk_counts();
            const bool covered = mode >= (ride ? 2 : 1);
            CHECK_EQ(c1.kernels - c0.kernels, covered ? 1 : 0);
            CHECK_EQ(c1.met - c0.met, 0);
            /* b runs nothing of the copy before the gate opens */
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            CHECK_EQ(dst.p[0], 0xEE);
            CHECK_EQ(dst.p[n - 1], 0xEE);
            CHECK_OK(rad_gate_open(gate));
            CHECK_OK(rad_stream_sync(b.s));
            CHECK_OK(rad_stream_sync(a.s));
            CHECK_EQ(std::memcmp(dst, src, (size_t)n), 0);
        }
        /* a wait met at enqueue is only the barrier */
        Stream a, b;
        Event ea;
        CHECK_OK(rad_event_record(ea.e, a.s));
        CHECK_OK(rad_stream_sync(a.s));
        const rad::aql::WaitkCounts c0 = rad::aql::waitk_counts();
        CHECK_OK(rad_event_wait(b.s, ea.e));
        CHECK_OK(rad_stream_sync(b.s));
        const rad::aql::WaitkCounts c1 = rad::aql::waitk_counts();
        CHECK_EQ(c1.kernels - c0.kernels, 0);
        CHECK_EQ(c1.met - c0.met, mode >= 1 ? 1 : 0);
    }
}

TEST(a_waitk_wait_kernel_leaves_a_ride_pending_on_the_waiting_stream_to_its_next_dispatch) {
    if (rad::device_is_host()) SKIP("a card only");
    WaitkScope on(1);
    Stream a, b, c;
    Event ea;
    DevBuf<uint8_t> x(4096, RAD_MEM_DEVICE);
    DevBuf<uint8_t> flag(64, RAD_MEM_HOST_PINNED);
    REQUIRE(a.s && b.s && c.s && ea.e && x && flag);
    std::memset(flag.p, 0, 64);
    void* g1 = nullptr;
    REQUIRE_EQ(rad_stream_gate(a.s, &g1), RAD_OK);
    CHECK_OK(rad_event_record(ea.e, a.s));                       /* pending behind g1 */
    void* mark = nullptr;
    REQUIRE_EQ(rad_ride(b.s, &mark), RAD_OK);                   /* b's next real dispatch completes it */
    const int64_t k0 = rad::aql::waitk_counts().kernels;
    CHECK_OK(rad_event_wait(b.s, ea.e));                         /* pending: a wait kernel, which must not take the ride */
    CHECK_EQ(rad::aql::waitk_counts().kernels - k0, 1);
    void* g2 = nullptr;
    REQUIRE_EQ(rad_stream_gate(b.s, &g2), RAD_OK);              /* holds b's next real dispatch */
    CHECK_OK(rad_memset_async(x, 3, 4096, b.s));                /* takes the ride */
    CHECK_OK(rad_ride_wait(c.s, mark));
    CHECK_OK(rad_memset_async(flag, 1, 64, c.s));
    CHECK_OK(rad_gate_open(g1));
    CHECK_OK(rad_stream_sync(a.s));
    /* the event is met and b's wait kernel is done; the ride must still wait for the memset behind g2 */
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK_EQ(((volatile uint8_t*)flag.p)[0], 0);
    CHECK_OK(rad_gate_open(g2));
    CHECK_OK(rad_stream_sync(b.s));
    CHECK_OK(rad_stream_sync(c.s));
    CHECK_EQ(((volatile uint8_t*)flag.p)[0], 1);
}

TEST(two_streams_joining_hundreds_of_times_under_waitk_neither_deadlock_nor_reorder) {
    if (rad::device_is_host()) SKIP("a card only");
    const int64_t big = 1 << 20, small = 4096;
    const int     joins = 400;
    WaitkScope on(2);
    Stream a, b;
    Event ea, eb;
    DevBuf<uint8_t> d0(big, RAD_MEM_DEVICE);
    DevBuf<uint8_t> d1(big, RAD_MEM_DEVICE);
    DevBuf<uint8_t> h(big, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> r(small, RAD_MEM_HOST_PINNED);
    REQUIRE(d0 && d1 && h && r);
    fill(h, big, 0x5EEE);
    const int64_t k0 = rad::aql::waitk_counts().kernels;
    CHECK_OK(rad_memcpy_async(d0, h, big, a.s));
    for (int i = 0; i < joins; ++i) {
        CHECK_OK(rad_event_record(ea.e, a.s));
        CHECK_OK(rad_event_wait(b.s, ea.e));
        CHECK_OK(rad_memcpy_async(d1, d0, big, b.s));
        CHECK_OK(rad_event_record(eb.e, b.s));
        CHECK_OK(rad_event_wait(a.s, eb.e));
        CHECK_OK(rad_memcpy_async(d0, d1, small, a.s));
    }
    CHECK_OK(rad_memcpy_async(r, d0, small, a.s));
    CHECK_OK(rad_stream_sync(a.s));
    CHECK_OK(rad_stream_sync(b.s));
    CHECK_EQ(std::memcmp(r, h, (size_t)small), 0);
    /* the host runs far ahead, so most of the 800 waits are pending at enqueue */
    CHECK(rad::aql::waitk_counts().kernels - k0 > 0);
}

/* An advance runs at its place in stream order. The sampled token it accepts is the last thing a
 * step copies into place, and the advance is issued behind that copy without a host wait. On the
 * host backend each stream is a queue with a worker thread, so an advance run on the issuing
 * thread would read the previous token. A long chain of copies precedes the token's, so an advance
 * that jumps the queue reads the poison. */
TEST(an_advance_reads_the_token_a_copy_issued_before_it_delivers) {
    const int64_t big = 4 << 20;
    const int     chain = 16;
    Stream q;
    const RadStream s = q.s;
    REQUIRE(s != nullptr);
    DevBuf<uint8_t> blob_src(big, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> blob_dst(big, RAD_MEM_DEVICE);
    DevBuf<char> slab(4096, RAD_MEM_DEVICE);
    DevBuf<int32_t> src(64, RAD_MEM_DEVICE);
    DevBuf<rad::StepSlot> st((int64_t)sizeof(rad::StepSlot), RAD_MEM_DEVICE);
    DevBuf<int32_t> stage(4096, RAD_MEM_HOST_PINNED);
    REQUIRE(blob_src && blob_dst && slab && src && st && stage);
    std::memset(blob_src, 0x5A, (size_t)big);

    /* One device row that sampled row 0 with no drafts, at context 10, slot 0. */
    rad::AdvanceArgs a;
    a.mode = rad::ADV_ACCEPT;
    a.n_seq = 1;
    a.slab = slab;
    a.row_off = 0;   a.row_pitch = 1;
    a.tok_off = 16;  a.pos_off = 24; a.ctx_off = 32; a.acc_off = 40; a.out_off = 48;
    a.sid_off = 56;  a.cu_off = 64;  a.q_off = 72;   a.grp_off = 80;
    a.st = st;
    a.src = src;
    const int32_t layout[20] = { 1, 0, 0, 0,  0, 0,  0, 0,  10, 0,  0, 0,  0, 0,  0, 0,  0, 0,  1, 0 };
    std::memcpy(stage, layout, sizeof(layout));
    for (int round = 0; round < 3; ++round) {
        stage[64] = 7;                       /* the poison: what src holds before the copy */
        stage[65] = 4242 + round;            /* the token the copy delivers */
        REQUIRE(rad_memcpy_async(slab, stage, sizeof(layout), s) >= 0);
        REQUIRE(rad_memcpy_async(src, stage + 64, 4, s) >= 0);
        REQUIRE(rad_memset_async(st, 0, (int64_t)sizeof(rad::StepSlot), s) >= 0);
        REQUIRE(rad_stream_sync(s) >= 0);

        for (int i = 0; i < chain; ++i) REQUIRE(rad_memcpy_async(blob_dst, blob_src, big, s) >= 0);
        REQUIRE(rad_memcpy_async(src, stage + 65, 4, s) >= 0);
        CHECK_OK(rad::step_advance(a, s));
        rad::StepSlot got{};
        REQUIRE(rad_memcpy_async(stage + 128, st, (int64_t)sizeof(rad::StepSlot), s) >= 0);
        REQUIRE(rad_stream_sync(s) >= 0);
        std::memcpy(&got, stage + 128, sizeof(rad::StepSlot));
        CHECK_EQ(got.tok[0], 4242 + round);
        CHECK_EQ(got.ctx, 11);
        CHECK_EQ(got.n_acc, 1);
    }
}

TEST(the_null_stream_is_refused) {
    /* HIP's stream 0 serialises against every other blocking stream in the process, defeating
     * async transfers. Both backends refuse it, so the host backend cannot hide its use. */
    uint8_t a[16] = {}, b[16] = {};
    CHECK(rad_memcpy_async(a, b, sizeof a, nullptr) < 0);
    CHECK(std::strlen(rad_dev_last_error()) > 0);
    /* Drained by reading, per the header. */
    CHECK_EQ(std::strlen(rad_dev_last_error()), 0u);

    CHECK(rad_memset_async(a, 0, sizeof a, nullptr) < 0);
    CHECK(rad_stream_sync(nullptr) < 0);
}

/* ------------------------------------------------------------------ the file tier */

TEST(directfile_write_then_read_roundtrip) {
    const std::string path = temp_path("dio");
    const int64_t A = DirectFile::alignment();
    const int64_t body = 3 * A, tail = 123;

    DirectFile f;
    CHECK_OK(f.open(path.c_str(), RAD_DIO_READ | RAD_DIO_WRITE | RAD_DIO_CREATE | RAD_DIO_TRUNC |
                                  RAD_DIO_ALLOW_BUFFERED));
    if (!f.is_open()) return;
    if (!f.direct())
        fprintf(stderr, "       (note: %s has no O_DIRECT; the buffered fallback is under test)\n",
                path.c_str());
    CHECK_EQ(f.size(), (int64_t)0);

    /* The mover reads into pinned buffers, so the aligned path is tested with one: page-aligned
     * address, offset and length give one pread with no intermediate copy. */
    DevBuf<uint8_t> w(body, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> r(body, RAD_MEM_HOST_PINNED);
    CHECK(w && r);
    if (!w || !r) { f.close(); ::unlink(path.c_str()); return; }
    fill(w, body, 0xD1EC7);

    CHECK_OK(f.write_at(w, 0, body));
    CHECK_EQ(f.size(), body);

    /* The misaligned tail: an unaligned length from an unaligned stack buffer. This is the read
     * path's only bounce, needed because O_DIRECT returns EINVAL otherwise. */
    uint8_t t[tail];
    fill(t, tail, 0x7A11);
    CHECK_OK(f.write_at(t, body, tail));
    CHECK_EQ(f.size(), body + tail);

    std::memset(r, 0, (size_t)body);
    CHECK_OK(f.read_at(r, 0, body));
    CHECK_EQ(std::memcmp(r, w, (size_t)body), 0);

    uint8_t t2[tail];
    std::memset(t2, 0, sizeof t2);
    CHECK_OK(f.read_at(t2, body, tail));
    CHECK_EQ(std::memcmp(t2, t, sizeof t2), 0);

    /* A slice that is aligned at neither end and straddles two blocks. */
    uint8_t slice[2000];
    CHECK_OK(f.read_at(slice, 1000, sizeof slice));
    CHECK_EQ(std::memcmp(slice, w + 1000, sizeof slice), 0);

    /* One byte past the end is RAD_E_IO, not a short read: read_at fills exactly what was asked
     * or fails, so callers on the step path need not check a byte count. */
    CHECK(f.read_at(t2, body, tail + 1) < 0);
    CHECK(f.read_at(r, body + tail + A, A) < 0);

    /* An extent rounded out to the alignment past end of file (the container's last weight):
     * succeeds when what was needed arrived, fails when the needed bytes run past the end. */
    {
        DevBuf<uint8_t> big(body + A, RAD_MEM_HOST_PINNED);
        CHECK(big);
        if (big) {
            std::memset(big, 0, (size_t)(body + A));
            CHECK_OK(f.read_covering(big, 0, body + A, body + tail));
            CHECK_EQ(std::memcmp(big, w, (size_t)body), 0);
            CHECK_EQ(std::memcmp(big + body, t, (size_t)tail), 0);
            CHECK(f.read_covering(big, 0, body + A, body + tail + 1) < 0);
            CHECK(f.read_covering(big, A, body, body) < 0);          /* needed past the end */
            CHECK_OK(f.read_covering(big, A, body, body - A + tail));
            CHECK(f.read_covering(big, 0, A, A + 1) < 0);            /* need > bytes: refused */
        }
    }

    /* Reopen without O_TRUNC: the bytes are on disk, not in this handle. */
    f.close();
    CHECK_OK(f.open(path.c_str(), RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED));
    CHECK_EQ(f.size(), body + tail);
    std::memset(r, 0, (size_t)body);
    CHECK_OK(f.read_at(r, 0, body));
    CHECK_EQ(std::memcmp(r, w, (size_t)body), 0);
    f.close();

    CHECK(f.read_at(r, 0, A) < 0);          /* closed: RAD_E_STATE, not a crash */
    CHECK_EQ(f.size(), (int64_t)-1);
    ::unlink(path.c_str());
}

TEST(directfile_refuses_a_missing_file) {
    DirectFile f;
    CHECK(f.open("/nonexistent/rad/dio/path.bin", RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED) < 0);
    CHECK(!f.is_open());
    CHECK(f.open(nullptr, RAD_DIO_READ) < 0);
}

/* ------------------------------------------------------------------ elastic memory
 *
 * Elastic pools let two pools trade VRAM (the KV cache returns what no session holds and the
 * expert slab takes it). The trade is safe only if an address never moves, a granule still in use
 * is never unmapped, and a range reported as committed is actually backed. Each fails silently:
 * a kernel reads another group's blocks, or a fault hits a previously valid address, or the first
 * write past the old boundary faults under load.
 *
 * The risk is all interval arithmetic, so it is tested on the host backend, where a decommitted
 * page can also be shown gone by reading it back as zero.
 */

TEST(elastic_memory_takes_address_space_and_no_pages) {
    if (!need_vmem()) return;
    const int64_t g = rad::VMem::granularity();
    CHECK(g > 0);
    CHECK_EQ(g % 4096, 0);              /* a granule is whole pages */

    rad::VMem v;
    CHECK_OK(v.reserve(8 * g));
    CHECK(v.base() != nullptr);
    CHECK_EQ(v.size(), 8 * g);
    CHECK_EQ(v.committed(), 0);         /* reserved is not allocated */
    CHECK_EQ((int64_t)((uintptr_t)v.base() % (uintptr_t)g), 0);

    /* A size that is not a whole number of granules rounds up; otherwise the trailing partial
     * granule could never be committed. */
    rad::VMem odd;
    CHECK_OK(odd.reserve(g + 1));
    CHECK_EQ(odd.size(), 2 * g);

    CHECK_EQ(v.reserve(0), RAD_E_INVAL);
    CHECK_EQ(v.size(), 0);              /* a refused reserve releases what it held */
}

TEST(a_committed_range_is_backed_and_keeps_its_address) {
    if (!need_vmem(/*host_visible=*/true)) return;
    const int64_t g = rad::VMem::granularity();
    rad::VMem v;
    CHECK_OK(v.reserve(8 * g));
    void* const addr = v.base();

    CHECK_OK(v.commit(0, 2 * g));
    CHECK_EQ(v.committed(), 2 * g);
    CHECK(v.is_committed(0, 2 * g));
    CHECK(!v.is_committed(0, 3 * g));

    fill((uint8_t*)v.base(), 2 * g, 0x5eedu);
    uint8_t expect[128];
    fill(expect, sizeof expect, 0x5eedu);
    CHECK_EQ(std::memcmp(v.base(), expect, sizeof expect), 0);

    /* Growing at the far end keeps existing data and the base, from which every block index the
     * pool handed out is an offset. */
    CHECK_OK(v.commit(6 * g, 2 * g));
    CHECK_EQ(v.committed(), 4 * g);
    CHECK_EQ(v.base(), addr);
    CHECK_EQ(std::memcmp(v.base(), expect, sizeof expect), 0);
}

TEST(commit_rounds_outward_and_decommit_rounds_inward) {
    if (!need_vmem()) return;
    const int64_t g = rad::VMem::granularity();
    rad::VMem v;
    CHECK_OK(v.reserve(4 * g));

    /* Committing one byte commits its whole granule. */
    CHECK_OK(v.commit(g / 2, 1));
    CHECK_EQ(v.committed(), g);
    CHECK(v.is_committed(0, g));

    /* A decommit releases only whole granules; the rest of a partly covered granule is still
     * owned. */
    CHECK_OK(v.decommit(g / 2, 1));
    CHECK_EQ(v.committed(), g);
    CHECK_OK(v.decommit(0, g - 1));
    CHECK_EQ(v.committed(), g);
    CHECK_OK(v.decommit(0, g));
    CHECK_EQ(v.committed(), 0);
}

TEST(the_commit_quantum_is_the_pool_alignment_on_every_backend) {
    if (!need_vmem()) return;
    /* Both backends use RAD_ALIGN_POOL (which every pool is aligned to) as the granule, not the
     * driver's minimum (one reports a single host page), so the commit arithmetic checked without
     * a card is what a card performs, and growth avoids a driver call per page. */
    const int64_t g = rad::VMem::granularity();
    CHECK(g >= (int64_t)RAD_ALIGN_POOL);
    CHECK_EQ(g % (int64_t)RAD_ALIGN_POOL, 0);
}

TEST(committing_over_a_commit_maps_only_the_gap) {
    if (!need_vmem()) return;
    const int64_t g = rad::VMem::granularity();
    rad::VMem v;
    CHECK_OK(v.reserve(8 * g));

    /* A growing pool commits [0,n) each time n changes. The driver refuses overlapping maps, so
     * commit must map only the gap; a pool growing twice depends on it. */
    CHECK_OK(v.commit(0, 2 * g));
    CHECK_OK(v.commit(0, 5 * g));
    CHECK_EQ(v.committed(), 5 * g);
    CHECK_OK(v.commit(0, 5 * g));
    CHECK_EQ(v.committed(), 5 * g);

    /* Two islands and then the bridge between them. */
    rad::VMem w;
    CHECK_OK(w.reserve(8 * g));
    CHECK_OK(w.commit(0, g));
    CHECK_OK(w.commit(4 * g, g));
    CHECK_EQ(w.committed(), 2 * g);
    CHECK_OK(w.commit(0, 5 * g));
    CHECK_EQ(w.committed(), 5 * g);
    CHECK(w.is_committed(0, 5 * g));

    /* Past the end clamps rather than failing: the reserved range is the maximum. */
    CHECK_OK(w.commit(7 * g, 4 * g));
    CHECK_EQ(w.committed(), 6 * g);
}

TEST(decommitting_the_middle_leaves_the_ends) {
    if (!need_vmem()) return;
    const int64_t g = rad::VMem::granularity();
    rad::VMem v;
    CHECK_OK(v.reserve(8 * g));
    CHECK_OK(v.commit(0, 4 * g));
    CHECK_OK(v.decommit(g, g));

    CHECK_EQ(v.committed(), 3 * g);
    CHECK(v.is_committed(0, g));
    CHECK(!v.is_committed(g, g));
    CHECK(v.is_committed(2 * g, 2 * g));
    /* A span across the hole is not committed, which is what a caller checks before handing a
     * range to a kernel. */
    CHECK(!v.is_committed(0, 4 * g));

    /* Refilling the hole merges the extents, so the extent list does not grow without bound. */
    CHECK_OK(v.commit(g, g));
    CHECK_EQ(v.committed(), 4 * g);
    CHECK(v.is_committed(0, 4 * g));
}

TEST(a_recommitted_range_comes_back_zeroed) {
    if (!need_vmem(/*host_visible=*/true)) return;
    const int64_t g = rad::VMem::granularity();
    rad::VMem v;
    CHECK_OK(v.reserve(4 * g));
    CHECK_OK(v.commit(0, 2 * g));

    fill((uint8_t*)v.base(), 2 * g, 0xabcdu);
    CHECK((( uint8_t*)v.base())[g] != 0);

    /* Decommitted pages are actually released: recommitting returns zeroes, not the old bytes. A
     * decommit that only forgot the range would pass every test above. */
    CHECK_OK(v.decommit(0, 2 * g));
    CHECK_EQ(v.committed(), 0);
    CHECK_OK(v.commit(0, 2 * g));
    const uint8_t* b = (const uint8_t*)v.base();
    for (int64_t i = 0; i < 2 * g; i += 4093) CHECK_EQ((int)b[i], 0);
}

TEST(elastic_memory_is_accounted_and_released_whole) {
    if (!need_vmem()) return;
    const int64_t g = rad::VMem::granularity();
    const int64_t before = rad::rad_dev_vmem_committed();
    {
        rad::VMem v;
        CHECK_OK(v.reserve(8 * g));
        CHECK_OK(v.commit(0, 3 * g));
        CHECK_EQ(rad::rad_dev_vmem_committed() - before, 3 * g);
        CHECK_OK(v.decommit(0, g));
        CHECK_EQ(rad::rad_dev_vmem_committed() - before, 2 * g);
        /* Destruction releases what is still committed. Freeing a range with pages in it leaks
         * them and on some drivers fails the address free, so release() fixes the order. */
    }
    CHECK_EQ(rad::rad_dev_vmem_committed(), before);
}

/* ------------------------------------------------------------------ the ranged copy */

/* Every step's staging upload and the block-table entries that changed go through one ranged copy
 * per rank, so a wrong range offset is a wrong block id: another sequence's KV with fluent output.
 * The copy is issued behind a chain that rewrites the source, so it must read the chain's result,
 * and a range may overwrite part of the prefix after it is copied. The expected bytes are composed
 * on the host from the source's final contents. */
TEST(a_ranged_copy_lands_its_prefix_then_each_range_in_order) {
    const int64_t n = 8192, chain_bytes = 1 << 20;
    Stream st;
    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> next(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> big_a(chain_bytes, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> big_b(chain_bytes, RAD_MEM_DEVICE);
    DevBuf<RadCopyRange> list(8 * (int64_t)sizeof(RadCopyRange), RAD_MEM_HOST_PINNED);
    REQUIRE(src && dst && next && big_a && big_b && list);
    fill(src, n, 0x1234);
    fill(next, n, 0x5678);
    std::memset(big_a, 0x11, (size_t)chain_bytes);
    CHECK_OK(rad_memset_async(dst, 0xEE, n, st.s));
    CHECK_OK(rad_stream_sync(st.s));

    /* Five ranges: two adjacent at the destination, one written over the prefix, one from the
     * start of the source and one into the last bytes. */
    const RadCopyRange r[5] = {
        { 1024, 512, 64 }, { 2048, 576, 128 }, { 3000, 128, 32 }, { 0, 4000, 256 }, { 4, 8184, 8 },
    };
    std::memcpy(list, r, sizeof r);
    /* A chain ahead of the copy, ending with the source's final contents. */
    for (int i = 0; i < 8; ++i) CHECK_OK(rad_memcpy_async(big_b, big_a, chain_bytes, st.s));
    CHECK_OK(rad_memcpy_async(src, next, n, st.s));
    CHECK_OK(rad_memcpy_ranges_async(dst, src, 256, list, 5, st.s));
    CHECK_OK(rad_stream_sync(st.s));

    std::vector<uint8_t> want((size_t)n, 0xEE);
    std::memcpy(want.data(), next, 256);
    for (const RadCopyRange& x : r)
        std::memcpy(want.data() + x.dst, next + x.src, (size_t)x.bytes);
    CHECK_EQ(std::memcmp(dst, want.data(), (size_t)n), 0);

    /* Nothing to copy is not an error and moves nothing. */
    CHECK_OK(rad_memcpy_ranges_async(dst, src, 0, nullptr, 0, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(std::memcmp(dst, want.data(), (size_t)n), 0);
    CHECK_EQ(rad_memcpy_ranges_async(dst, src, 0, nullptr, 2, st.s), RAD_E_INVAL);
    CHECK_EQ(rad_memcpy_ranges_async(dst, src, -16, list, 1, st.s), RAD_E_INVAL);
}

/* The card's copy kernel moves 16-byte pieces: the prefix is a multiple of 16 and both bases are
 * 16-byte aligned. Both backends refuse a call outside that, so a caller bug fails on the host
 * suite and not first on a card. */
TEST(a_ranged_copy_refuses_what_the_cards_kernel_cannot_copy) {
    Stream st;
    DevBuf<uint8_t> src(4096, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(4096, RAD_MEM_HOST_PINNED);
    DevBuf<RadCopyRange> list((int64_t)sizeof(RadCopyRange), RAD_MEM_HOST_PINNED);
    REQUIRE(src && dst && list);
    *list.p = RadCopyRange{ 0, 0, 16 };
    CHECK_EQ(rad_memcpy_ranges_async(dst, src, 24, list, 1, st.s), RAD_E_INVAL);
    CHECK_EQ(rad_memcpy_ranges_async(dst + 4, src, 16, list, 1, st.s), RAD_E_UNSUPPORTED);
    CHECK_EQ(rad_memcpy_ranges_async(dst, src + 8, 16, list, 1, st.s), RAD_E_UNSUPPORTED);
    CHECK_OK(rad_memcpy_ranges_async(dst + 16, src + 32, 16, list, 1, st.s));
    CHECK_OK(rad_stream_sync(st.s));
}

/* ------------------------------------------------------------------ stream contract extras */

/* rad_stream_sync waits for the work submitted before the call, not for an empty queue: the step
 * thread syncs while another thread keeps issuing to the same stream, and a sync that waited for
 * the queue to drain would not return while the issuing continues. A pusher keeps the stream's
 * ring full: each pair is a 64 KiB copy and a copy of the pair's number into `last`. Every sync
 * must return while the pusher is still running, with every pair issued before it landed. */
TEST(stream_sync_returns_while_another_thread_keeps_issuing) {
    const int64_t piece = 64 << 10;
    const int64_t slots = 4096;          /* more pairs than the ring holds, so a slot is retired
                                          * before the pusher writes it again */
    Stream st;
    DevBuf<uint8_t> a(piece, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> b(piece, RAD_MEM_HOST_PINNED);
    DevBuf<uint32_t> seq(slots * 4, RAD_MEM_HOST_PINNED);
    DevBuf<uint32_t> last(64, RAD_MEM_HOST_PINNED);
    REQUIRE(a && b && seq && last);
    std::memset(a, 1, (size_t)piece);
    last[0] = 0;
    std::atomic<bool> stop{ false }, running{ true };
    std::atomic<int64_t> pushed{ 0 };
    std::thread pusher([&] {
        /* Bounded, so a sync that waits for an empty queue fails the checks below instead of
         * hanging: the pusher gives up after 100k pairs. */
        for (int64_t k = 1; !stop.load() && k <= 100000; ++k) {
            seq[k % slots] = (uint32_t)k;
            if (rad_memcpy_async(b, a, piece, st.s) < 0) break;
            if (rad_memcpy_async(last, seq + k % slots, 4, st.s) < 0) break;
            pushed.store(k);
        }
        running.store(false);
    });
    while (pushed.load() < 2048 && running.load()) std::this_thread::yield();
    int while_running = 0, behind = 0;
    for (int i = 0; i < 10; ++i) {
        const int64_t before = pushed.load();
        CHECK_OK(rad_stream_sync(st.s));
        while_running += running.load();
        behind += (int64_t)*(volatile uint32_t*)last.p < before;
    }
    stop.store(true);
    pusher.join();
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(while_running, 10);
    CHECK_EQ(behind, 0);
}

/* Only an event made for host waits can be waited on by the host; a local or plain event raises
 * no interrupt on a card, so a host sync on it is refused on both backends rather than spinning. */
TEST(a_host_sync_on_an_event_not_made_for_it_is_refused) {
    Stream st;
    RadEvent local = nullptr, plain = nullptr, host = nullptr;
    CHECK_OK(rad_event_create_local(&local));
    CHECK_OK(rad_event_create_as(&plain, 0));
    CHECK_OK(rad_event_create(&host));
    for (RadEvent e : { local, plain, host }) CHECK_OK(rad_event_record(e, st.s));
    CHECK_EQ(rad_event_sync(local), RAD_E_INVAL);
    CHECK_EQ(rad_event_sync(plain), RAD_E_INVAL);
    CHECK_OK(rad_event_sync(host));
    CHECK_OK(rad_stream_sync(st.s));
    /* Timing needs both events recorded. */
    RadEvent never = nullptr;
    CHECK_OK(rad_event_create(&never));
    float ms = 0;
    CHECK(rad_event_elapsed_ms(host, never, &ms) < 0);
    CHECK(rad_event_elapsed_ms(never, host, &ms) < 0);
    if (rad::device_is_host()) CHECK_EQ(rad_event_elapsed_ms(never, host, &ms), RAD_E_STATE);
    for (RadEvent e : { local, plain, host, never }) rad_event_destroy(e);
}

/* ------------------------------------------------------------------ gates */

/* Work queued behind a closed gate must not run until the host opens it, while work ahead of the
 * gate runs as usual: rad-kbench queues a whole timed batch behind one so the device never waits
 * for submission. The check behind the gate is bounded: a gate that does not hold would let a 2 KiB
 * copy land well inside 20 ms. */
TEST(nothing_behind_a_closed_gate_runs_until_it_opens) {
    Stream st;
    DevBuf<uint8_t> src(4096, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(4096, RAD_MEM_HOST_PINNED);
    REQUIRE(src && dst);
    fill(src, 4096, 7);
    std::memset(dst, 0, 4096);
    Event before, after;
    CHECK_OK(rad_memcpy_async(dst, src, 2048, st.s));
    CHECK_OK(rad_event_record(before.e, st.s));
    void* gate = nullptr;
    REQUIRE_EQ(rad_stream_gate(st.s, &gate), RAD_OK);
    REQUIRE(gate != nullptr);
    CHECK_OK(rad_memcpy_async(dst + 2048, src + 2048, 2048, st.s));
    CHECK_OK(rad_event_record(after.e, st.s));
    CHECK_OK(rad_event_sync(before.e));
    CHECK_EQ(std::memcmp(dst, src, 2048), 0);
    const auto t0 = std::chrono::steady_clock::now();
    int ran = 0;
    while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(20))
        ran |= rad_event_query(after.e) != 0;
    CHECK_EQ(ran, 0);
    int64_t untouched = 0;
    for (int i = 2048; i < 4096; ++i) untouched += ((volatile uint8_t*)dst.p)[i] == 0;
    CHECK_EQ(untouched, 2048ll);
    CHECK_OK(rad_gate_open(gate));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(rad_event_query(after.e), 1);
    CHECK_EQ(std::memcmp(dst, src, 4096), 0);
}

/* A ride a prefetch DMA list polls stays out of the signal pool until the engine has read it,
 * however early the caller returns it. The pool reuses a signal at 0 that no queue packet names,
 * and a DMA poll is none: a mark handed out again and set to 1 before the engine polls it would
 * hold the list until the next use completes, which can sit behind a wait for this very list. The
 * engine is held on an earlier list whose mark completes only once a gate opens, so the list
 * under test has not polled its mark when the mark's dispatch has run and it is returned. */
TEST(a_dma_lists_mark_stays_out_of_the_pool_until_the_engine_has_read_it) {
    if (rad::device_is_host()) SKIP("a card only");
    if (!rad_xp_supported(0)) SKIP("no prefetch DMA queue on this card");
    Stream held, st;
    DevBuf<uint8_t> a(256, RAD_MEM_DEVICE), b(256, RAD_MEM_DEVICE);
    DevBuf<uint32_t> word(64, RAD_MEM_HOST_PINNED);
    REQUIRE(a && b && word);
    *(volatile uint32_t*)word.p = 0;

    void* gate = nullptr;
    REQUIRE_EQ(rad_stream_gate(held.s, &gate), RAD_OK);
    void* first = nullptr;
    REQUIRE_EQ(rad_ride(held.s, &first), RAD_OK);
    CHECK_OK(rad_memset_async(a, 1, 256, held.s));
    REQUIRE_EQ(rad_xp_list(0, first, 0, nullptr, nullptr, nullptr, nullptr, 0, RAD_XP_NO_YIELD),
               RAD_OK);

    void* mark = nullptr;
    REQUIRE_EQ(rad_ride(st.s, &mark), RAD_OK);
    CHECK_OK(rad_memset_async(b, 2, 256, st.s));
    REQUIRE_EQ(rad_xp_list(0, mark, 0, nullptr, nullptr, nullptr, word, 7, RAD_XP_NO_YIELD),
               RAD_OK);
    CHECK_OK(rad_stream_sync(st.s));                 /* the mark is 0 now */
    rad_ride_release(mark, nullptr, 0);
    CHECK(!rad::aql::ride_reusable(mark));
    CHECK_EQ(*(volatile uint32_t*)word.p, 0u);

    CHECK_OK(rad_gate_open(gate));
    CHECK_OK(rad_stream_sync(held.s));
    const auto t0 = std::chrono::steady_clock::now();
    while (*(volatile uint32_t*)word.p != 7u &&
           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5))
        std::this_thread::yield();
    CHECK_EQ(*(volatile uint32_t*)word.p, 7u);
    bool back = false;
    while (!back && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(6))
        back = rad::aql::ride_reusable(mark);
    CHECK(back);
    rad_ride_release(first, nullptr, 0);
}

/* A host wait on a stream at a closed gate could only end when the waiting thread opened it, so it
 * is refused with RAD_E_STATE instead of hanging, and works again once the gate is open. */
TEST(a_host_wait_on_a_gated_stream_is_refused_not_a_deadlock) {
    Stream st;
    void* gate = nullptr;
    REQUIRE_EQ(rad_stream_gate(st.s, &gate), RAD_OK);
    CHECK_EQ(rad_stream_sync(st.s), RAD_E_STATE);
    CHECK(std::strstr(rad_dev_last_error(), "closed gate") != nullptr);
    CHECK_OK(rad_gate_open(gate));
    CHECK_OK(rad_stream_sync(st.s));
}

/* Behind a closed gate the queue only fills. Submissions up to the room succeed and the one after
 * is refused rather than waiting for room that cannot appear; opening the gate runs every accepted
 * submission in order. The ring holds 1024 tasks, the gate's own among them until the worker takes
 * it, so 1023 or 1024 fit. */
TEST(a_full_gated_queue_refuses_the_next_submission_instead_of_waiting) {
    if (!need_host_backend()) return;
    Stream st;
    DevBuf<uint8_t> a(64, RAD_MEM_DEVICE);
    REQUIRE(a);
    void* gate = nullptr;
    REQUIRE_EQ(rad_stream_gate(st.s, &gate), RAD_OK);
    CHECK(rad_gate_room(st.s) >= 1023);
    int ok = 0, refused = 0;
    for (int i = 0; i < 2048 && !refused; ++i) {
        const int rc = rad_memset_async(a, (ok + 1) & 0xff, 64, st.s);
        if (rc == RAD_OK) {
            ++ok;
        } else {
            CHECK_EQ(rc, RAD_E_STATE);
            ++refused;
        }
    }
    CHECK_EQ(refused, 1);
    CHECK(ok == 1023 || ok == 1024);
    CHECK_EQ(rad_gate_room(st.s), 0ll);
    CHECK_OK(rad_gate_open(gate));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ((int)a[0], ok & 0xff);
    CHECK_EQ((int)a[63], ok & 0xff);
}

/* The point of a gate: two events around work queued behind it time the work, not the host. The
 * host stalls 20 ms between the two records; without a gate that stall is inside the interval,
 * with one it is not. Timing is the behaviour here, and the margins are an order of magnitude. */
TEST(events_behind_a_gate_leave_the_hosts_submission_time_out) {
    Stream st;
    DevBuf<uint8_t> a(4096, RAD_MEM_DEVICE);
    REQUIRE(a);
    Event e0, e1;
    float open_ms = 0, gated_ms = 0;
    for (const bool gated : { false, true }) {
        void* gate = nullptr;
        if (gated) REQUIRE_EQ(rad_stream_gate(st.s, &gate), RAD_OK);
        CHECK_OK(rad_event_record(e0.e, st.s));
        CHECK_OK(rad_memset_async(a, 1, 4096, st.s));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK_OK(rad_memset_async(a, 2, 4096, st.s));
        CHECK_OK(rad_event_record(e1.e, st.s));
        if (gated) CHECK_OK(rad_gate_open(gate));
        CHECK_OK(rad_stream_sync(st.s));
        CHECK_OK(rad_event_elapsed_ms(e0.e, e1.e, gated ? &gated_ms : &open_ms));
    }
    CHECK(open_ms >= 15.0f);
    CHECK(gated_ms < 10.0f);
}

/* A pitched copy is ordered behind the copies before it like any other, and either pitch shorter
 * than the row is refused, not clamped. */
TEST(a_pitched_copy_reads_what_the_copies_before_it_wrote) {
    const int64_t W = 40, H = 9, SP = 64, DP = 48, big = 1 << 20;
    Stream st;
    DevBuf<uint8_t> src(SP * H, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> next(SP * H, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(DP * H, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> big_a(big, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> big_b(big, RAD_MEM_DEVICE);
    REQUIRE(src && next && dst && big_a && big_b);
    fill(src, SP * H, 1);
    fill(next, SP * H, 2);
    std::memset(big_a, 0, (size_t)big);
    CHECK_OK(rad_memset_async(dst, 0xCC, DP * H, st.s));
    for (int i = 0; i < 16; ++i) CHECK_OK(rad_memcpy_async(big_b, big_a, big, st.s));
    CHECK_OK(rad_memcpy_async(src, next, SP * H, st.s));
    CHECK_OK(rad_memcpy_2d_async(dst, DP, src, SP, W, H, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    int64_t wrong = 0;
    for (int64_t r = 0; r < H; ++r)
        for (int64_t c = 0; c < DP; ++c)
            wrong += dst[r * DP + c] != (c < W ? next[r * SP + c] : 0xCC);
    CHECK_EQ(wrong, 0ll);
    CHECK(rad_memcpy_2d_async(dst, DP, src, W - 1, W, H, st.s) < 0);
    CHECK(rad_memcpy_2d_async(dst, W - 1, src, SP, W, H, st.s) < 0);
    CHECK_OK(rad_memcpy_2d_async(dst, DP, src, SP, 0, H, st.s));     /* empty: nothing to do */
}

/* Freeing memory the device layer did not allocate would corrupt the heap; the host backend
 * refuses it with a warning and keeps its accounting. */
TEST(freeing_a_pointer_the_device_layer_did_not_allocate_is_ignored) {
    if (!need_host_backend()) return;
    int64_t used0 = 0, used1 = 0;
    CHECK_OK(rad::dev_vram_used(0, &used0));
    uint8_t on_stack[64];
    const std::string err = stderr_of([&] { rad_dev_free(on_stack, RAD_MEM_DEVICE); });
    CHECK(has(err, "not allocated by the device layer"));
    CHECK_OK(rad::dev_vram_used(0, &used1));
    CHECK_EQ(used1, used0);
}

/* ------------------------------------------------------------------ code objects */

/* The AQL backend picks the card's code object out of a kernel library's fat binary and reads
 * each kernel's argument layout from its metadata. This decides whether a library loads at all
 * on a given card, and a misread argument offset faults every launch. The readers are host code,
 * checked here against byte images built to the formats' specifications. */
namespace {

/* A clang offload bundle: magic, entry count, then per entry (offset, size, triple length,
 * triple), then the payloads. */
std::vector<unsigned char> offload_bundle(const std::vector<std::pair<std::string, std::string>>& e) {
    std::vector<unsigned char> b;
    auto u64 = [&b](uint64_t v) {
        for (int k = 0; k < 8; ++k) b.push_back((unsigned char)(v >> (8 * k)));
    };
    const char magic[] = "__CLANG_OFFLOAD_BUNDLE__";
    b.insert(b.end(), magic, magic + 24);
    u64(e.size());
    uint64_t off = 32;
    for (const auto& x : e) off += 24 + x.first.size();
    for (const auto& x : e) {
        u64(off);
        u64(x.second.size());
        u64(x.first.size());
        b.insert(b.end(), x.first.begin(), x.first.end());
        off += x.second.size();
    }
    for (const auto& x : e) b.insert(b.end(), x.second.begin(), x.second.end());
    return b;
}

/* The payload `bundle_code_object` picked, or "" when it refused. */
std::string pick(const std::vector<unsigned char>& b, const std::vector<std::string>& isas,
                 std::string* why = nullptr) {
    const void* out = nullptr;
    size_t size = 0;
    std::string w;
    const bool ok = rad::aql::bundle_code_object(b.data(), isas, &out, &size, &w);
    if (why) *why = w;
    if (!ok) return std::string();
    return std::string((const char*)out, size);
}

/* A minimal msgpack writer: the forms code object metadata uses. */
struct MsgPack {
    std::vector<unsigned char> b;
    void map(uint32_t n) { b.push_back((unsigned char)(0x80 | n)); }
    void arr(uint32_t n) { b.push_back((unsigned char)(0x90 | n)); }
    void str(const std::string& s) {
        if (s.size() < 32) b.push_back((unsigned char)(0xa0 | s.size()));
        else { b.push_back(0xd9); b.push_back((unsigned char)s.size()); }
        b.insert(b.end(), s.begin(), s.end());
    }
    void uint(uint64_t v) {
        if (v < 128) { b.push_back((unsigned char)v); return; }
        const int nb = v < 0x10000 ? 2 : v < 0x100000000ull ? 4 : 8;
        b.push_back(nb == 2 ? 0xcd : nb == 4 ? 0xce : 0xcf);
        for (int k = nb - 1; k >= 0; --k) b.push_back((unsigned char)(v >> (8 * k)));
    }
    void boolean(bool v) { b.push_back(v ? 0xc3 : 0xc2); }
};

/* An ELF64 file with one PT_NOTE program header whose note is NT_AMDGPU_METADATA over `desc`.
 * `cut` drops bytes from the end of the file. */
std::vector<unsigned char> elf_with_note(const std::vector<unsigned char>& desc, size_t cut = 0) {
    std::vector<unsigned char> f(64 + 56, 0);
    f[0] = 0x7f; f[1] = 'E'; f[2] = 'L'; f[3] = 'F'; f[4] = 2; f[5] = 1;
    auto put = [&f](size_t at, uint64_t v, int nb) {
        for (int k = 0; k < nb; ++k) f[at + (size_t)k] = (unsigned char)(v >> (8 * k));
    };
    put(32, 64, 8);                                  /* e_phoff */
    put(54, 56, 2);                                  /* e_phentsize */
    put(56, 1, 2);                                   /* e_phnum */
    const size_t note = f.size();
    std::vector<unsigned char> n(12, 0);
    const uint32_t namesz = 7, descsz = (uint32_t)desc.size(), type = 32;
    std::memcpy(n.data(), &namesz, 4);
    std::memcpy(n.data() + 4, &descsz, 4);
    std::memcpy(n.data() + 8, &type, 4);
    const char name[8] = "AMDGPU";
    n.insert(n.end(), name, name + 8);
    n.insert(n.end(), desc.begin(), desc.end());
    while (n.size() % 4) n.push_back(0);
    put(64, 4, 4);                                   /* p_type = PT_NOTE */
    put(64 + 8, note, 8);                            /* p_offset */
    put(64 + 32, n.size(), 8);                       /* p_filesz */
    f.insert(f.end(), n.begin(), n.end());
    f.resize(f.size() - cut);
    return f;
}

/* Metadata for two kernels: one with an explicit scalar, a buffer, a hidden block count and the
 * hostcall buffer this backend does not provide; one with no arguments and a long symbol. */
std::vector<unsigned char> two_kernels() {
    MsgPack m;
    m.map(2);
    m.str("amdhsa.version"); m.arr(2); m.uint(1); m.uint(2);
    m.str("amdhsa.kernels"); m.arr(2);
    m.map(6);
    m.str(".symbol"); m.str("scale.kd");
    m.str(".kernarg_segment_size"); m.uint(280);
    m.str(".group_segment_fixed_size"); m.uint(70000);
    m.str(".private_segment_fixed_size"); m.uint(16);
    m.str(".uses_dynamic_stack"); m.boolean(false);
    m.str(".args"); m.arr(4);
    const struct { uint32_t off, size; const char* kind; } args[4] = {
        { 0, 4, "by_value" }, { 8, 8, "global_buffer" }, { 16, 4, "hidden_block_count_x" },
        { 24, 8, "hidden_hostcall_buffer" },
    };
    for (const auto& a : args) {
        m.map(3);
        m.str(".offset"); m.uint(a.off);
        m.str(".size"); m.uint(a.size);
        m.str(".value_kind"); m.str(a.kind);
    }
    m.map(3);
    m.str(".symbol"); m.str("a_kernel_whose_symbol_is_longer_than_31.kd");
    m.str(".uses_dynamic_stack"); m.boolean(true);
    m.str(".kernarg_segment_size"); m.uint(0);
    return m.b;
}

}  /* namespace */

TEST(the_cards_exact_code_object_wins_and_its_family_build_is_the_fallback) {
    const auto b = offload_bundle({
        { "host-x86_64-unknown-linux-gnu-", "HOST" },
        { "hipv4-amdgcn-amd-amdhsa--gfx1201", "EXACT" },
        { "hipv4-amdgcn-amd-amdhsa--gfx12-generic", "FAMILY" },
        { "hipv4-amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-", "PINNED" },
        { "hipv4-amdgcn-amd-amdhsa--gfx942", "ANYMODE" },
        { "hipv4-amdgcn-amd-amdhsa--gfx1100", "" },          /* an empty entry is skipped */
    });
    const std::string pre = "amdgcn-amd-amdhsa--";
    CHECK_EQ(pick(b, { pre + "gfx1201", pre + "gfx12-generic" }), std::string("EXACT"));
    CHECK_EQ(pick(b, { pre + "gfx1200", pre + "gfx12-generic" }), std::string("FAMILY"));
    /* A code object pinned to the card's mode beats one that runs in either mode, and one pinned
     * to another mode never runs. */
    CHECK_EQ(pick(b, { pre + "gfx942:sramecc+:xnack-" }), std::string("PINNED"));
    CHECK_EQ(pick(b, { pre + "gfx942:sramecc-:xnack-" }), std::string("ANYMODE"));
    CHECK_EQ(pick(b, { "gfx942:sramecc+:xnack-" }), std::string("PINNED"));   /* no prefix */
    std::string why;
    CHECK_EQ(pick(b, { pre + "gfx1100" }, &why), std::string());
    CHECK(has(why, "gfx1201") && has(why, "gfx942:sramecc+:xnack-") && has(why, "this card runs [gfx1100]"));
    /* A card without the mode a code object pins cannot run it. */
    const auto pinned = offload_bundle({ { "hip-amdgcn-amd-amdhsa--gfx90a:xnack-", "X" } });
    CHECK_EQ(pick(pinned, { pre + "gfx90a" }, &why), std::string());
    CHECK_EQ(pick(pinned, { pre + "gfx90a:xnack-" }), std::string("X"));
}

TEST(a_bundle_that_is_not_one_is_refused_by_name) {
    const std::string pre = "amdgcn-amd-amdhsa--";
    std::string why;
    std::vector<unsigned char> ccob(64, 0);
    std::memcpy(ccob.data(), "CCOB", 4);
    CHECK_EQ(pick(ccob, { pre + "gfx1201" }, &why), std::string());
    CHECK(has(why, "compressed"));
    std::vector<unsigned char> junk(64, 'x');
    CHECK_EQ(pick(junk, { pre + "gfx1201" }, &why), std::string());
    CHECK(has(why, "does not start with"));
    auto none = offload_bundle({});
    CHECK_EQ(pick(none, { pre + "gfx1201" }, &why), std::string());
    CHECK(has(why, "entry count"));
    auto many = offload_bundle({ { "hip-amdgcn-amd-amdhsa--gfx1201", "A" } });
    const uint64_t n = 4097;
    std::memcpy(many.data() + 24, &n, 8);
    CHECK_EQ(pick(many, { pre + "gfx1201" }, &why), std::string());
    CHECK(has(why, "entry count"));
    auto triple = offload_bundle({ { "hip-amdgcn-amd-amdhsa--gfx1201", "A" } });
    const uint64_t tl = 5000;
    std::memcpy(triple.data() + 32 + 16, &tl, 8);
    CHECK_EQ(pick(triple, { pre + "gfx1201" }, &why), std::string());
    CHECK(has(why, "triple"));
    const void* out = (const void*)1;
    size_t size = 1;
    CHECK(!rad::aql::bundle_code_object(nullptr, { pre + "gfx1201" }, &out, &size, &why));
    CHECK(out == nullptr && size == 0);
}

TEST(kernel_argument_layouts_come_from_the_metadata_note) {
    const auto elf = elf_with_note(two_kernels());
    std::vector<rad::aql::KernelMeta> ks;
    std::string why;
    REQUIRE(rad::aql::code_object_kernels(elf.data(), elf.size(), &ks, &why));
    REQUIRE_EQ(ks.size(), 2u);
    const rad::aql::KernelMeta& k = ks[0];
    CHECK_EQ(k.symbol, std::string("scale.kd"));
    CHECK_EQ(k.kernarg_size, 280u);
    CHECK_EQ(k.group_size, 70000u);
    CHECK_EQ(k.private_size, 16u);
    CHECK(!k.dynamic_stack);
    REQUIRE_EQ(k.args.size(), 4u);
    using H = rad::aql::Hidden;
    const struct { uint32_t off, size; H h; } want[4] = {
        { 0, 4, H::None }, { 8, 8, H::None }, { 16, 4, H::BlockCountX }, { 24, 8, H::Unsupported },
    };
    for (size_t i = 0; i < 4; ++i) {
        CHECK_EQ(k.args[i].offset, want[i].off);
        CHECK_EQ(k.args[i].size, want[i].size);
        CHECK(k.args[i].hidden == want[i].h);
    }
    CHECK_EQ(k.args[3].kind, std::string("hidden_hostcall_buffer"));
    CHECK_EQ(ks[1].symbol, std::string("a_kernel_whose_symbol_is_longer_than_31.kd"));
    CHECK(ks[1].dynamic_stack);
    CHECK(ks[1].args.empty());
}

TEST(a_damaged_code_object_is_refused_not_misread) {
    std::vector<rad::aql::KernelMeta> ks;
    std::string why;
    /* The note's descriptor cut short: the metadata is not there. */
    auto cut = elf_with_note(two_kernels(), 40);
    CHECK(!rad::aql::code_object_kernels(cut.data(), cut.size(), &ks, &why));
    CHECK(has(why, "metadata"));
    /* The note intact but its msgpack truncated inside a map. */
    std::vector<unsigned char> half = two_kernels();
    half.resize(half.size() / 2);
    auto bad = elf_with_note(half);
    CHECK(!rad::aql::code_object_kernels(bad.data(), bad.size(), &ks, &why));
    CHECK(has(why, "malformed"));
    /* Not ELF64, and program headers past the end. */
    std::vector<unsigned char> elf = elf_with_note(two_kernels());
    elf[4] = 1;
    CHECK(!rad::aql::code_object_kernels(elf.data(), elf.size(), &ks, &why));
    CHECK(has(why, "64-bit ELF"));
    elf = elf_with_note(two_kernels());
    elf[56] = 200;
    CHECK(!rad::aql::code_object_kernels(elf.data(), elf.size(), &ks, &why));
    CHECK(has(why, "past its end"));
    /* Metadata without a kernel list. */
    MsgPack m;
    m.map(1);
    m.str("amdhsa.version"); m.arr(0);
    auto nolist = elf_with_note(m.b);
    CHECK(!rad::aql::code_object_kernels(nolist.data(), nolist.size(), &ks, &why));
    CHECK(has(why, "amdhsa.kernels"));
}

/* ------------------------------------------------------------------ lever IKA (tp8 loop W3)
 *
 * RADIANCE_AQL_IKA=1 plays the packets of kernels their own module names in r4d_ika_kernels without the packet's
 * release, and without its acquire where Ctx::haz_mark allows (DRAFTER track round 50). Which kernel is named is a pure
 * function of its mangled symbol (core/device/aql.h ika_identifier / ika_listed), so it runs on any backend. The
 * symbols below are the IKA libr4d's own (ds41-drafter-ika-f1349e59, kernels/libr4d.so) and exl3r4d's: the first
 * matcher took `<length><name>` behind a non-digit only, so every anonymous-namespace kernel (`_ZN12_GLOBAL__N_1..`,
 * 140 of the 147 listed libr4d names) was missed; and a listed identifier must never match a namespace component or a
 * template argument (that kernel holds no in-kernel fence). */
TEST(ika_names_a_kernel_by_its_own_identifier_in_the_mangled_symbol) {
    using rad::aql::ika_identifier;
    struct C { const char* sym; const char* id; };
    const C cases[] = {
        { "_ZN12_GLOBAL__N_113binary_kernelEPKtS1_Ptjjjjijf", "binary_kernel" },
        { "_ZN12_GLOBAL__N_120ds41_attn_dec_kernelILi1ELi1024ELi2ELi4ELb1ELb0ELb0ELb0EEEvNSt11conditionalIXT5_ENS_"
          "13DsAttnArgsOrtENS_10DsAttnArgsEE4typeE", "ds41_attn_dec_kernel" },
        { "_Z28r4d_qk_norm_rope_gate_kernelILi128ELi0EEvPK14__hip_bfloat16S2_PS0_S3_S3_PKvS5_S5_S5_liiiffiiiii9QkKvStore",
          "r4d_qk_norm_rope_gate_kernel" },
        { "_Z20rmsnorm_short_kernelILb0EEvPKtPKvPtjfffjjj", "rmsnorm_short_kernel" },
        { "_Z11fill_kernelIjEvPT_jjS0_", "fill_kernel" },
        { "_Z19exl3r4d_gemm_kernelILi1EEvv", "exl3r4d_gemm_kernel" },
        { "_ZL11fill_kernelPfi", "fill_kernel" },                 /* a static kernel */
        { "_ZN3r4d4gemmIfEEvv", "gemm" },                          /* a named namespace */
        { "_ZN3r4d12_GLOBAL__N_14gemmEv", "gemm" },                /* nested namespaces */
        { "_ZNK3r4d4gemmEv", "gemm" },                             /* qualifiers before the prefix */
        { "_ZNSt4gemmEv", "gemm" },                                /* std:: */
        { "_Z3fooB5cxx11v", "foo" },                               /* an ABI tag after the name */
        { "_Z6kernelI13binary_kernelEvv", "kernel" },              /* a template argument is not the name */
        { "_ZN13binary_kernel6helperEv", "helper" },               /* a namespace component is not the name */
        { "_Z14gemm_kernel_xxv", "gemm_kernel_xx" },
        { "aql_copy16", "aql_copy16" },                            /* extern "C": the symbol is the name */
        { "_Z", "" }, { "_ZN", "" }, { "_ZNE", "" }, { "_Z99abc", "" }, { "_Z0v", "" }, { "_ZZ3fooE3bar", "" },
    };
    for (const C& c : cases) {
        const std::string got = ika_identifier(c.sym);
        if (got != c.id) fprintf(stderr, "    %s -> '%s' (want '%s')\n", c.sym, got.c_str(), c.id);
        CHECK(got == c.id);
    }
    const char* const list[] = { "binary_kernel", nullptr, "", "gemm", "exl3r4d_gemm_kernel", "ds41_attn_dec_kernel" };
    const int n = (int)(sizeof list / sizeof list[0]);
    using rad::aql::ika_listed;
    CHECK(ika_listed("_ZN12_GLOBAL__N_113binary_kernelEPKtS1_Ptjjjjijf", list, n));
    CHECK(ika_listed(cases[1].sym, list, n));
    CHECK(ika_listed("_Z19exl3r4d_gemm_kernelILi1EEvv", list, n));
    CHECK(ika_listed("_ZN3r4d4gemmIfEEvv", list, n));
    CHECK(ika_listed("_Z4gemmv", list, n));
    CHECK(!ika_listed("_Z6kernelI13binary_kernelEvv", list, n));
    CHECK(!ika_listed("_ZN13binary_kernel6helperEv", list, n));
    CHECK(!ika_listed("_Z14gemm_kernel_xxv", list, n));
    CHECK(!ika_listed("_Z5xgemmv", list, n));
    CHECK(!ika_listed("_Z20rmsnorm_short_kernelILb0EEvPKtPKvPtjfffjjj", list, n));
    CHECK(!ika_listed("_Z", list, n));
    CHECK(!ika_listed("", list, n));
    CHECK(!ika_listed("_Z4gemmv", nullptr, 0));
    CHECK(!ika_listed("_Z4gemmv", list, 0));
}

/* tp8 loop W8 (DECODE review of the DRAFTER's lever CIK): RADIANCE_AQL_CIK=1 chains lever CIK's kernels inside the AQL backend only;
 * the engine's chain decision -- the one the plugins see (select.cpp gives every chainable row its `chain` geometry, rad_chain_on) --
 * stays the engine's (`pays`). CIK=2 turns it on too (the DRAFTER's round-62 form of 1: on the DeepSeek line the chainable libr4d
 * rows' named chained forms, the 4-rank exact all-reduces at decode sizes among them). Only the AQL backend ever chains. */
TEST(cik_one_leaves_the_plugins_chain_decision_to_the_engine) {
    struct C { int pays, aql; const char* cik; int want; };
    const C cases[] = {
        { 0, 1, nullptr, 0 }, { 0, 1, "1", 0 }, { 0, 1, "2", 1 }, { 0, 1, "0", 0 }, { 0, 1, "", 0 }, { 0, 1, "3", 0 },
        { 1, 1, nullptr, 1 }, { 1, 1, "1", 1 }, { 1, 1, "2", 1 }, { 1, 1, "0", 1 },
        { 0, 0, "2", 0 }, { 1, 0, nullptr, 0 }, { 1, 0, "2", 0 },
    };
    for (const C& c : cases) {
        const int got = rad_dev_chain_decide(c.pays, c.aql, c.cik);
        if (got != c.want) fprintf(stderr, "    pays %d aql %d CIK=%s -> %d (want %d)\n", c.pays, c.aql, c.cik ? c.cik : "(unset)", got, c.want);
        CHECK_EQ(got, c.want);
    }
    /* the live decision on this backend: on only where the backend is "aql" */
    const char* had = std::getenv("RADIANCE_AQL_CIK");
    const std::string keep = had ? had : "";
    setenv("RADIANCE_AQL_CIK", "2", 1);
    rad_dev_chain_infer(0);
    const int live = rad_dev_chain_enabled();
    CHECK_EQ(live, std::strcmp(rad::device_backend_name(), "aql") == 0 ? 1 : 0);
    if (had) setenv("RADIANCE_AQL_CIK", keep.c_str(), 1);
    else unsetenv("RADIANCE_AQL_CIK");
    rad_dev_chain_infer(0);
    CHECK_EQ(rad_dev_chain_enabled(), 0);
}

/* tp8 loop W8: lever CTA's block layout (core/device/aql.h cta_pack, the DRAFTER's round-63 placement): for argument lengths 0 .. 992,
 * every block starts on 64 bytes, no block's arguments [o, o + len) meet any block's record [o' + 992, o' + 1024), the records are
 * disjoint and in order, the end is the last record's; 15 blocks of 64-byte arguments share a group (2 KB, not 15 KB). */
TEST(cta_blocks_never_put_arguments_over_a_record) {
    using rad::aql::cta_pack;
    const size_t R = RAD_CHAIN_KARG_OFF, B = RAD_CHAIN_REC_BYTES;
    {
        std::vector<uint32_t> len(16, 64);
        std::vector<size_t> off(16);
        const size_t end = cta_pack(len.data(), 15, R, B, off.data());
        CHECK_EQ(off[14], (size_t)896);
        CHECK_EQ(end, (size_t)(896 + R + B));
        (void)cta_pack(len.data(), 16, R, B, off.data());
        CHECK_EQ(off[15], (size_t)((960 + R + 63) & ~size_t(63)));
        CHECK_EQ(cta_pack(len.data(), 0, R, B, off.data()), (size_t)0);
    }
    const uint32_t pick[] = { 0, 1, 8, 32, 48, 63, 64, 65, 120, 128, 200, 256, 500, 928, 960, 961, 991, 992 };
    uint64_t z = 0x9e3779b97f4a7c15ull;
    int bad = 0;
    for (int trial = 0; trial < 400; ++trial) {
        z = z * 6364136223846793005ull + 1442695040888963407ull;
        const size_t n = 1 + (size_t)((z >> 33) % 60);
        std::vector<uint32_t> len(n);
        for (size_t i = 0; i < n; ++i) {
            z = z * 6364136223846793005ull + 1442695040888963407ull;
            len[i] = (z >> 40) % 3 == 0 ? (uint32_t)((z >> 20) % (R + 1)) : pick[(z >> 33) % (sizeof pick / sizeof pick[0])];
        }
        std::vector<size_t> off(n);
        const size_t end = cta_pack(len.data(), n, R, B, off.data());
        size_t last = 0;
        for (size_t i = 0; i < n; ++i) {
            if (off[i] % 64) ++bad;
            if (i && off[i] <= off[i - 1]) ++bad;
            last = std::max(last, off[i] + R + B);
            for (size_t j = 0; j < n; ++j) {
                const size_t a0 = off[j], a1 = off[j] + len[j], r0 = off[i] + R, r1 = r0 + B;
                if (a0 < r1 && r0 < a1) ++bad;                                   /* arguments over a record */
                if (i != j && off[j] + R < r1 && r0 < off[j] + R + B) ++bad;     /* two records overlap */
            }
        }
        if (end != last) ++bad;
    }
    CHECK_EQ(bad, 0);
}

/* tp8 loop W3s (fn4 aql_ika = switch 107): a recording makes the marks of both forms and the switch picks at play
 * (core/device/aql.h ika_play_mark / ika_play_release_none). Off, a record plays exactly the rule's own mark and keeps its
 * release whatever IKA marked (the packets of a start without the lever); on, IKA's marks -- the rule's mark under IKA's
 * windows, or IKA's own drop of a self-acquiring record -- and a self-acquiring record's release goes unless a record or
 * ride completes on its packet. */
TEST(ika_play_picks_the_rule_marks_off_and_ikas_on) {
    using rad::aql::ika_play_mark;
    using rad::aql::ika_play_release_none;
    for (int b = 0; b < 16; ++b) {
        const bool noacq = b & 1, noacq_ika = b & 2, ika = b & 4, ikaok = b & 8;
        CHECK_EQ(ika_play_mark(false, noacq, noacq_ika, ika, ikaok), noacq);
        CHECK_EQ(ika_play_mark(true, noacq, noacq_ika, ika, ikaok), noacq_ika || (ika && ikaok));
    }
    CHECK(!ika_play_mark(true, true, false, false, true));    /* off-form mark only: on plays IKA's walk, which kept it */
    CHECK(!ika_play_mark(true, false, false, false, true));   /* an IKA bit on a kernel that is not self-acquiring is ignored */
    CHECK(ika_play_mark(true, false, false, true, true));
    for (int b = 0; b < 8; ++b) {
        const bool live = b & 1, ika = b & 2, completes = b & 4;
        CHECK_EQ(ika_play_release_none(live, ika, completes), live && ika && !completes);
    }
}

/* tp8 loop R48 (PREFILL round 48): lever CIK's width bound (core/device/aql.h cik_lanes_of / cik_too_wide). Unset or not a
 * positive number = no bound: every CIK dispatch chains as in the DRAFTER's form; set, a CIK kernel's dispatch of more than N
 * work-items keeps its record off (plays as an IKA kernel), one of N or fewer chains; a named chained form is never bounded. The
 * DeepSeek shapes: a decode lane's quant at 16 rows x 5,120 columns (81,920 work-items) chains under the arm's 262,144, a prefill
 * chunk's at 4,096 rows (20,971,520) and a ~1.1k-row BG newcomer's (5,632,000) do not. */
TEST(cik_bound_keeps_only_wide_cik_dispatches_unchained_and_unset_bounds_nothing) {
    using rad::aql::cik_lanes_of;
    using rad::aql::cik_too_wide;
    CHECK_EQ(cik_lanes_of(nullptr), UINT64_MAX);
    CHECK_EQ(cik_lanes_of(""), UINT64_MAX);
    CHECK_EQ(cik_lanes_of("0"), UINT64_MAX);
    CHECK_EQ(cik_lanes_of("-5"), UINT64_MAX);
    CHECK_EQ(cik_lanes_of("on"), UINT64_MAX);
    CHECK_EQ(cik_lanes_of("1"), (uint64_t)1);
    CHECK_EQ(cik_lanes_of("262144"), (uint64_t)262144);
    CHECK_EQ(cik_lanes_of("8589934592"), (uint64_t)8589934592ull);   /* beyond 32 bits */
    const uint64_t none = cik_lanes_of(nullptr), b = cik_lanes_of("262144");
    for (uint64_t lanes : {uint64_t(1), uint64_t(81920), uint64_t(262144), uint64_t(262145), uint64_t(5632000),
                           uint64_t(20971520), uint64_t(UINT32_MAX) * 3}) {
        CHECK(!cik_too_wide(true, lanes, none));     /* unset: the DRAFTER's form, every CIK dispatch chains */
        CHECK(!cik_too_wide(false, lanes, none));
        CHECK(!cik_too_wide(false, lanes, b));       /* a named chained form keeps its own rule */
        CHECK_EQ(cik_too_wide(true, lanes, b), lanes > 262144);
    }
    CHECK(!cik_too_wide(true, 81920, b));            /* decode lane quant chains */
    CHECK(cik_too_wide(true, 20971520, b));          /* prefill chunk quant plays as IKA */
    CHECK(cik_too_wide(true, 5632000, b));           /* BG newcomer quant plays as IKA */
}

/* The source side of the same rule (libr4d/r4d_ika_list.inc is what libr4d built with R4D_IKA exports): every kernel
 * definition in libr4d whose identifier the list names starts with R4D_IKA_ENTRY(), and every definition that starts
 * with it is listed. A same-named kernel without the entry (another unit's anonymous namespace, say) would be treated as
 * self-acquiring and play without both packet fences: stale reads. Reads the source tree beside this test's fixtures;
 * skips where it is not there (inside an image). */
namespace {
std::string ika_strip_comments(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, 2, "//") == 0) { while (i < s.size() && s[i] != '\n') ++i; continue; }
        if (s.compare(i, 2, "/*") == 0) {
            const size_t e = s.find("*/", i + 2);
            for (size_t k = i; k < (e == std::string::npos ? s.size() : e + 2); ++k) if (s[k] == '\n') o += '\n';
            i = e == std::string::npos ? s.size() : e + 2;
            continue;
        }
        if (s[i] == '\'' && (i == 0 || !std::isalnum((unsigned char)s[i - 1]))) {   /* a character literal, kept whole */
            o += s[i++];
            while (i < s.size() && s[i] != '\'' && s[i] != '\n') { if (s[i] == '\\' && i + 1 < s.size()) o += s[i++]; o += s[i++]; }
            if (i < s.size()) o += s[i++];
            continue;
        }
        if (s[i] == '"') {   /* a string literal, kept whole */
            o += s[i++];
            while (i < s.size() && s[i] != '"') { if (s[i] == '\\' && i + 1 < s.size()) o += s[i++]; o += s[i++]; }
            if (i < s.size()) o += s[i++];
            continue;
        }
        o += s[i++];
    }
    return o;
}
bool ika_ident_char(char c) { return std::isalnum((unsigned char)c) || c == '_'; }
/* The __global__ definitions of a source text: (identifier, whether the body's first statement is R4D_IKA_ENTRY -- or `macro`:
 * lever CIK-X's test asks for R4D_IKA_ENTRY_X). */
std::vector<std::pair<std::string, bool>> ika_kernel_defs(const std::string& t, const char* macro = "R4D_IKA_ENTRY") {
    std::vector<std::pair<std::string, bool>> out;
    for (size_t at = t.find("__global__"); at != std::string::npos; at = t.find("__global__", at + 10)) {
        if ((at > 0 && ika_ident_char(t[at - 1])) || (at + 10 < t.size() && ika_ident_char(t[at + 10]))) continue;
        size_t p = at + 10;
        std::string name;
        auto skip_parens = [&](size_t q) {   /* q at '(' -> past its ')' */
            int d = 0;
            for (; q < t.size(); ++q) {
                if (t[q] == '(') ++d;
                else if (t[q] == ')' && --d == 0) return q + 1;
            }
            return q;
        };
        while (p < t.size()) {
            while (p < t.size() && std::isspace((unsigned char)t[p])) ++p;
            if (p >= t.size()) break;
            if (!ika_ident_char(t[p])) { if (t[p] == '*' || t[p] == '&' || t[p] == ':') { ++p; continue; } break; }
            size_t e = p;
            while (e < t.size() && ika_ident_char(t[e])) ++e;
            const std::string w = t.substr(p, e - p);
            size_t q = e;
            while (q < t.size() && std::isspace((unsigned char)t[q])) ++q;
            if (q < t.size() && t[q] == '(') {
                if (w == "__launch_bounds__" || w == "__attribute__" || w == "R4D_WAVES" || w == "alignas" ||
                    w == "__declspec") { p = skip_parens(q); continue; }
                name = w;
                p = skip_parens(q);
                break;
            }
            p = e;
        }
        if (name.empty()) continue;
        while (p < t.size() && t[p] != '{' && t[p] != ';') ++p;
        if (p >= t.size() || t[p] == ';') continue;   /* a declaration */
        size_t b = p + 1;
        while (b < t.size() && std::isspace((unsigned char)t[b])) ++b;
        out.emplace_back(name, t.compare(b, std::strlen(macro), macro) == 0);
    }
    return out;
}
}  // namespace

TEST(ika_libr4d_lists_exactly_the_kernels_that_hold_the_in_kernel_fences) {
    const std::string root = std::string(RAD_CHAT_FIXTURES) + "/../../../libr4d";
    std::FILE* lf = std::fopen((root + "/r4d_ika_list.inc").c_str(), "rb");
    if (!lf) SKIP("no libr4d source tree at %s", root.c_str());
    std::string lt;
    for (int c; (c = std::fgetc(lf)) != EOF;) lt += (char)c;
    std::fclose(lf);
    std::vector<std::string> names;
    for (size_t q = lt.find('"'); q != std::string::npos; q = lt.find('"', q + 1)) {
        const size_t e = lt.find('"', q + 1);
        if (e == std::string::npos) break;
        names.push_back(lt.substr(q + 1, e - q - 1));
        q = e;
    }
    CHECK(names.size() >= 100);
    std::vector<std::pair<std::string, bool>> defs;
    if (DIR* d = opendir(root.c_str())) {
        while (dirent* de = readdir(d)) {
            const std::string f = de->d_name;
            const bool src = (f.size() > 4 && f.compare(f.size() - 4, 4, ".hip") == 0) ||
                             (f.size() > 2 && f.compare(f.size() - 2, 2, ".h") == 0) ||
                             (f.size() > 4 && f.compare(f.size() - 4, 4, ".cuh") == 0);
            if (!src) continue;
            std::FILE* sf = std::fopen((root + "/" + f).c_str(), "rb");
            if (!sf) continue;
            std::string st;
            for (int c; (c = std::fgetc(sf)) != EOF;) st += (char)c;
            std::fclose(sf);
            for (auto& x : ika_kernel_defs(ika_strip_comments(st))) defs.push_back(x);
        }
        closedir(d);
    }
    CHECK(defs.size() >= names.size());
    int listed_defs = 0, entry_defs = 0;
    for (const std::string& n : names) {
        int found = 0, with = 0;
        for (const auto& x : defs) if (x.first == n) { ++found; with += x.second ? 1 : 0; }
        if (found == 0 || with != found) fprintf(stderr, "    listed %s: %d definition(s), %d with the entry\n", n.c_str(), found, with);
        CHECK(found > 0);
        CHECK_EQ(with, found);
        listed_defs += found;
    }
    for (const auto& x : defs) {
        if (!x.second) continue;
        ++entry_defs;
        bool in = false;
        for (const std::string& n : names) in = in || n == x.first;
        if (!in) fprintf(stderr, "    %s holds R4D_IKA_ENTRY() but is not listed\n", x.first.c_str());
        CHECK(in);
    }
    fprintf(stderr, "    %zu listed names, %d definitions of them, %d definitions with the entry, %zu kernel definitions scanned\n",
            names.size(), listed_defs, entry_defs, defs.size());
}

/* Lever CIK-X (tp8 loop R49c): the capability rule as a pure function -- a CHAIN module's nochain-listed kernel is not chain-capable
 * (its code holds IKA's plain entry: it neither waits for a record nor adds to the counter), everything else as before. */
TEST(cikx_keeps_a_nochain_listed_kernel_off_the_chain_and_changes_nothing_else) {
    using rad::aql::cik_capable;
    int n = 0;
    for (int b = 0; b < 32; ++b) {
        const bool named = b & 1, cmod = b & 2, listed = b & 4, nochain = b & 8, core = b & 16;
        const bool before = !named && ((cmod && listed) || core);   /* the rule before CIK-X (aql.cpp resolve) */
        const bool now = cik_capable(named, cmod, listed, nochain, core);
        if (!nochain) CHECK_EQ(now, before);                         /* no nochain list = today's decision */
        if (nochain && !core) CHECK(!now);                           /* a listed plain-entry kernel never chains */
        if (named) CHECK(!now);                                      /* a named chained form keeps its own done */
        n += now ? 1 : 0;
    }
    CHECK_EQ(n, 9);   /* !named && (core || (cmod && listed && !nochain)): the 8 combinations with core + 1 without */
}

/* The source side of CIK-X: r4d_ika_nochain.inc names exactly the kernels whose definitions start with R4D_IKA_ENTRY_X(), each is
 * IKA-listed (r4d_ika_list.inc), and every file holding one includes r4d_ika_x.h and is in libr4d/CMakeLists.txt's CIK-X file list
 * (the files that get R4D_IKA_CHAIN_X=1). A plain-entry kernel missing from the list would be made chain-capable by the engine and
 * run unordered without waiting; a listed kernel holding the chain entry is only slower (no record: IKA's entry + two checks). */
TEST(cikx_libr4d_lists_exactly_the_kernels_that_keep_the_plain_entry) {
    const std::string root = std::string(RAD_CHAT_FIXTURES) + "/../../../libr4d";
    auto slurp = [](const std::string& f, std::string* out) {
        std::FILE* fp = std::fopen(f.c_str(), "rb");
        if (!fp) return false;
        out->clear();
        for (int c; (c = std::fgetc(fp)) != EOF;) *out += (char)c;
        std::fclose(fp);
        return true;
    };
    std::string nt, lt, cm;
    if (!slurp(root + "/r4d_ika_nochain.inc", &nt)) SKIP("no libr4d source tree at %s", root.c_str());
    CHECK(slurp(root + "/r4d_ika_list.inc", &lt));
    CHECK(slurp(root + "/CMakeLists.txt", &cm));
    auto quoted = [](const std::string& t) {
        std::vector<std::string> v;
        const std::string u = ika_strip_comments(t);
        for (size_t q = u.find('"'); q != std::string::npos; q = u.find('"', q + 1)) {
            const size_t e = u.find('"', q + 1);
            if (e == std::string::npos) break;
            v.push_back(u.substr(q + 1, e - q - 1));
            q = e;
        }
        return v;
    };
    const std::vector<std::string> nochain = quoted(nt), ika = quoted(lt);
    CHECK(nochain.size() >= 1);
    for (const std::string& k : nochain) {
        bool in = false;
        for (const std::string& i : ika) in = in || i == k;
        if (!in) fprintf(stderr, "    nochain %s is not IKA-listed\n", k.c_str());
        CHECK(in);
    }
    /* the CIK-X file list in CMakeLists.txt: the words between "foreach(f" and ")" of the R4D_IKA_CHAIN_X block */
    std::vector<std::string> cfiles;
    {
        const size_t o = cm.find("R4D_IKA AND R4D_IKA_CHAIN AND R4D_IKA_CHAIN_X");
        const size_t f = o == std::string::npos ? o : cm.find("foreach(f", o);
        const size_t e = f == std::string::npos ? f : cm.find(')', f);
        CHECK(e != std::string::npos);
        if (e != std::string::npos) {
            std::string w;
            for (size_t i = f + 9; i <= e; ++i) {
                if (i < e && !std::isspace((unsigned char)cm[i])) { w += cm[i]; continue; }
                if (!w.empty()) cfiles.push_back(w);
                w.clear();
            }
        }
    }
    CHECK(!cfiles.empty());
    std::vector<std::string> xdefs;
    int files_x = 0;
    if (DIR* d = opendir(root.c_str())) {
        while (dirent* de = readdir(d)) {
            const std::string f = de->d_name;
            const bool src = (f.size() > 4 && f.compare(f.size() - 4, 4, ".hip") == 0) ||
                             (f.size() > 2 && f.compare(f.size() - 2, 2, ".h") == 0);
            if (!src) continue;
            std::string st;
            if (!slurp(root + "/" + f, &st)) continue;
            const std::string t = ika_strip_comments(st);
            int here = 0;
            for (auto& x : ika_kernel_defs(t, "R4D_IKA_ENTRY_X(")) if (x.second) { xdefs.push_back(x.first); ++here; }
            if (!here) continue;
            ++files_x;
            const bool inc = t.find("#include \"r4d_ika_x.h\"") != std::string::npos;
            bool listed = false;
            for (const std::string& c : cfiles) listed = listed || c == f;
            if (!inc || !listed) fprintf(stderr, "    %s holds R4D_IKA_ENTRY_X(): includes r4d_ika_x.h %d, in the CIK-X file list %d\n", f.c_str(), inc, listed);
            CHECK(inc);
            CHECK(listed);
        }
        closedir(d);
    }
    for (const std::string& k : nochain) {
        int found = 0;
        for (const std::string& x : xdefs) found += x == k ? 1 : 0;
        if (found == 0) fprintf(stderr, "    nochain %s: no definition with R4D_IKA_ENTRY_X()\n", k.c_str());
        CHECK(found > 0);
    }
    for (const std::string& x : xdefs) {
        bool in = false;
        for (const std::string& k : nochain) in = in || k == x;
        if (!in) fprintf(stderr, "    %s holds R4D_IKA_ENTRY_X() but is not in r4d_ika_nochain.inc\n", x.c_str());
        CHECK(in);
    }
    fprintf(stderr, "    %zu nochain names, %zu definitions with R4D_IKA_ENTRY_X() in %d files, %zu files in the CIK-X list\n",
            nochain.size(), xdefs.size(), files_x, cfiles.size());
}

/* tp8 loop W37 (DECODE round 68): the DRAFTER's lever CKO (round 105; the pair's lq235-b7 DEFECT -- lever CIK not exact, not
 * repeatable) on the host. rad::aql::play_order / play_advance are PlayRun::put's ordering decision (core/device/aql.cpp calls them).
 * A tape is played through them into a small packet-processor model: packets launch in queue order, a barrier-bit packet after
 * everything before it has completed, a chained body after the counter (the adds of the completed chained packets) reaches its
 * target; each body runs a random time. The recording's proof (Ctx::haz_mark) is the requirement: a recorded-ordered record needs
 * every record before it complete when its body starts, an overlap record every record before the last recorded-ordered one.
 * The decision before CKO (pre_cko below, a copy of 37331ee7's rules) is the negative control: it must break the requirement on
 * the tape the DRAFTER named and on random tapes; CKO must never. Also: CKO's rules on the named tape one by one, its acquire
 * rule (b), and with CIK off (aql_cik 0) every packet = the decision before CKO. */
namespace w37 {
using rad::aql::PlayKnobs;
using rad::aql::PlayOut;
using rad::aql::PlayQ;
using rad::aql::PlayRec;
PlayOut pre_cko(const PlayQ& q, const PlayRec& r, const PlayKnobs& k) {
    PlayOut o;
    if (r.chain_ok) {
        o.chain = true;
        if (r.lanes && r.overlap && !r.foreign && !r.done) o.chain = false;
        if (r.lanes && !k.cik_live) o.chain = false;
    }
    o.ordered = r.foreign || !r.overlap || r.done;
    if (o.chain && q.prev_chained && !q.plain_inflight && !r.foreign && !r.done) o.ordered = false;
    if (o.chain && !o.ordered && k.crd && q.chain_run >= k.crd) o.ordered = true;
    if (o.chain && !o.ordered && k.crb && q.chain_run_blocks + r.blocks > k.crb) o.ordered = true;
    o.target = (o.ordered && k.cik_on) ? 0 : q.chain_issued;
    return o;
}
void pre_advance(PlayQ& q, const PlayRec& r, const PlayOut& o, const PlayKnobs& k) {
    if (o.chain) q.chain_issued += r.adds;
    q.prev_chained = o.chain;
    q.plain_inflight = o.ordered ? !o.chain : q.plain_inflight || !o.chain;
    q.chain_run = o.ordered ? 0 : q.chain_run + 1;
    q.chain_run_blocks = o.ordered ? 0 : q.chain_run_blocks + (k.crb ? r.blocks : 0);
}
struct Played { PlayOut o; };
/* Plays `tape` (one queue, from a fresh state) and returns how many records start a body before a record the recording needs
 * complete; `dur` = each record's body time. `cko` picks the decision. Deadlocks (a target the counter never reaches) count too. */
int violations(const std::vector<PlayRec>& tape, const std::vector<double>& dur, const PlayKnobs& k, bool cko,
               std::vector<PlayOut>* outs = nullptr) {
    PlayQ q;
    const size_t n = tape.size();
    std::vector<double> launch(n), start(n), done(n);
    std::vector<PlayOut> o(n);
    int bad = 0;
    size_t last_ord = 0;   /* the last recorded-ordered record (its index; 0 = the tape's start) */
    for (size_t i = 0; i < n; ++i) {
        o[i] = cko ? rad::aql::play_order(q, tape[i], k) : pre_cko(q, tape[i], k);
        double l = i ? launch[i - 1] : 0.0;
        if (o[i].ordered) for (size_t j = 0; j < i; ++j) l = std::max(l, done[j]);
        launch[i] = l;
        double b = l;
        if (o[i].chain && o[i].target > 0) {   /* the counter reaches the target: the adds of completed chained packets before it */
            std::vector<std::pair<double, uint64_t>> c;
            for (size_t j = 0; j < i; ++j) if (o[j].chain) c.push_back({ done[j], tape[j].adds });
            std::sort(c.begin(), c.end());
            uint64_t sum = 0;
            double at = -1.0;
            for (const auto& x : c) { sum += x.second; if (sum >= o[i].target) { at = x.first; break; } }
            if (at < 0) { ++bad; at = 1e30; }   /* never reached: a hang */
            b = std::max(b, at);
        }
        start[i] = b;
        done[i] = b + dur[i];
        const size_t need = tape[i].overlap ? last_ord : i;   /* records [0, need) must be complete at its body's start */
        for (size_t j = 0; j < need; ++j)
            if (done[j] > start[i]) { ++bad; break; }
        if (!tape[i].overlap) last_ord = i;
        if (cko) rad::aql::play_advance(q, tape[i], o[i], k);
        else pre_advance(q, tape[i], o[i], k);
    }
    if (outs) *outs = o;
    return bad;
}
PlayRec rec(bool chain_ok, bool lanes, bool overlap, uint64_t adds) {
    PlayRec r;
    r.chain_ok = chain_ok;
    r.lanes = lanes;
    r.overlap = overlap;
    r.adds = adds;
    r.blocks = adds;
    return r;
}
}  // namespace w37

TEST(w37_cko_an_overlap_record_behind_a_chained_record_that_went_ahead_waits_for_every_lane_before_it) {
    using namespace w37;
    PlayKnobs k;
    k.cik_live = true;
    k.cik_on = true;
    /* The DRAFTER's tape: A chained (recorded ordered, the first: barrier bit), B chained (recorded ordered, behind a chained one:
     * goes out unordered, waits in-kernel for A), O an overlap CIK record (proved independent of B only), A runs long. */
    const std::vector<PlayRec> tape = { rec(true, true, false, 100), rec(true, true, false, 50), rec(true, true, true, 20) };
    const std::vector<double> dur = { 100.0, 1.0, 1.0 };
    std::vector<PlayOut> o, p;
    CHECK_EQ(violations(tape, dur, k, true, &o), 0);
    CHECK_EQ(violations(tape, dur, k, false, &p), 1);   /* before CKO: O starts while A runs (the lq235-b7 class) */
    CHECK(o[0].chain && o[0].ordered && o[0].target == 0);
    CHECK(o[1].chain && !o[1].ordered && o[1].target == 100);
    CHECK(o[2].chain && !o[2].ordered && o[2].ahead_chain && o[2].target == 100);   /* chained to the counter before B */
    CHECK(!p[2].chain && !p[2].ordered);                                           /* before: unchained, unordered, no wait */
    /* (a) one that cannot wait in-kernel (plain, or a CIK record at aql_cik 0) keeps its barrier bit behind B */
    const std::vector<PlayRec> plain = { rec(true, true, false, 100), rec(true, true, false, 50), rec(false, false, true, 0) };
    CHECK_EQ(violations(plain, dur, k, true, &o), 0);
    CHECK_EQ(violations(plain, dur, k, false, &p), 1);
    CHECK(o[2].ordered && o[2].cko_order && !o[2].chain);
    CHECK(!p[2].ordered);
    /* a barrier-bit packet ends it: behind an ordered plain record the next overlap CIK record plays as before CKO */
    const std::vector<PlayRec> ends = { rec(true, true, false, 100), rec(true, true, false, 50), rec(false, false, false, 0),
                                        rec(true, true, true, 20) };
    const std::vector<double> d4 = { 100.0, 1.0, 1.0, 1.0 };
    CHECK_EQ(violations(ends, d4, k, true, &o), 0);
    CHECK(!o[3].chain && !o[3].ordered && !o[3].ahead_chain);
    /* (b) the first barrier-bit packet behind a record that went ahead keeps a dropped acquire; not without one, not when none was
     * dropped, and RADIANCE_AQL_ACQ=none (the unsafe experiment) stays as asked */
    CHECK(rad::aql::play_keep_acquire(true, true, true, false));
    CHECK(!rad::aql::play_keep_acquire(true, false, true, false));
    CHECK(!rad::aql::play_keep_acquire(false, true, true, false));
    CHECK(!rad::aql::play_keep_acquire(true, true, false, false));
    CHECK(!rad::aql::play_keep_acquire(true, true, true, true));
}

TEST(ckw_aql_cik_n_plays_a_cik_record_wider_than_n_lanes_as_the_ika_kernel_it_also_is) {
    using namespace w37;
    PlayKnobs k;
    k.cik_live = true;
    k.cik_on = true;
    /* lever CKW (DRAFTER round 108): fn4 aql_cik 8192 = cik_max 8192. A (narrow, chained, the first: barrier bit), W (wide CIK
     * record, 65,536 lanes: plays unchained = ordered, as an IKA kernel), B (narrow, behind W: the first of a new run, target 0). */
    k.cik_max = 8192;
    const std::vector<PlayRec> tape = { rec(true, true, false, 4096), rec(true, true, false, 65536), rec(true, true, false, 64),
                                        rec(true, true, false, 64) };
    const std::vector<double> dur = { 5.0, 20.0, 1.0, 1.0 };
    std::vector<PlayOut> o;
    CHECK_EQ(violations(tape, dur, k, true, &o), 0);
    CHECK(o[0].chain && o[0].ordered && o[0].target == 0);
    CHECK(!o[1].chain && o[1].ordered);
    CHECK(o[2].chain && o[2].ordered && o[2].target == 0);
    CHECK(o[3].chain && !o[3].ordered);
    /* no bound (aql_cik 1): W chains behind A */
    k.cik_max = UINT64_MAX;
    CHECK_EQ(violations(tape, dur, k, true, &o), 0);
    CHECK(o[1].chain && !o[1].ordered);
    /* a bound at W's width keeps it chained (at most N) */
    k.cik_max = 65536;
    CHECK_EQ(violations(tape, dur, k, true, &o), 0);
    CHECK(o[1].chain && !o[1].ordered);
}

/* tp8 loop W39 (DECODE round 69, review of the DRAFTER's lever CKW): the width bound on CKO's random tapes. With fn4 aql_cik N (cik_max N)
 * a mix of chained narrow CIK records and unchained wide ones (and plain / named chained records, overlaps, completion signals, CRD /
 * CRB) must keep the recording's proof (0 violations, 0 hangs); a bound at or above every record's width = aql_cik 1, packet for
 * packet; the bound must change decisions on some tapes. Mutant: a record the bound plays unchained still counted in the queue's
 * chain_issued (its kernel adds nothing with its record off) -> later targets the counter never reaches: hangs. */
TEST(w39_ckw_random_tapes_keep_the_recordings_proof_and_a_bound_over_every_width_plays_aql_cik_1s_packets) {
    using namespace w37;
    uint64_t x = 0xD1B54A32D192ED03ull;
    auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    int bad = 0, tapes = 0, changed = 0, unchained_by_bound = 0, same_max = 0, bad_mut = 0;
    for (int t = 0; t < 4000; ++t) {
        const int n = 4 + (int)(rnd() % 28);
        std::vector<PlayRec> tape;
        std::vector<double> dur;
        uint64_t widest = 0;
        for (int i = 0; i < n; ++i) {
            const uint64_t c = rnd() % 10;   /* 0-5 a CIK record, 6-7 a plain kernel, 8-9 a named chained form (lanes off) */
            const uint64_t w = (rnd() % 4 == 0) ? 1 + rnd() % 65536 : 1 + rnd() % 64;   /* lanes: mostly narrow, some wide */
            PlayRec r = rec(c < 6 || c >= 8, c < 6, (rnd() % 3) != 0 && i > 0, w);
            r.done = (rnd() % 23) == 0;
            if (r.lanes) widest = std::max(widest, w);
            tape.push_back(r);
            dur.push_back((double)(1 + rnd() % 100));
        }
        PlayKnobs k1;
        k1.cik_live = true;
        k1.cik_on = true;
        k1.crd = (t % 5 == 0) ? 2 : 0;
        k1.crb = (t % 7 == 0) ? 64 : 0;
        PlayKnobs kn = k1;
        kn.cik_max = 2 + rnd() % 128;   /* aql_cik N, N >= 2 */
        std::vector<PlayOut> o1, on;
        bad += violations(tape, dur, kn, true, &on);
        (void)violations(tape, dur, k1, true, &o1);
        bool diff = false;
        for (size_t i = 0; i < on.size(); ++i) {
            diff = diff || on[i].chain != o1[i].chain || on[i].ordered != o1[i].ordered || on[i].target != o1[i].target;
            unchained_by_bound += tape[i].lanes && o1[i].chain && !on[i].chain;
        }
        changed += diff;
        /* a bound at the tape's widest CIK record = aql_cik 1's packets */
        PlayKnobs kw = k1;
        kw.cik_max = std::max<uint64_t>(2, widest);
        std::vector<PlayOut> ow;
        bad += violations(tape, dur, kw, true, &ow);
        bool same = true;
        for (size_t i = 0; i < ow.size(); ++i)
            same = same && ow[i].chain == o1[i].chain && ow[i].ordered == o1[i].ordered && ow[i].target == o1[i].target;
        same_max += same;
        /* mutant: the bound's unchained records counted in chain_issued */
        {
            PlayQ q;
            std::vector<double> launch(tape.size()), done(tape.size());
            std::vector<PlayOut> om(tape.size());
            for (size_t i = 0; i < tape.size(); ++i) {
                om[i] = rad::aql::play_order(q, tape[i], kn);
                double l = i ? launch[i - 1] : 0.0;
                if (om[i].ordered) for (size_t j = 0; j < i; ++j) l = std::max(l, done[j]);
                launch[i] = l;
                double b = l;
                if (om[i].chain && om[i].target > 0) {
                    std::vector<std::pair<double, uint64_t>> c;
                    for (size_t j = 0; j < i; ++j) if (om[j].chain) c.push_back({ done[j], tape[j].adds });
                    std::sort(c.begin(), c.end());
                    uint64_t sum = 0;
                    double at = -1.0;
                    for (const auto& y : c) { sum += y.second; if (sum >= om[i].target) { at = y.first; break; } }
                    if (at < 0) { ++bad_mut; at = 1e30; }
                    b = std::max(b, at);
                }
                done[i] = b + dur[i];
                PlayOut adv = om[i];
                const bool cut = tape[i].chain_ok && tape[i].lanes && tape[i].adds > kn.cik_max;
                rad::aql::play_advance(q, tape[i], adv, kn);
                if (cut) q.chain_issued += tape[i].adds;   /* the mutant's count */
            }
        }
        ++tapes;
    }
    fprintf(stderr, "    %d random tapes under aql_cik N (N 2..129): %d violations / hangs; the bound changed the packets of %d tapes "
                    "(%d CIK records unchained by it); a bound at the widest record = aql_cik 1 in %d / %d; mutant (unchained records "
                    "counted) %d hangs\n", tapes, bad, changed, unchained_by_bound, same_max, tapes, bad_mut);
    CHECK_EQ(bad, 0);
    CHECK(changed > 0);
    CHECK(unchained_by_bound > 0);
    CHECK_EQ(same_max, tapes);
    CHECK(bad_mut > 0);
}

TEST(w37_cko_random_tapes_keep_the_recordings_proof_and_cik_off_plays_the_packets_of_before) {
    using namespace w37;
    uint64_t x = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    int bad_cko = 0, bad_pre = 0, tapes = 0, ahead_chained = 0, kept = 0, same_off = 0, off_n = 0;
    for (int t = 0; t < 4000; ++t) {
        const int n = 4 + (int)(rnd() % 28);
        std::vector<PlayRec> tape;
        std::vector<double> dur;
        for (int i = 0; i < n; ++i) {
            const uint64_t c = rnd() % 10;   /* 0-5 a CIK record, 6-7 a plain kernel, 8-9 a named chained form (lanes off) */
            PlayRec r = rec(c < 6 || c >= 8, c < 6, (rnd() % 3) != 0 && i > 0, 1 + rnd() % 64);
            r.done = (rnd() % 23) == 0;
            tape.push_back(r);
            dur.push_back((double)(1 + rnd() % 100));
        }
        PlayKnobs k;
        k.cik_live = true;
        k.cik_on = true;
        k.crd = (t % 5 == 0) ? 2 : 0;
        k.crb = (t % 7 == 0) ? 64 : 0;
        std::vector<PlayOut> o;
        bad_cko += violations(tape, dur, k, true, &o);
        bad_pre += violations(tape, dur, k, false);
        for (const PlayOut& y : o) { ahead_chained += y.ahead_chain; kept += y.cko_order; }
        ++tapes;
        /* aql_cik 0, the DeepSeek line (no named chained form chains: 'chained launches: off'): the decision before CKO, packet for
         * packet (CKO's own claim: no record goes ahead) */
        PlayKnobs off = k;
        off.cik_live = false;
        std::vector<PlayRec> cik_only;
        for (PlayRec r : tape) { if (r.chain_ok && !r.lanes) r.chain_ok = false; cik_only.push_back(r); }
        std::vector<PlayOut> a, b;
        (void)violations(cik_only, dur, off, true, &a);
        (void)violations(cik_only, dur, off, false, &b);
        bool same = true;
        for (size_t i = 0; i < a.size(); ++i)
            same = same && a[i].chain == b[i].chain && a[i].ordered == b[i].ordered && a[i].target == b[i].target;
        same_off += same;
        ++off_n;
    }
    fprintf(stderr, "    %d random tapes: CKO %d violations, the decision before CKO %d (negative control); %d overlap records chained to "
                    "the ahead base, %d kept their bit; aql_cik 0: %d / %d tapes = the packets before CKO\n",
            tapes, bad_cko, bad_pre, ahead_chained, kept, same_off, off_n);
    CHECK_EQ(bad_cko, 0);
    CHECK(bad_pre > 0);
    CHECK(ahead_chained > 0);
    CHECK(kept > 0);
    CHECK_EQ(same_off, off_n);
}

/* tp8 loop D157 / D158 (DECODE round 127, RADIANCE_FAULT_MARKS): a fault report names the pass its packet in flight belongs to --
 * the newest mark of that queue at or before the packet -- whatever the other queues marked meanwhile, after the ring wrapped,
 * at a packet older than every kept mark and at a queue with no marks; and the backend call is a no-op where it is null. */
TEST(fault_marks_name_the_pass_of_the_faulting_packet_per_queue_across_a_wrapped_ring) {
    using rad::FaultMarks;
    static FaultMarks fm;   /* ~1 MB: not on the stack */
    int qa = 0, qb = 0, qc = 0;
    const void* A = &qa; const void* B = &qb; const void* C = &qc;
    /* two queues marked in turn: A's passes start at packets 100, 160, 220, ... (60 a pass), B's at 7, 17, 27, ... */
    const int n = FaultMarks::kCap + 700;   /* wraps: the oldest 700 marks are gone */
    for (int i = 0; i < n; ++i) {
        char t[64];
        std::snprintf(t, sizeof t, "A pass %d", i);
        fm.add(A, 100 + 60 * (uint64_t)i, 1000 + (uint64_t)i, t);
        std::snprintf(t, sizeof t, "B pass %d", i);
        fm.add(B, 7 + 10 * (uint64_t)i, 1000 + (uint64_t)i, t);
    }
    CHECK_EQ(fm.marked(), (uint64_t)(2 * n));
    /* A packet inside A's pass k = n - 5: packets [100 + 60k, 100 + 60(k + 1)) */
    const int k = n - 5;
    auto in_pass = [&](const std::vector<std::string>& v) -> std::string {
        for (const std::string& l : v)
            if (l.find("IN THIS PASS") != std::string::npos) return l;
        return std::string();
    };
    auto next_pass = [&](const std::vector<std::string>& v) -> std::string {
        for (const std::string& l : v)
            if (l.find("next pass") != std::string::npos) return l;
        return std::string();
    };
    for (uint64_t off : { (uint64_t)0, (uint64_t)1, (uint64_t)59 }) {
        const std::vector<std::string> v = fm.around(A, 100 + 60 * (uint64_t)k + off, 2000000, 3);
        char want[32], nxt[32];
        std::snprintf(want, sizeof want, "A pass %d", k);
        std::snprintf(nxt, sizeof nxt, "A pass %d", k + 1);
        CHECK(in_pass(v).find(want) != std::string::npos);
        CHECK(next_pass(v).find(nxt) != std::string::npos);
        CHECK_EQ(v.size(), (size_t)4);   /* two before it, it, the next */
        for (const std::string& l : v) CHECK(l.find("B pass") == std::string::npos);
    }
    /* the newest pass: no next */
    {
        const std::vector<std::string> v = fm.around(A, 100 + 60 * (uint64_t)(n - 1) + 3, 2000000, 3);
        CHECK(in_pass(v).find("A pass " + std::to_string(n - 1)) != std::string::npos);
        CHECK(next_pass(v).empty());
    }
    /* B at its own positions */
    {
        const std::vector<std::string> v = fm.around(B, 7 + 10 * (uint64_t)(n - 2) + 4, 2000000, 1);
        CHECK(in_pass(v).find("B pass " + std::to_string(n - 2)) != std::string::npos);
        CHECK(next_pass(v).find("B pass " + std::to_string(n - 1)) != std::string::npos);
        CHECK_EQ(v.size(), (size_t)2);
    }
    /* a packet older than every mark kept: said so, and the first kept mark named as the next */
    {
        const std::vector<std::string> v = fm.around(A, 150, 2000000, 3);
        CHECK(!v.empty() && v[0].find("older than every mark") != std::string::npos);
        CHECK(in_pass(v).empty());
        CHECK(!next_pass(v).empty());
    }
    /* a queue nothing marked */
    CHECK(fm.around(C, 5, 2000000, 3).empty());
    /* a text past the slot is cut, not overflowed */
    {
        std::string big(3 * FaultMarks::kText, 'x');
        fm.add(C, 9, 1, big.c_str());
        const std::vector<std::string> v = fm.around(C, 9, 2, 3);
        CHECK_EQ(v.size(), (size_t)1);
        CHECK(v[0].find(std::string(FaultMarks::kText - 1, 'x')) != std::string::npos);
        CHECK(v[0].find(std::string(FaultMarks::kText, 'x')) == std::string::npos);
    }
    /* the host backend has no fault_mark: the engine's call is a no-op */
    Stream st;
    rad::dev_fault_mark(st.s, "a mark on the host backend");
    CHECK(true);
}

/* tp8 loop D197 (DECODE round 143, lever XOD's core side): RADIANCE_XO_DEV takes 1 (on) and unset / "" / "0" (off); any other text
 * is off and named, so a typo never turns the library staging on. The lookup finds r4d_mxf_xod_bind only in a loaded library
 * (dl_iterate_phdr + RTLD_NOLOAD handles, as fn4's hooks): this host test binary loads none, so it is null and XO keeps its serve
 * thread -- the fallback the engine takes on a library without lever XOD. On cards the bind prints libr4d's 'card N bound' line and
 * the core's 'lever XOD (RADIANCE_XO_DEV=1 ...)' line a rank. */
TEST(d197_xo_dev_takes_only_one_and_finds_no_bind_without_a_library_that_exports_it) {
    bool bad = true;
    CHECK(!rad::xo_dev_parse(nullptr, &bad)); CHECK(!bad);
    CHECK(!rad::xo_dev_parse("", &bad));      CHECK(!bad);
    CHECK(!rad::xo_dev_parse("0", &bad));     CHECK(!bad);
    CHECK(rad::xo_dev_parse("1", &bad));      CHECK(!bad);
    for (const char* t : { "2", "01", "10", "on", "yes", "1 ", " 1", "-1", "true" }) {
        CHECK(!rad::xo_dev_parse(t, &bad));
        CHECK(bad);
    }
    std::string where = "unset";
    CHECK(rad::xod_bind_find(&where) == nullptr);
    CHECK_EQ(where, std::string("unset"));
}

/* tp8 loop D158 (DECODE round 127, fn4 pp_xo_skip bit 4): XO's cut of a unit's copy into its gate_up and down jobs (rad::xo_cut, the
 * arithmetic xo_begin runs). Today (align 0) the gate_up job ends at the down codes' start; at R4D_MXF_D3=2 PAD4K=0 (the even class,
 * stride 5,066,752: gate_up codes 0, gate_up d +3,276,800 .. +3,363,840, down codes +3,363,840, down d +5,002,240) that is the end of
 * the gate_up d. With kXoCutAlign the job ends at the next 64 KiB above it, every byte still in exactly one job and the two jobs
 * covering [0, stride); a unit with no down entries, a down region first, or a rounded cut at the stride goes whole. */
TEST(xo_cut_moves_the_gate_up_jobs_end_to_the_next_64_kib_above_the_down_codes_and_keeps_the_slot_covered) {
    bool sp = false;
    const uint64_t st2 = 5066752, gu1 = 3276800, dn2 = 3363840, dnd = 5002240;
    CHECK_EQ(rad::xo_cut(true, true, gu1, dn2, st2, 0, &sp), dn2);
    CHECK(sp);
    const uint64_t c = rad::xo_cut(true, true, gu1, dn2, st2, rad::kXoCutAlign, &sp);
    CHECK(sp);
    CHECK_EQ(c, (uint64_t)3407872);            /* 52 x 64 KiB: 44,032 B of the down codes go with the gate_up job */
    CHECK(c > dn2 && c - dn2 < rad::kXoCutAlign && c % rad::kXoCutAlign == 0 && c < dnd);
    /* PAD4K=1 (gate_up d 90,112 B: down codes at +3,366,912) and the odd class (stride 4,063,232, down codes at 2,703,360 here) */
    CHECK_EQ(rad::xo_cut(true, true, gu1, 3366912, st2, rad::kXoCutAlign, &sp), (uint64_t)3407872);
    CHECK(sp);
    CHECK_EQ(rad::xo_cut(true, true, 2621440, 2703360, 4063232, rad::kXoCutAlign, &sp), (uint64_t)2752512);
    CHECK(sp);
    /* already on the grain: unchanged */
    CHECK_EQ(rad::xo_cut(true, true, 1000, 65536 * 7, st2, rad::kXoCutAlign, &sp), (uint64_t)(65536 * 7));
    CHECK(sp);
    /* the rounded cut at / past the stride: one job of the whole slot */
    CHECK_EQ(rad::xo_cut(true, true, 1000, st2 - 100, st2, rad::kXoCutAlign, &sp), st2);
    CHECK(!sp);
    CHECK_EQ(rad::xo_cut(true, true, 1000, st2 - 100, st2, 0, &sp), st2 - 100);
    CHECK(sp);
    /* no down entries, the down region first, an empty gate_up region: whole, with or without the rounding */
    for (uint64_t al : { (uint64_t)0, rad::kXoCutAlign }) {
        CHECK_EQ(rad::xo_cut(true, false, gu1, dn2, st2, al, &sp), st2);
        CHECK(!sp);
        CHECK_EQ(rad::xo_cut(true, true, dn2, gu1, st2, al, &sp), st2);
        CHECK(!sp);
        CHECK_EQ(rad::xo_cut(true, true, 0, 0, st2, al, &sp), st2);
        CHECK(!sp);
    }
    /* coverage: every byte of [0, st) in exactly one of [0, cut) and [cut, st) for random layouts, both modes; the gate_up parts
     * (< dn_lo) always in the first job */
    uint64_t x = 0x9e3779b97f4a7c15ull;
    int split_n = 0, whole_n = 0;
    for (int i = 0; i < 20000; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        const uint64_t stv = 4096 * (1 + x % 2048);
        const uint64_t a = x % stv, b = (x >> 20) % stv;
        const uint64_t gu = a < b ? a : b, dn = a < b ? b : a;
        for (uint64_t al : { (uint64_t)0, rad::kXoCutAlign }) {
            const uint64_t ct = rad::xo_cut(true, true, gu, dn, stv, al, &sp);
            CHECK(ct <= stv);
            if (sp) { CHECK(ct >= dn && ct > gu); ++split_n; }
            else { CHECK_EQ(ct, stv); ++whole_n; }
        }
    }
    CHECK(split_n > 0 && whole_n > 0);
}

/* Lever COU (tp8 loop D165): a module's key is FNV-1a 64 of its code object's bytes cut to 48 bits -- the same bytes give the
 * same key in every process (so a list read from one start's log names the same modules at the next), one byte changed gives
 * another; RADIANCE_AQL_PRELOAD_SKIP's text gives its keys in order, each once, and names the words that are not keys. */
TEST(cou_a_code_objects_key_is_its_bytes_hash_and_the_skip_list_parses_hex_keys_once) {
    using rad::aql::code_key;
    using rad::aql::preload_skip_keys;
    std::vector<unsigned char> co(4096);
    for (size_t i = 0; i < co.size(); ++i) co[i] = (unsigned char)(i * 131u + 7u);
    const uint64_t k0 = code_key(co.data(), co.size());
    CHECK_EQ(k0, code_key(co.data(), co.size()));
    CHECK(k0 <= 0xffffffffffffull);
    CHECK_EQ(code_key(nullptr, 0), 1469598103934665603ull & 0xffffffffffffull);   /* FNV's offset basis, cut */
    co[2048] ^= 1;
    CHECK(code_key(co.data(), co.size()) != k0);
    co[2048] ^= 1;
    CHECK_EQ(code_key(co.data(), co.size()), k0);
    CHECK(code_key(co.data(), co.size() - 1) != k0);
    /* 48 bits printed as 12 hex digits come back as the same key */
    char hex[32];
    std::snprintf(hex, sizeof hex, "%012llx", (unsigned long long)k0);
    std::string bad;
    std::vector<uint64_t> ks = preload_skip_keys(hex, &bad);
    CHECK_EQ(ks.size(), (size_t)1);
    CHECK_EQ(ks[0], k0);
    CHECK(bad.empty());
    /* separators, 0x, case, comments, a duplicate, words that are not keys */
    ks = preload_skip_keys("0xABC,def 123\n# 777 is a comment\n\tdef, bad_word,1234567890abc,  ff#tail\r\n0x", &bad);
    CHECK_EQ(ks.size(), (size_t)4);
    CHECK_EQ(ks[0], (uint64_t)0xabc);
    CHECK_EQ(ks[1], (uint64_t)0xdef);
    CHECK_EQ(ks[2], (uint64_t)0x123);
    CHECK_EQ(ks[3], (uint64_t)0xff);
    CHECK(bad.find("bad_word") != std::string::npos);
    CHECK(bad.find("1234567890abc") != std::string::npos);   /* 13 digits: more than a key holds */
    CHECK(bad.find("0x") != std::string::npos);              /* a bare 0x is no key */
    CHECK(bad.find("777") == std::string::npos);
    ks = preload_skip_keys("", &bad);
    CHECK(ks.empty());
    CHECK(bad.empty());
    ks = preload_skip_keys(" , ,\n", &bad);
    CHECK(ks.empty());
    CHECK(bad.empty());
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
    /* without the AQL backend there is nothing to count: the engine then says so once and prints no COU lines */
    if (std::strcmp(rad::device_backend_name(), "aql") != 0) {
        rad::AqlCodeUse u;
        std::vector<rad::AqlModuleRef> nv;
        nv.push_back(rad::AqlModuleRef{});
        CHECK_EQ(rad::aql_code_use(0, &u, &nv), RAD_E_UNSUPPORTED);
        CHECK(nv.empty());
        CHECK_EQ(u.loaded, 0);
    }
#endif
}

/* tp8 loop D195 (DECODE round 142): the scratch ROCr keeps on a queue for a dispatch's private segment (per-thread bytes x scratch
 * slots a CU x 64 lanes x SIMDs / SIMDs a CU) against HSA_SCRATCH_SINGLE_LIMIT as ROCr parses it (unset = 140 MiB, the reserve it
 * makes on a card's first queue). Held to the served modules' largest private segments (FINDINGS DECODE NOTE 02:48: the follower's
 * gg_wk3_kernel 740 B, the leader's xm_seq_kernel 1,696 B) at a 64-CU geometry (ASSUMED: 32 slots, 128 SIMDs, 2 a CU). */
TEST(d195_rocr_keeps_per_thread_x_slots_x_64_x_cus_and_the_limit_parses_as_rocr_reads_it) {
    using rad::aql::rocr_small_scratch;
    using rad::aql::rocr_scratch_single_limit;
    CHECK_EQ(rocr_scratch_single_limit(nullptr), 140ull << 20);
    CHECK_EQ(rocr_scratch_single_limit("0"), 0ull);
    CHECK_EQ(rocr_scratch_single_limit(""), 0ull);
    CHECK_EQ(rocr_scratch_single_limit("104857600"), 104857600ull);
    CHECK_EQ(rocr_small_scratch(0, 32, 128, 2), 0ull);
    CHECK_EQ(rocr_small_scratch(80, 32, 128, 2), 80ull * 32 * 64 * 64);
    CHECK_EQ(rocr_small_scratch(740, 32, 0, 0), 0ull);   /* no topology read: no estimate */
    const uint64_t fol = rocr_small_scratch(740, 32, 128, 2), lead = rocr_small_scratch(1696, 32, 128, 2);
    CHECK_EQ(fol, 96993280ull);                     /* 92.5 MiB: kept under the default limit */
    CHECK(fol < rocr_scratch_single_limit(nullptr));
    CHECK(fol < rocr_scratch_single_limit("104857600"));
    CHECK(fol > rocr_scratch_single_limit("0"));     /* with 0 every scratch dispatch is use-once */
    CHECK_EQ(lead, 222298112ull);                   /* 212 MiB: use-once already at the default */
    CHECK(lead > rocr_scratch_single_limit(nullptr));
}


/* tp8 loop D200 (DECODE round 144, lever CWR): the backend-free part of moving a queue's context save area to host memory -- the
 * switch, the /proc/self/maps parse (only plain private rw anonymous mappings, joined), the ranges a call mapped (the interval
 * difference: a new mapping, one merged onto an older one, one inside a reused gap) and the size / alignment rule; the save area's
 * size as the thunk computes it for an R9700 (gfx1201: 64 CUs, 64 KiB LDS, 0x60000 VGPR a CU) = 30,765,056 B. Mutants: a range of
 * the wrong size, an unaligned one, a named / file / non-rw mapping, an old range that grew (only the growth is new). */
TEST(d200_cwr_maps_parse_diff_and_size_rule_pick_only_the_new_2mib_aligned_save_area) {
    using rad::cwr::Range;
    bool bad = true;
    CHECK(!rad::cwr::env_parse(nullptr, &bad)); CHECK(!bad);
    CHECK(!rad::cwr::env_parse("", &bad));      CHECK(!bad);
    CHECK(!rad::cwr::env_parse("0", &bad));     CHECK(!bad);
    CHECK(rad::cwr::env_parse("1", &bad));      CHECK(!bad);
    for (const char* t : { "2", "01", "10", "on", "yes", "1 ", " 1", "-1", "true" }) {
        CHECK(!rad::cwr::env_parse(t, &bad));
        CHECK(bad);
    }
    CHECK_EQ(rad::cwr::expect_bytes(64, 64, 0x60000), (uint64_t)30765056);   /* 29.34 MiB: the budget's 35.3 MiB a queue less ~6 */
    CHECK_EQ(rad::cwr::expect_bytes(64, 64, 0x60000) % 4096, (uint64_t)0);
    CHECK(rad::cwr::size_ok(Range{ 0x7f0000000000ull, 0x7f0000000000ull + rad::cwr::expect_bytes(64, 64, 0x60000) }));
    const std::string before =
        "5600000000-5600021000 r-xp 00000000 103:02 1234 /opt/radiance/bin/radiance\n"
        "5600221000-5600442000 rw-p 00000000 00:00 0 [heap]\n"
        "7f0000000000-7f0000200000 rw-p 00000000 00:00 0 \n"
        "7f0000200000-7f0000400000 rw-p 00000000 00:00 0\n"          /* touches the one above: kept apart (its own VMA) */
        "7f1000000000-7f1000100000 rw-s 00000000 00:05 77 /dev/kfd\n"
        "7f2000000000-7f2000800000 ---p 00000000 00:00 0 \n"
        "7f3000000000-7f3000400000 rw-p 00000000 00:00 0 [anon:radiance]\n";
    const std::vector<Range> b = rad::cwr::anon_rw(before);
    CHECK_EQ(b.size(), (size_t)2);
    CHECK_EQ(b[0].lo, 0x7f0000000000ull);
    CHECK_EQ(b[0].hi, 0x7f0000200000ull);
    CHECK_EQ(b[1].lo, 0x7f0000200000ull);
    CHECK_EQ(b[1].hi, 0x7f0000400000ull);
    /* after the queue call: the save area (30,765,056 B at a 2 MiB grain), a 256 KiB ring inside the reserved aperture, the old
     * range grown by 1 MiB at its end (merged), a range at the wrong size (8 MiB) and one off the grain */
    const std::string after =
        "5600221000-5600442000 rw-p 00000000 00:00 0 [heap]\n"
        "7f0000000000-7f0000500000 rw-p 00000000 00:00 0 \n"
        "7f0a00000000-7f0a01d57000 rw-p 00000000 00:00 0 \n"
        "7f2000000000-7f2000040000 rw-p 00000000 00:00 0 \n"
        "7f2000040000-7f2000800000 ---p 00000000 00:00 0 \n"
        "7f4000000000-7f4000800000 rw-p 00000000 00:00 0 \n"
        "7f5000001000-7f5002001000 rw-p 00000000 00:00 0 \n"
        "7f3000000000-7f3000400000 rw-p 00000000 00:00 0 [anon:radiance]\n";
    const std::vector<Range> a = rad::cwr::anon_rw(after);
    const std::vector<Range> n = rad::cwr::added(b, a);
    CHECK_EQ(n.size(), (size_t)5);
    std::vector<Range> pick;
    for (const Range& r : n) if (rad::cwr::size_ok(r)) pick.push_back(r);
    CHECK_EQ(pick.size(), (size_t)1);
    CHECK_EQ(pick[0].lo, 0x7f0a00000000ull);
    CHECK_EQ(pick[0].bytes(), (uint64_t)0x1d57000);
    CHECK_EQ(pick[0].bytes(), rad::cwr::expect_bytes(64, 64, 0x60000));
    /* the grown old range: only its new megabyte is new */
    bool grown = false;
    for (const Range& r : n) if (r.lo == 0x7f0000400000ull && r.hi == 0x7f0000500000ull) grown = true;
    CHECK(grown);
    /* the first queue's sweep (every range): a save area touching an older anonymous VMA is still its own range */
    const std::vector<Range> sw = rad::cwr::anon_rw(
        "7f0b00000000-7f0b01d57000 rw-p 00000000 00:00 0 \n"
        "7f0b01d57000-7f0b02000000 rw-p 00000000 00:00 0 \n");
    CHECK_EQ(sw.size(), (size_t)2);
    CHECK(rad::cwr::size_ok(sw[0]));
    CHECK_EQ(sw[0].bytes(), rad::cwr::expect_bytes(64, 64, 0x60000));
    CHECK(!rad::cwr::size_ok(sw[1]));
    /* nothing new: no range */
    CHECK(rad::cwr::added(a, a).empty());
    /* a gap reused inside an old span: the reused part is not new, the rest of the new span is */
    const std::vector<Range> old2 = { Range{ 0x1000, 0x3000 }, Range{ 0x5000, 0x6000 } };
    const std::vector<Range> new2 = { Range{ 0x0, 0x7000 } };
    const std::vector<Range> d2 = rad::cwr::added(old2, new2);
    CHECK_EQ(d2.size(), (size_t)3);
    CHECK(d2[0].lo == 0x0 && d2[0].hi == 0x1000);
    CHECK(d2[1].lo == 0x3000 && d2[1].hi == 0x5000);
    CHECK(d2[2].lo == 0x6000 && d2[2].hi == 0x7000);
    /* the bounds of the size rule */
    CHECK(!rad::cwr::size_ok(Range{ 0x200000, 0x200000 + (16ull << 20) - 4096 }));
    CHECK(rad::cwr::size_ok(Range{ 0x200000, 0x200000 + (16ull << 20) }));
    CHECK(rad::cwr::size_ok(Range{ 0x200000, 0x200000 + (64ull << 20) }));
    CHECK(!rad::cwr::size_ok(Range{ 0x200000, 0x200000 + (64ull << 20) + 4096 }));
    CHECK(!rad::cwr::size_ok(Range{ 0x201000, 0x201000 + (30ull << 20) }));
}

RAD_TEST_MAIN_HOST_KARGS()
