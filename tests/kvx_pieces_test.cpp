// kvx_pieces_test.cpp (Qwen lane L2 lever KVX-T, 03.12.2026): host proof that a GATED KV stage list moves the same bytes in the same
// order as today's list. Drives core/device/xp_pieces.h's xp_copy_section (the function a_xp_list writes its copy section with) on
// random stage-shaped range lists (1..256 ranges, 1 B..24 MiB, ascending and shuffled mirror offsets) ungated (busy 0) and gated:
//   (1) ungated = today's loop verbatim (the pre-KVX-T a_xp_list copy loop, kept here as the reference): packets identical dword for dword;
//   (2) gated: every COPY preceded by exactly one POLL on the busy word (equal, mask 1, ref 0, retry forever); every piece <= 1 MiB;
//   (3) the byte maps: the COPY packets, decoded (src, dst, count + 1), expanded into one (src, dst) run list in emission order and
//       merged where contiguous, are IDENTICAL ungated vs gated (same bytes, same order);
//   (4) the control: a mutated gated builder (one piece's length short by 16 bytes, or two pieces swapped) must FAIL (3).
// Build: g++ -O2 -std=c++17 -I core tests/kvx_pieces_test.cpp -o kvx_pieces_test   (no device, no runtime)
#include "device/xp_pieces.h"
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

using rad::kvx::xp_copy_section;
struct Run { uint64_t s, d, n; };
static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// today's copy loop (core/device/aql.cpp a_xp_list before KVX-T), verbatim but into a vector
static std::vector<uint32_t> today(int n, const uint64_t* src, const uint64_t* dst, const uint64_t* bytes) {
    std::vector<uint32_t> v;
    const uint64_t kSdmaMaxCopy = 0x3fffe0; const uint32_t kSdmaCopy = 1;
    for (int i = 0; i < n; ++i)
        for (uint64_t o = 0; o < bytes[i]; o += kSdmaMaxCopy) {
            const uint64_t len = std::min(kSdmaMaxCopy, bytes[i] - o);
            const uint64_t sa = src[i] + o, da = dst[i] + o;
            const uint32_t cp[7] = { kSdmaCopy, (uint32_t)(len - 1), 0u, (uint32_t)sa, (uint32_t)(sa >> 32), (uint32_t)da, (uint32_t)(da >> 32) };
            v.insert(v.end(), cp, cp + 7);
        }
    return v;
}
static std::vector<uint32_t> section(int n, const uint64_t* src, const uint64_t* dst, const uint64_t* bytes, uint64_t busy, int mut = 0) {
    std::vector<uint32_t> v; int k = 0;
    xp_copy_section(n, src, dst, bytes, busy, [&](const uint32_t* dw, int m) {
        std::vector<uint32_t> p(dw, dw + m);
        if (mut == 1 && p[0] == rad::kvx::kXpSdmaCopy && ++k == 3 && p[1] > 16) p[1] -= 16;   // one piece short
        v.insert(v.end(), p.begin(), p.end());
        return 0; });
    if (mut == 2) {   // two COPY packets (with their POLLs) swapped
        std::vector<std::vector<uint32_t>> pk; size_t i = 0;
        while (i < v.size()) { const size_t m = (v[i] & 0xff) == rad::kvx::kXpSdmaPoll ? 13 : 7; pk.emplace_back(v.begin() + i, v.begin() + i + m); i += m; }
        if (pk.size() >= 2) std::swap(pk[0], pk[1]);
        v.clear(); for (auto& p : pk) v.insert(v.end(), p.begin(), p.end());
    }
    return v;
}
// decode: COPY packets -> runs in emission order (merged where contiguous); POLL checks
static bool decode(const std::vector<uint32_t>& v, uint64_t busy, std::vector<Run>* runs, int* polls, int* copies, uint64_t* maxpiece, bool* poll_before_each) {
    runs->clear(); *polls = 0; *copies = 0; *maxpiece = 0; *poll_before_each = true;
    size_t i = 0; bool prev_poll = false;
    while (i < v.size()) {
        const uint32_t op = v[i] & 0xff;
        if (op == rad::kvx::kXpSdmaPoll) {
            if (i + 6 > v.size()) return false;
            const uint64_t a = (uint64_t)v[i + 1] | ((uint64_t)v[i + 2] << 32);
            if (a != busy || v[i + 3] != 0u || v[i + 4] != 1u || v[i] != (rad::kvx::kXpSdmaPoll | (3u << 28) | (1u << 31))) return false;
            ++*polls; prev_poll = true; i += 6; continue;
        }
        if (op != rad::kvx::kXpSdmaCopy || i + 7 > v.size()) return false;
        if (busy && !prev_poll) *poll_before_each = false;
        prev_poll = false;
        const uint64_t n = (uint64_t)v[i + 1] + 1, s = (uint64_t)v[i + 3] | ((uint64_t)v[i + 4] << 32), d = (uint64_t)v[i + 5] | ((uint64_t)v[i + 6] << 32);
        ++*copies; *maxpiece = std::max(*maxpiece, n);
        if (!runs->empty() && runs->back().s + runs->back().n == s && runs->back().d + runs->back().n == d) runs->back().n += n;
        else runs->push_back({ s, d, n });
        i += 7;
    }
    return true;
}
static bool same(const std::vector<Run>& a, const std::vector<Run>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) if (a[i].s != b[i].s || a[i].d != b[i].d || a[i].n != b[i].n) return false;
    return true;
}
int main() {
    std::mt19937_64 rng(0x4b5654u);
    const uint64_t busy = 0x7f12345678c0ull;
    int ctl1 = 0, ctl2 = 0, cases = 0; uint64_t tot = 0;
    for (int t = 0; t < 2000; ++t) {
        const int n = 1 + (int)(rng() % (t % 10 == 0 ? 256 : 16));
        std::vector<uint64_t> src(n), dst(n), by(n);
        uint64_t off = 0x10000000ull + (rng() % 4096) * 64;
        for (int i = 0; i < n; ++i) {
            const uint64_t b = (rng() % 3 == 0) ? 1 + rng() % 4096 : (1 + rng() % 24) * (rng() % 2 ? (1u << 20) : 6656u) + (rng() % 2 ? 0 : 13);
            src[i] = 0x7e0000000000ull + off; dst[i] = 0x500000000000ull + off; by[i] = b; off += b + (rng() % 3 ? 0 : 6656 * (1 + rng() % 16));
        }
        if (t % 3 == 0) {   // the ranges handed out of ascending order (a fragmented table): the lists keep the caller's order
            std::vector<int> ix(n); for (int i = 0; i < n; ++i) ix[i] = i; std::shuffle(ix.begin(), ix.end(), rng);
            std::vector<uint64_t> s2(n), d2(n), b2(n); for (int i = 0; i < n; ++i) { s2[i] = src[ix[i]]; d2[i] = dst[ix[i]]; b2[i] = by[ix[i]]; }
            src = s2; dst = d2; by = b2;
        }
        const auto ref = today(n, src.data(), dst.data(), by.data());
        const auto ung = section(n, src.data(), dst.data(), by.data(), 0);
        CHECK(ref == ung, "case %d: the ungated section differs from today's loop (%zu vs %zu dwords)", t, ung.size(), ref.size());
        const auto gat = section(n, src.data(), dst.data(), by.data(), busy);
        std::vector<Run> ra, rb; int pa, ca, pb, cb; uint64_t ma, mb; bool ea, eb;
        CHECK(decode(ung, 0, &ra, &pa, &ca, &ma, &ea), "case %d: ungated undecodable", t);
        CHECK(decode(gat, busy, &rb, &pb, &cb, &mb, &eb), "case %d: gated undecodable", t);
        CHECK(pa == 0, "case %d: ungated has %d polls", t, pa);
        CHECK(pb == cb && eb, "case %d: gated %d polls for %d copies (one before each: %d)", t, pb, cb, (int)eb);
        CHECK(mb <= rad::kvx::kXpGatePiece && ma <= rad::kvx::kXpMaxCopy, "case %d: piece %llu / %llu over its bound", t, (unsigned long long)mb, (unsigned long long)ma);
        CHECK(same(ra, rb), "case %d: the byte maps differ (%zu vs %zu runs)", t, ra.size(), rb.size());
        uint64_t s = 0; for (auto& r : rb) s += r.n; tot += s;
        // the control: a mutated gated section must read different
        std::vector<Run> rc; int pc, cc; uint64_t mc; bool ec;
        const auto m1 = section(n, src.data(), dst.data(), by.data(), busy, 1);
        if (decode(m1, busy, &rc, &pc, &cc, &mc, &ec) && !same(ra, rc)) ++ctl1;
        const auto m2 = section(n, src.data(), dst.data(), by.data(), busy, 2);
        if (cb >= 2 && decode(m2, busy, &rc, &pc, &cc, &mc, &ec) && !same(ra, rc)) ++ctl2;
        ++cases;
    }
    /* the batch planner (the stage fill's bounded lists): a list of max+1 descriptors is TWO
     * batches, and the batch arithmetic never leaves the last batch empty */
    {
        const int64_t cap = rad::kvx::kXpCopyDwords + rad::kvx::kXpListSlack;   /* one segment's room */
        const int64_t mx = rad::kvx::xp_seg_max(cap * 4 + 4 * rad::kvx::kXpListSlack);
        CHECK(mx >= 1, "planner: at least one segment a list (%lld)", (long long)mx);
        CHECK(rad::kvx::xp_batches((int64_t)mx, mx) == 1, "planner: exactly max fits in one list");
        CHECK(rad::kvx::xp_batches((int64_t)mx + 1, mx) == 2, "planner: depth+1 needs two lists");
        CHECK(rad::kvx::xp_batches((int64_t)3 * mx, mx) == 3, "planner: 3*max needs three lists");
        CHECK(rad::kvx::xp_batches(0, mx) == 0, "planner: none, no list");
    }
    std::printf("kvx_pieces_test: %d cases, %d checks, %d FAIL; %.2f GB of ranges; controls caught: short piece %d, swapped pieces %d\n",
                cases, g_checks, g_fail, tot / 1e9, ctl1, ctl2);
    const bool ctl_ok = ctl1 > 0 && ctl2 > 0;
    if (!ctl_ok) std::printf("FAIL: a control was never caught\n");
    return (g_fail || !ctl_ok) ? 1 : 0;
}
