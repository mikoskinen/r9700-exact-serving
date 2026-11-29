/* tests/r4d_emu: lever XKP's W-workgroup gated link copy (core/device/aql_link_w.h, dev1129 XPF 29.11.2026) on the host SIMT
 * emulator, launched as core/device/aql_blit.hip's rad_aql_blit_copy_gated_w launches it (W clamped to 16 and to the copy's
 * 32-KiB rounds, the list's 1-MiB piece cut to whole rounds and shared by the workgroups). Every 16-byte word of the copy must
 * land byte for byte, nothing outside it may be written (guard words on both sides), for copies of 1 word .. 9 MiB + a partial
 * round (the engine's unit sizes among them: 4.355 MiB slab slots, 1-MiB pieces, a round +- 1 word), W 1 .. 16 and 17 / 64
 * (clamped), pieces of one / three rounds and 1 MiB, the gate null or an even (open) word. Also the host side's arithmetic:
 * xkp_chunk's stretches are whole rounds, disjoint and cover [0, n) for every W; xkp_piece is whole rounds, >= one. */
#include "../../core/device/aql_link_w.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using rad_xkp::kWRound;

static int launch(const void* src, void* dst, uint64_t bytes, const int64_t* gate, uint64_t piece_bytes, unsigned wgs) {
    /* = rad_aql_blit_copy_gated_w's arithmetic (aql_blit.hip), W > 1 */
    const uint64_t n = bytes / 16, rounds = (n + kWRound - 1) / kWRound;
    unsigned W = wgs > rad_xkp::kWMax ? rad_xkp::kWMax : wgs;
    if ((uint64_t)W > rounds) W = (unsigned)rounds;
    if (W < 1) W = 1;
    uint64_t piece = (piece_bytes / 16 + kWRound - 1) / kWRound * kWRound;
    if (piece == 0) piece = kWRound;
    hipLaunchKernelGGL(rad_xkp::aql_copy_link_gated_w, dim3(W), dim3(rad_xkp::kWThreads), 0, (hipStream_t) nullptr,
                       (const rad_xkp::u32x4w*)src, (rad_xkp::u32x4w*)dst, n, gate, rad_xkp::xkp_piece(piece, W));
    return (int)W;
}

int main() {
    int fails = 0, checks = 0;
    /* host arithmetic */
    for (uint64_t n : {1ull, 2047ull, 2048ull, 2049ull, 65536ull, 299264ull, 299265ull, 1000003ull})
        for (unsigned W = 1; W <= 16; ++W) {
            uint64_t next = 0;
            bool ok = true;
            for (unsigned b = 0; b < W; ++b) {
                uint64_t lo = 0, hi = 0;
                rad_xkp::xkp_chunk(n, W, b, &lo, &hi);
                ok = ok && lo == next && hi >= lo && (lo % kWRound == 0 || lo == n) && (hi % kWRound == 0 || hi == n);
                next = hi;
            }
            ok = ok && next == n;
            ++checks;
            if (!ok) { ++fails; std::printf("FAIL chunk n=%llu W=%u\n", (unsigned long long)n, W); }
        }
    for (uint64_t p : {0ull, 1ull, 2048ull, 4096ull, 65536ull, 6144ull})
        for (unsigned W = 1; W <= 16; ++W) {
            const uint64_t q = rad_xkp::xkp_piece(p, W);
            ++checks;
            if (q < kWRound || q % kWRound != 0) { ++fails; std::printf("FAIL piece p=%llu W=%u -> %llu\n", (unsigned long long)p, W, (unsigned long long)q); }
        }
    /* the kernel */
    std::mt19937_64 rng(1129);
    const uint64_t KiB = 1024, MiB = 1024 * KiB;
    const uint64_t sizes[] = {16, 32 * KiB - 16, 32 * KiB, 32 * KiB + 16, 96 * KiB + 48, MiB - 16, MiB, MiB + 32 * KiB,
                              4566528 /* a 4.355 MiB slab slot */, 3 * MiB + 48, 9 * MiB + 32 * KiB + 4080};
    const unsigned wgs[] = {2, 3, 4, 7, 8, 16, 17, 64};
    const uint64_t pieces[] = {32 * KiB, 96 * KiB, MiB};
    int64_t open_gate = 2;   /* even: the link is not held */
    const uint64_t guard = 64;   /* 16-byte words of guard on each side */
    int cases = 0;
    for (uint64_t bytes : sizes)
        for (unsigned w : wgs)
            for (uint64_t pc : pieces)
                for (int g = 0; g < 2; ++g) {
                    if (bytes > 2 * MiB && pc != MiB && w != 8) continue;   /* keep the emulated volume bounded */
                    const uint64_t words = bytes / 16 + 2 * guard;
                    std::vector<rad_xkp::u32x4w> src(words), dst(words), want(words);
                    for (auto& v : src) v = rad_xkp::u32x4w{(unsigned)rng(), (unsigned)rng(), (unsigned)rng(), (unsigned)rng()};
                    for (auto& v : dst) v = rad_xkp::u32x4w{0xA5A5A5A5u, 0x5A5A5A5Au, 0xDEADBEEFu, 0x01234567u};
                    want = dst;
                    for (uint64_t i = guard; i < guard + bytes / 16; ++i) want[i] = src[i];
                    const int W = launch(src.data() + guard, dst.data() + guard, bytes, g ? &open_gate : nullptr, pc, w);
                    ++cases;
                    ++checks;
                    if (std::memcmp(dst.data(), want.data(), words * 16) != 0) {
                        ++fails;
                        uint64_t first = 0;
                        while (first < words && std::memcmp(&dst[first], &want[first], 16) == 0) ++first;
                        std::printf("FAIL copy bytes=%llu W=%u(%d) piece=%llu gate=%d: first wrong word %llu of %llu\n",
                                    (unsigned long long)bytes, w, W, (unsigned long long)pc, g, (unsigned long long)first,
                                    (unsigned long long)words);
                    }
                }
    std::printf("lever XKP gated link copy over W workgroups: %d copies, %d checks, %d failure(s)\n", cases, checks, fails);
    return fails ? 1 : 0;
}
