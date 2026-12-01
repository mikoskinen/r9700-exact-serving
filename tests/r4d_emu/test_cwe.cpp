/* tests/r4d_emu: qwen-amd lever CWE (01.12.2026) -- the SP rows' raw reduce-scatter on the lossless coded wire with the coding
 * off the lane (libr4d r4d_ar_cwe.h + r4d_ar_sp_rows.hip r4d_sp_cwe_enc_kernel / r4d_ar_rs_rows_cwe_kernel), four ranks, on the
 * host SIMT emulator. The kernels' glue (the wave / block loops around r4d_ar_cwe.h, the handshake aside) is mirrored here; the
 * codec, the block ranges, the push of the base words and raw shadows and the fold are the header's own functions.
 *
 *   DATA PATH  every rank codes its contribution to the three peer shards into its staging regions (the whole-card pre-pass),
 *              pushes each block's range (packed words, base words, the raw groups' shadow chunks) into the owner's slot, and
 *              every owner folds its own words raw + the peers' decoded words: the owner's shard rows must equal, byte for byte,
 *              the RAW reduce-scatter's fold (r4d_ar_rs_rows_raw_kernel's loop: fp32 from 0.0f, ascending source rank, one
 *              rounding) of the raw partials, and a host fold; the other rows untouched; no byte written past a region (guards);
 *              over activation-like rows, rows with exact zeros / -0, the codec's edge groups (range 14 / 15, subnormals,
 *              +-inf, NaN payloads, all-zero groups, the top / bottom exponents) and random bits; 32 / 29 / 8 rows of 2,560
 *              (whole and uneven shards, a shard shorter than a wave run), 12 / 5 / 1 lane blocks, 256 / 64 threads.
 *   BYTES      the bytes the push stores a peer: 12 a chunk + a base word a wave + 16 a chunk of a raw group, vs the raw form's 16.
 *   CONTROLS   (the comparison must see each): the control lib's mutation (R4D_CWE_MUT: peer 0's last packed unit of each block
 *              range not pushed), one packed sign bit flipped after the push, one base byte changed, the raw groups' shadow chunks not
 *              pushed, the owner reading its regions at a layout 32 chunks off. (A different fold ORDER is no control here: four
 *              bf16 terms sum exactly in fp32 in most places, so the order rarely shows.)
 *
 *   r4d_emu_cwe */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

inline int4 make_int4(int a, int b, int c, int d) { return int4{ a, b, c, d }; }

#include "r4d_ar_cwe.h"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int WS = 4, NPEERS = 3, W = 2560, RG = W / 32;
int g_cases = 0, g_fail = 0;
void check(bool ok, const std::string& what, const std::string& detail = "") {
    ++g_cases;
    if (!ok) ++g_fail;
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
    std::fflush(stdout);
}
std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char b[600];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return b;
}
float b2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint16_t f2b(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

/* r4d_ar_sp_rows.hip's sp_shard, verbatim */
__device__ __forceinline__ void sp_shard(int s, int n_rows, int q, int rg, long& g0, int& ng) {
    const int lo = s * q < n_rows ? s * q : n_rows;
    const int hi = lo + q < n_rows ? lo + q : n_rows;
    g0 = (long)lo * rg;
    ng = (hi - lo) * rg;
}

/* ---- the kernels' glue */
/* r4d_sp_cwe_enc_kernel's loop */
__global__ void enc_kernel(const int4* buf4, char* stage, long stage_rb, int n_rows, int rg, int rank) {
    const int q = (n_rows + WS - 1) / WS;
    int SL[NPEERS], nw[NPEERS], nwmax = 0;
    long c0[NPEERS];
    for (int p = 0; p < NPEERS; ++p) {
        long g0; int ng;
        sp_shard(p < rank ? p : p + 1, n_rows, q, rg, g0, ng);
        SL[p] = 4 * ng; c0[p] = 4 * g0; nw[p] = (SL[p] + 31) / 32;
        nwmax = nw[p] > nwmax ? nw[p] : nwmax;
    }
    const int wpb = (int)(blockDim.x >> 5);
    const long total = (long)NPEERS * nwmax;
    for (long Wv = (long)blockIdx.x * wpb + (threadIdx.x >> 5); Wv < total; Wv += (long)gridDim.x * wpb) {
        const int p = (int)(Wv / nwmax), w = (int)(Wv - (long)p * nwmax);
        if (w >= nw[p]) continue;
        cwe_enc_wave(buf4 + c0[p], stage + (size_t)p * (size_t)stage_rb, SL[p], w);
    }
}
/* r4d_ar_rs_rows_cwe_kernel's push phase (the handshake aside); `mut`: 1 the control lib's skip, 3 no raw shadows */
__global__ void push_kernel(const char* stage, long stage_rb, char* d0, char* d1, char* d2, int n_rows, int rg, int rank,
                            int mut, long long* bytes) {
    const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
    const int q = (n_rows + WS - 1) / WS;
    int c0, c1;
    cwe_block_range(4 * q * rg, nb, b, c0, c1);
    char* dreg[NPEERS] = { d0, d1, d2 };
    int SLp[NPEERS], hi[NPEERS], himax = cwe_pk_lo(c0);
    const char* sreg[NPEERS];
    for (int p = 0; p < NPEERS; ++p) {
        long g0; int ng;
        sp_shard(p < rank ? p : p + 1, n_rows, q, rg, g0, ng);
        SLp[p] = 4 * ng;
        sreg[p] = stage + (size_t)p * (size_t)stage_rb;
        hi[p] = cwe_pk_hi(c0, c1 < SLp[p] ? c1 : SLp[p]);
        if (mut == 1 && p == 0 && hi[p] > cwe_pk_lo(c0)) hi[p] -= 1;
        himax = hi[p] > himax ? hi[p] : himax;
    }
    long long n = 0;
    for (int i = cwe_pk_lo(c0) + tid; i < himax; i += nt)
        for (int p = 0; p < NPEERS; ++p)
            if (i < hi[p]) { reinterpret_cast<uint4*>(dreg[p])[i] = reinterpret_cast<const uint4*>(sreg[p])[i]; n += 16; }
    for (int p = 0; p < NPEERS; ++p)
        cwe_push_meta(sreg[p], dreg[p], SLp[p], c0, c1 < SLp[p] ? c1 : SLp[p], tid, nt,
                      [&](void* d, const uint4& v) { *reinterpret_cast<uint4*>(d) = v; n += 16; },
                      [&](unsigned* d, unsigned v) { *d = v; n += 4; }, mut == 3);
    atomicAdd(reinterpret_cast<unsigned long long*>(bytes), (unsigned long long)n);
}
/* r4d_ar_rs_rows_cwe_kernel's fold phase */
__global__ void fold_kernel(__hip_bfloat16* buf, const char* r0, const char* r1, const char* r2, const char* r3, int n_rows,
                            int rg, int rank, int desc, int mut2) {
    const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
    const int q = (n_rows + WS - 1) / WS;
    int c0, c1;
    cwe_block_range(4 * q * rg, nb, b, c0, c1);
    long g0; int ng;
    sp_shard(rank, n_rows, q, rg, g0, ng);
    const int SLm = 4 * ng;
    const char* regs[WS] = { r0, r1, r2, r3 };
    if (mut2) {   /* r4d_ar_rs_rows_cwe_kernel's R4D_CWE_MUT == 2 block, verbatim */
        if (tid == 0 && c0 < (c1 < SLm ? c1 : SLm)) {
            const R4dArcRegion rgn = r4d_arc_region(regs[rank == 0 ? 1 : 0], SLm);
            reinterpret_cast<unsigned char*>(rgn.bases)[c0 / 8] = 0xFFu;
            rgn.shadow[c0] = make_int4(0x3f803f80, 0x3f803f80, 0x3f803f80, 0x3f803f80);
        }
        __syncthreads();
    }
    cwe_fold_range<WS>(buf + g0 * CWE_GROUP, regs, rank, SLm, c0, c1 < SLm ? c1 : SLm, tid, nt, desc ? 32 : 0);
}
/* r4d_ar_rs_rows_raw_kernel's fold, verbatim in its arithmetic: peers' raw words straight from their partials */
__global__ void raw_fold_kernel(__hip_bfloat16* mine_buf, const __hip_bfloat16* p0, const __hip_bfloat16* p1,
                                const __hip_bfloat16* p2, const __hip_bfloat16* p3, int n_rows, int rg, int rank) {
    const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
    const int q = (n_rows + WS - 1) / WS, sg = q * rg, gpb = (sg + nb - 1) / nb, gA = b * gpb, gB = gA + gpb < sg ? gA + gpb : sg;
    long g0; int ng;
    sp_shard(rank, n_rows, q, rg, g0, ng);
    const __hip_bfloat16* srcs[WS] = { p0, p1, p2, p3 };
    __hip_bfloat16* mine = mine_buf + g0 * CWE_GROUP;
    const int gM = gB < ng ? gB : ng;
    for (int k = 4 * gA + tid; k < 4 * gM; k += nt) {
        float acc[CWE_EPL];
        for (int i = 0; i < CWE_EPL; ++i) acc[i] = 0.f;
        for (int r = 0; r < WS; ++r) {
            float v[CWE_EPL];
            if (r == rank) cwe_load8(mine + (long)k * CWE_EPL, v);
            else cwe_load8(srcs[r] + g0 * CWE_GROUP + (long)k * CWE_EPL, v);
            for (int i = 0; i < CWE_EPL; ++i) acc[i] += v[i];
        }
        cwe_store8(mine + (long)k * CWE_EPL, acc);
    }
}

/* ---- data (test_ds41arc's generator) */
std::mt19937_64 g_rng(0xC0DE5EEDull);
double gauss() { std::normal_distribution<double> n(0.0, 1.0); return n(g_rng); }
std::vector<uint16_t> pattern(const char* kind, int rank, size_t n) {
    std::vector<uint16_t> v(n);
    if (!std::strcmp(kind, "act") || !std::strcmp(kind, "actz")) {
        const bool z = kind[3] == 'z';
        std::uniform_real_distribution<double> u(-4.0, 4.0), p(0.0, 1.0);
        double scale = 1.0;
        for (size_t i = 0; i < n; ++i) {
            if (i % W == 0) scale = std::ldexp(1.0, (int)std::floor(u(g_rng)));
            float x = (float)(gauss() * scale * (1.0 + 0.25 * rank));
            if (z) { const double q = p(g_rng); if (q < 0.25) x = 0.0f; else if (q < 0.30) x = -0.0f; }
            v[i] = f2b(x);
        }
        return v;
    }
    if (!std::strcmp(kind, "bin")) { for (size_t i = 0; i < n; ++i) v[i] = (uint16_t)(g_rng() & 0xffffu); return v; }
    if (!std::strcmp(kind, "rough")) {   /* r4d_selftest's ar_rough_value, verbatim: the card gate's stress input (every group raw) */
        for (size_t i = 0; i < n; ++i) {
            uint64_t h = (uint64_t)i * 0x9E3779B97F4A7C15ull ^ ((uint64_t)rank + 1) * 0xC2B2AE3D27D4EB4Full;
            h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
            const float m = (float)(128 + (int)(h & 127)) / 128.0f;
            const int e = (int)((h >> 7) % 25) - 12;
            v[i] = f2b(((h >> 12) & 1 ? -1.0f : 1.0f) * std::ldexp(m, e));
        }
        return v;
    }
    for (size_t i = 0; i < n; ++i) {
        const size_t g = i / 64, j = i % 64;
        const uint16_t sg = (j & 1) ? 0x8000u : 0u;
        uint16_t w = (uint16_t)(sg | ((uint16_t)(120 + (g_rng() % 8)) << 7) | (uint16_t)(g_rng() & 0x7f));
        switch (g % 14) {
        case 1: w = (uint16_t)(sg | ((uint16_t)(100 + (j % 15)) << 7) | (j & 0x7f)); break;
        case 2: w = (uint16_t)(sg | ((uint16_t)(100 + (j % 16)) << 7) | (j & 0x7f)); break;
        case 3: if (j == 17) w = (uint16_t)(0x0005u | sg); break;
        case 4: if (j == 40) w = rank == 0 ? 0x7f80u : 0xff80u; break;
        case 5: if (j == 9) w = (uint16_t)(rank == 1 ? 0x7fc1u : rank == 2 ? 0xffa3u : 0x7f81u); break;
        case 6: w = 0x0000u; break;
        case 7: w = (j % 3) ? 0x8000u : 0x0000u; break;
        case 8: w = (uint16_t)(sg | (254u << 7) | (g_rng() & 0x7f)); if (j % 4 == 0) w = (uint16_t)(sg | (241u << 7)); break;
        case 9: w = (uint16_t)(sg | (1u << 7) | (g_rng() & 0x7f)); if (j % 5 == 0) w = (uint16_t)(sg | (14u << 7)); break;
        case 10: if (j % 2) w = (uint16_t)(sg | 0u); break;
        case 11: w = (uint16_t)(sg | (127u << 7) | (j & 0x7f)); if (j == 63) w = (uint16_t)(141u << 7); break;
        case 12: w = (uint16_t)(sg | (127u << 7) | (j & 0x7f)); if (j == 63) w = (uint16_t)(142u << 7); break;
        default: break;
        }
        v[i] = w;
    }
    return v;
}
/* a byte area with guard bytes on both sides, its start 256-aligned */
struct Area {
    std::vector<unsigned char> b;
    size_t bytes = 0, off = 0;
    explicit Area(size_t n, unsigned char fill = 0) {
        bytes = n;
        b.assign(n + 1024, 0xA5);
        off = 256 + ((256 - ((uintptr_t)(b.data() + 256) & 255)) & 255);
        std::memset(b.data() + off, fill, n);
    }
    char* p() { return reinterpret_cast<char*>(b.data() + off); }
    bool guard_ok() const {
        for (size_t i = 0; i < off; ++i) if (b[i] != 0xA5) return false;
        for (size_t i = off + bytes; i < b.size(); ++i) if (b[i] != 0xA5) return false;
        return true;
    }
};

/* one data path; mut: 0 none, 1 the control lib's skip, 2 a packed bit flipped, 4 a base byte changed, 3 no raw shadows,
 * 5 the fold descending. Returns true when every owner's shard equals the raw form's (and the host fold) */
bool run(const char* kind, int n_rows, int nb, int nt, int mut, std::string* detail, double* ratio = nullptr) {
    const size_t n = (size_t)n_rows * W;
    const int q = (n_rows + WS - 1) / WS, SLmax = 4 * q * RG;
    const long rb = (long)r4d_arc_region_bytes(SLmax);
    std::vector<std::vector<uint16_t>> x(WS), xr(WS);
    for (int r = 0; r < WS; ++r) { x[(size_t)r] = pattern(kind, r, n); xr[(size_t)r] = x[(size_t)r]; }
    const std::vector<std::vector<uint16_t>> x0 = x;
    std::vector<Area> stage, slot;   /* slot: [source rank][region], parity 0 */
    for (int r = 0; r < WS; ++r) stage.emplace_back((size_t)NPEERS * rb, 0x5A);
    for (int r = 0; r < WS; ++r) slot.emplace_back((size_t)WS * rb, 0x00);
    auto reg = [&](int owner, int src) { return slot[(size_t)owner].p() + (size_t)src * rb; };
    std::vector<long long> pushed(WS, 0);
    for (int r = 0; r < WS; ++r)
        R4D_EMIT(nullptr, enc_kernel, dim3(37), dim3(256), 0, reinterpret_cast<const int4*>(x[(size_t)r].data()),
                 stage[(size_t)r].p(), rb, n_rows, RG, r);
    for (int r = 0; r < WS; ++r) {
        char* d[NPEERS];
        for (int p = 0; p < NPEERS; ++p) d[p] = reg(p < r ? p : p + 1, r);
        R4D_EMIT(nullptr, push_kernel, dim3((unsigned)nb), dim3((unsigned)nt), 0, (const char*)stage[(size_t)r].p(), rb, d[0],
                 d[1], d[2], n_rows, RG, r, mut == 1 || mut == 3 ? mut : 0, &pushed[(size_t)r]);
    }
    if (mut == 2) {   /* one packed bit of rank 1's region in owner 0, chunk 5 of a coded group */
        unsigned* pk = reinterpret_cast<unsigned*>(reg(0, 1));
        pk[3 * 5] ^= 1u << 11;   /* value 0's sign */
    }
    if (mut == 4) {   /* rank 2's region in owner 0: group 3's base byte */
        unsigned char* bs = reinterpret_cast<unsigned char*>(reg(0, 2)) + (size_t)12 * (4 * q * RG);
        bs[3] = (unsigned char)(bs[3] == 0xFF ? 0x70 : bs[3] + 1);
    }
    for (int o = 0; o < WS; ++o)
        R4D_EMIT(nullptr, fold_kernel, dim3((unsigned)nb), dim3((unsigned)nt), 0,
                 reinterpret_cast<__hip_bfloat16*>(x[(size_t)o].data()), (const char*)reg(o, 0), (const char*)reg(o, 1),
                 (const char*)reg(o, 2), (const char*)reg(o, 3), n_rows, RG, o, mut == 5 && o == 0 ? 1 : 0, mut == 6 ? 1 : 0);
    for (int o = 0; o < WS; ++o)
        R4D_EMIT(nullptr, raw_fold_kernel, dim3((unsigned)nb), dim3((unsigned)nt), 0,
                 reinterpret_cast<__hip_bfloat16*>(xr[(size_t)o].data()),
                 reinterpret_cast<const __hip_bfloat16*>(x0[0].data()), reinterpret_cast<const __hip_bfloat16*>(x0[1].data()),
                 reinterpret_cast<const __hip_bfloat16*>(x0[2].data()), reinterpret_cast<const __hip_bfloat16*>(x0[3].data()),
                 n_rows, RG, o);
    bool same = true, host_ok = true, others = true, guards = true;
    long first = -1;
    for (int o = 0; o < WS; ++o) {
        const int lo = o * q < n_rows ? o * q : n_rows, hi = lo + q < n_rows ? lo + q : n_rows;
        for (size_t i = 0; i < n; ++i) {
            const int row = (int)(i / W);
            const bool own = row >= lo && row < hi;
            if (own) {
                if (x[(size_t)o][i] != xr[(size_t)o][i]) { if (same) first = (long)i; same = false; }
                float acc = 0.f;
                for (int r = 0; r < WS; ++r) acc += b2f(x0[(size_t)r][i]);
                if (f2b(acc) != xr[(size_t)o][i] && !std::isnan(acc)) host_ok = false;
            } else if (x[(size_t)o][i] != x0[(size_t)o][i]) others = false;
        }
        guards = guards && stage[(size_t)o].guard_ok() && slot[(size_t)o].guard_ok();
    }
    long long tot = 0;
    for (long long v : pushed) tot += v;
    const double raw_bytes = (double)n * 2 * (WS - 1);   /* every rank sends 3/4 of n values (rows ragged: the shards' own) */
    double rawb = 0;
    for (int r = 0; r < WS; ++r)
        for (int p = 0; p < WS; ++p) if (p != r) { const int lo = p * q < n_rows ? p * q : n_rows, hi = lo + q < n_rows ? lo + q : n_rows; rawb += (double)(hi - lo) * W * 2; }
    (void)raw_bytes;
    if (ratio) *ratio = rawb > 0 ? (double)tot / rawb : 0;
    *detail = fmt("%s; host fold %s; other rows %s; guards %s; pushed %lld B = %.4f of raw", same ? "IDENTICAL" : fmt("first diff at value %ld", first).c_str(),
                  host_ok ? "equal" : "DIFFERS", others ? "untouched" : "CHANGED", guards ? "intact" : "CHANGED", tot, rawb > 0 ? tot / rawb : 0.0);
    return same && host_ok && others && guards;
}

}  // namespace

int main() {
    struct C { const char* kind; int rows, nb, nt; };
    const C cs[] = { { "act", 32, 12, 256 }, { "actz", 32, 12, 256 }, { "edge", 32, 12, 256 }, { "bin", 32, 12, 256 },
                     { "act", 29, 5, 256 }, { "edge", 29, 12, 64 }, { "act", 8, 12, 256 }, { "edge", 8, 1, 64 },
                     { "act", 32, 1, 256 }, { "bin", 29, 5, 64 }, { "rough", 32, 12, 256 }, { "rough", 29, 5, 64 } };
    for (const C& c : cs) {
        std::string d;
        double ratio = 0;
        const bool ok = run(c.kind, c.rows, c.nb, c.nt, 0, &d, &ratio);
        check(ok, fmt("data path %s, %d rows x 2,560, %d blocks x %d threads: every owner's shard == the raw reduce-scatter's "
                       "fold, byte for byte", c.kind, c.rows, c.nb, c.nt), d);
    }
    {
        std::string d;
        double ratio = 0;
        (void)run("act", 32, 12, 256, 0, &d, &ratio);
        check(ratio > 0.74 && ratio < 0.78, fmt("bytes: activation-like rows push %.4f of the raw form's (12.125 bits a value; "
                                               "GO23's real text 0.758-0.769)", ratio));
        (void)run("bin", 32, 12, 256, 0, &d, &ratio);
        check(ratio > 1.0, fmt("bytes: random bits push %.4f of the raw form's (every group raw: the shadow on top)", ratio));
    }
    const struct M { int m; const char* kind; const char* what; } ms[] = {
        { 1, "act", "the control lib (R4D_CWE_MUT): peer 0's last packed unit of each block range not pushed" },
        { 2, "act", "one packed sign bit flipped after the push" },
        { 4, "act", "one base byte changed after the push" },
        { 3, "edge", "the raw groups' shadow chunks not pushed" },
        { 5, "act", "owner 0 reads its regions at a layout 32 chunks off (the base words misplaced)" },
        { 6, "act", "control lib 2 (R4D_CWE_MUT == 2): the first peer's chunk c0 of each block forced raw with a constant" },
        { 6, "rough", "control lib 2 on the card gate's stress input (r4d_selftest ar_rough_value)" } };
    for (const M& m : ms) {
        std::string d;
        const bool same = run(m.kind, 32, 12, 256, m.m, &d);
        check(!same, fmt("control caught (%s): the coded fold differs", m.what), d);
    }
    {   /* GO24's gate: control lib 1 on the stress's rough values -- every group raw, so the packed words are never read: invisible */
        std::string d;
        const bool same = run("rough", 32, 12, 256, 1, &d);
        check(same, "control lib 1 on the card gate's rough values is INVISIBLE (every group raw: the packed unit it skips is never "
                    "decoded) -- why GO24's control did not fail", d);
    }
    std::printf("%s: %d cases, %d failures\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
