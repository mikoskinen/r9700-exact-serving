/* gchain (DRAFTER track 20.11.2026 round 34): what a dependent CHAIN of small streaming calls costs per call on one stream, against
 * the same call isolated -- the floor that r4d_selftest --perfwmg's R4D_WMG_CHAIN numbers (the trunk's dense GEMMs in a chain of 8)
 * are read against. Per size S MB: C distinct buffers (each its own cold bytes), G blocks x 256 threads, U 16-byte loads in flight.
 *   iso   : flush (256 MiB read) | event | ONE read kernel | event          -> event us (median of R)
 *   chain : flush | event | C read kernels on C buffers back to back | event -> event us / C (median of R)
 *   empty : the same two forms with an empty kernel (the dispatch alone)
 * Card stamps (wall_clock64, 100 MHz) in the chain: each kernel's span (first block entry -> last exit) and the GAP between kernel
 * i's last exit and kernel i + 1's first entry (the dependent-dispatch hole), p50 over the chain's links and the R repeats.
 *   gchain [R] [sizes MB,..] [C] [G] [U] */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

__global__ __launch_bounds__(256) void flush(const uint4* p, size_t n, uint32_t* o) {
    uint32_t a = 0;
    for (size_t i = blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) { uint4 v = p[i]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (a == 0x12345678u) o[0] = a;
}
template <int U>
__global__ __launch_bounds__(256) void rd(const uint4* p, long long n16, uint32_t* o, unsigned long long* st) {
    const unsigned long long t0 = wall_clock64();
    const long long per = (n16 + gridDim.x - 1) / gridDim.x;
    const long long b0 = (long long)blockIdx.x * per, b1 = std::min(b0 + per, n16);
    uint32_t a = 0;
    long long i = b0 + threadIdx.x;
    for (; i + (U - 1) * 256 < b1; i += U * 256) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = p[i + u * 256];
#pragma unroll
        for (int u = 0; u < U; ++u) a ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < b1; i += 256) { uint4 v = p[i]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (a == 0x12345678u) o[0] = a;
    __syncthreads();
    if (threadIdx.x == 0) { st[2 * blockIdx.x] = t0; st[2 * blockIdx.x + 1] = wall_clock64(); }
}
__global__ __launch_bounds__(256) void empty(unsigned long long* st) {
    if (threadIdx.x == 0) { const unsigned long long t = wall_clock64(); st[2 * blockIdx.x] = t; st[2 * blockIdx.x + 1] = t; }
}
static std::vector<double> dl(const char* s, const char* d) {
    std::vector<double> v; std::string m = s ? s : d; size_t p = 0;
    while (p < m.size()) { size_t q = m.find(',', p); if (q == std::string::npos) q = m.size(); v.push_back(std::atof(m.substr(p, q - p).c_str())); p = q + 1; }
    return v;
}
static double med(std::vector<double> v) { if (v.empty()) return -1; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int main(int argc, char** argv) {
    const int R = argc > 1 ? std::atoi(argv[1]) : 30;
    const std::vector<double> sizes = dl(argc > 2 ? argv[2] : nullptr, "2.15,7.52,8.6,11.14");
    const int C = argc > 3 ? std::atoi(argv[3]) : 8;
    const int G = argc > 4 ? std::atoi(argv[4]) : 128;
    const int U = argc > 5 ? std::atoi(argv[5]) : 4;
    const size_t FB = 256ull << 20, PB = 12ull << 20;
    uint4 *f, *p; uint32_t* o; unsigned long long* st;
    CK(hipMalloc((void**)&f, FB)); CK(hipMemset(f, 1, FB));
    CK(hipMalloc((void**)&p, PB * (size_t)C)); CK(hipMemset(p, 3, PB * (size_t)C));
    CK(hipMalloc((void**)&o, 64)); CK(hipMalloc((void**)&st, (size_t)C * 2 * 4096 * 8));
    std::vector<unsigned long long> hs((size_t)C * 2 * 4096);
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    auto launch = [&](int k, double mb, int c) {   /* k: 0 empty, 1 read; c: buffer / stamp slot */
        unsigned long long* s = st + (size_t)c * 2 * 4096;
        if (k == 0) { empty<<<G, 256>>>(s); return; }
        const long long n16 = (long long)(mb * 1e6 / 16);
        const uint4* b = p + (size_t)c * (PB / 16);
        if (U == 1) rd<1><<<G, 256>>>(b, n16, o, s); else if (U == 2) rd<2><<<G, 256>>>(b, n16, o, s);
        else if (U == 4) rd<4><<<G, 256>>>(b, n16, o, s); else rd<8><<<G, 256>>>(b, n16, o, s);
    };
    std::printf("GCHAIN R %d, chain %d, grid %d x 256, U %d; cold = a 256 MiB read before each timed window\n", R, C, G, U);
    std::vector<double> szs = sizes; szs.insert(szs.begin(), 0.0);   /* 0 = the empty kernel */
    for (double mb : szs) {
        const int k = mb > 0 ? 1 : 0;
        std::vector<double> iso, ch, span, gap, span1;
        for (int r = 0; r < R + 2; ++r) {
            /* iso */
            flush<<<1024, 256>>>(f, FB / 16, o);
            CK(hipEventRecord(e0, 0)); launch(k, mb, 0); CK(hipEventRecord(e1, 0)); CK(hipEventSynchronize(e1));
            float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
            CK(hipMemcpy(hs.data(), st, 2 * G * 8, hipMemcpyDeviceToHost));
            unsigned long long a = ~0ull, b = 0;
            for (int i = 0; i < G; ++i) { a = std::min(a, hs[2 * i]); b = std::max(b, hs[2 * i + 1]); }
            if (r >= 2) { iso.push_back(ms * 1e3); span1.push_back((double)(b - a) / 100.0); }
            /* chain */
            flush<<<1024, 256>>>(f, FB / 16, o);
            CK(hipEventRecord(e0, 0));
            for (int c = 0; c < C; ++c) launch(k, mb, c);
            CK(hipEventRecord(e1, 0)); CK(hipEventSynchronize(e1));
            CK(hipEventElapsedTime(&ms, e0, e1));
            CK(hipMemcpy(hs.data(), st, (size_t)C * 2 * 4096 * 8, hipMemcpyDeviceToHost));
            std::vector<unsigned long long> fa(C), lb(C);
            for (int c = 0; c < C; ++c) {
                unsigned long long aa = ~0ull, bb = 0;
                for (int i = 0; i < G; ++i) { aa = std::min(aa, hs[(size_t)c * 2 * 4096 + 2 * i]); bb = std::max(bb, hs[(size_t)c * 2 * 4096 + 2 * i + 1]); }
                fa[c] = aa; lb[c] = bb;
            }
            if (r >= 2) {
                ch.push_back(ms * 1e3 / C);
                for (int c = 0; c < C; ++c) span.push_back((double)(lb[c] - fa[c]) / 100.0);
                for (int c = 0; c + 1 < C; ++c) gap.push_back(((double)fa[c + 1] - (double)lb[c]) / 100.0);
            }
        }
        std::printf("GCHAIN %s %6.2f MB | iso event %6.2f us (card span %6.2f) | chain event %6.2f us a call | chain card span p50 %6.2f, gap p50 %5.2f "
                    "(span + gap %6.2f) | GB/s iso-span %5.0f chain-call %5.0f\n",
                    k ? "read " : "empty", mb, med(iso), med(span1), med(ch), med(span), med(gap), med(span) + med(gap),
                    k ? mb * 1e3 / med(span1) : 0.0, k ? mb * 1e3 / med(ch) : 0.0);
        std::fflush(stdout);
    }
    return 0;
}
