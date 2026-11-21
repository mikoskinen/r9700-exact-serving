/* hbench (DRAFTER track round 61, lever MXH: bench only) -- one card, the DSpark drafter's logits head (the trunk's lm_head
 * shard of one TP4 rank: N 32320 x K 5120) as an MXFP4 GEMM through libr4d's drafter_mx forms (r4d_ds41_mxfp4_mr.hip): all
 * `rows` rows on ONE expert (n_expert 1, top_k 1, a_order token), so a call is the dense head. Today's served head is q6_K
 * (Q6IL, r4d_selftest --q6ilcheck head is the control): 6.5625 bits a weight = 135.7 MB a rank; MXFP4 is 4.25 bits = 87.9 MB.
 *
 * Weights: random MXFP4 blocks (E8M0 118..131, random codes) as 17-byte rows and the same values tile-interleaved (WIL's
 * 272-byte tiles). COPIES distinct copies (default 3: 264 MB >> the 64 MB MALL) taken in turn, so every call reads its
 * weights from DRAM as the served head does (it follows ~1.8 GB of other weights in a pass).
 * Forms: il7 = the served drafter_mx 7 IL form (NT 1: a 16-row segment an item, the weights re-read per segment from L2);
 *        ilNnT[pPD][w|x] = the IL form with T token tiles a segment (lever MXH, xm_launch_wil_nt), w / x = 12 / 16 waves a SIMD;
 *        wRnTpPD = the 17-byte-row WMMA forms (pins).
 * Every form's output is byte-compared with the first form's (the same per-row operations: rule B forms of one order).
 * Out: us a call (median of iters, event-timed incl. launch), GB/s of weight bytes.
 *
 * usage: hbench [--rows 24,32,40,48,80] [--iters 40] [--copies 3] [--forms il7,il2n2p4w,...] [--N 32320] [--K 5120] [--slab B]
 */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "rad_abi.h"
#include "r4d_ds41_mxfp4_mr.h"

const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_cap = 0;
int r4d_dispatch_n = 0;

extern "C" void r4d_mx_mr_pin(int on, int h, int r, int mt, int wn, int grid);
extern "C" const char* r4d_mx_mr_last();
extern "C" void r4d_mx_mr_il(int on);
extern "C" void r4d_mx_mr_pg(int on);
extern "C" void r4d_mx_wm_slab(int bytes);

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

static uint16_t h_to_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v; size_t p = 0;
    while (p <= s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); if (q > p) v.push_back(s.substr(p, q - p)); p = q + 1; }
    return v;
}
struct Form { std::string name; int il = 0, served = 0, wr = 1, nt = 1, pd = 4, ab = 0, wn = 8; };
static bool parse(const std::string& n, Form* f) {
    f->name = n;
    if (n == "il7") { f->il = 1; f->served = 1; return true; }
    int a = 0, b = 0, c = 0;
    if (std::sscanf(n.c_str(), "il%dn%dp%d", &a, &b, &c) == 3) { f->il = 1; f->wr = a; f->nt = b; f->pd = c; f->ab = n.back() == 'w' ? 1 : n.back() == 'x' ? 2 : 0; return true; }
    if (std::sscanf(n.c_str(), "w%dn%dp%d", &a, &b, &c) == 3) { f->il = 0; f->wr = a; f->nt = b; f->pd = c; f->ab = 0; return true; }
    return false;
}
static void apply(const Form& f) {
    r4d_mx_mr_il(f.il);
    r4d_mx_mr_pg(1);
    if (f.served) { r4d_mx_mr_pin(0, 0, 0, 0, 0, 0); r4d_mx_mr_set(7); return; }
    r4d_mx_mr_set(1);
    r4d_mx_mr_pin(1, 1024 + f.pd + 16 * f.ab, f.wr, f.nt, f.wn, 0);
}

int main(int argc, char** argv) {
    std::string rows = "24,32,40,48,80", forms = "il7,il1n2p4w,il1n2p4,il1n3p4,il1n5p4,w1n2p4,w1n4p2";
    int iters = 40, copies = 3, slab = 0;
    long long N = 32320, K = 5120;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--rows") rows = nx();
        else if (a == "--iters") iters = std::atoi(nx().c_str());
        else if (a == "--copies") copies = std::atoi(nx().c_str());
        else if (a == "--forms") forms = nx();
        else if (a == "--N") N = std::atoll(nx().c_str());
        else if (a == "--K") K = std::atoll(nx().c_str());
        else if (a == "--slab") slab = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
    }
    if (slab > 0) r4d_mx_wm_slab(slab);
    std::vector<Form> fl;
    for (auto& n : split(forms)) { Form f; if (!parse(n, &f)) { std::fprintf(stderr, "bad form %s\n", n.c_str()); return 2; } fl.push_back(f); }
    hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0));
    const long long UK = K / 32, rb = UK * 17, wbytes = N * rb;
    std::printf("hbench: %s, %d WGPs; head N %lld x K %lld MXFP4 = %.1f MB a copy, %d copies; iters %d\n", pr.gcnArchName, pr.multiProcessorCount, N, K,
                wbytes / 1e6, copies, iters);
    /* weights: 17-byte rows + the IL copy, `copies` distinct draws */
    std::vector<uint8_t*> w17((size_t)copies), wil((size_t)copies);
    for (int cp = 0; cp < copies; ++cp) {
        std::vector<uint8_t> hw((size_t)wbytes), il((size_t)wbytes);
        uint64_t rs = 0xFEEDull ^ (uint64_t)cp * 0x9E3779B97F4A7C15ull;
        auto rnd = [&]() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; };
        for (long long b = 0; b < N * UK; ++b) {
            uint8_t* p = hw.data() + b * 17;
            p[0] = (uint8_t)(118 + rnd() % 14);
            for (int i = 1; i < 17; ++i) p[i] = (uint8_t)rnd();
        }
        for (long long n = 0; n < N; ++n)
            for (long long b = 0; b < UK; ++b) {
                const uint8_t* q = hw.data() + (n * UK + b) * 17;
                uint8_t* t = il.data() + ((n / 16) * UK + b) * 272;
                const long long r = n % 16;
                for (int h = 0; h < 2; ++h)
                    for (int i = 0; i < 4; ++i) { t[8 * (r + 16 * h) + i] = q[1 + 4 * h + i]; t[8 * (r + 16 * h) + 4 + i] = q[1 + 8 + 4 * h + i]; }
                t[256 + r] = q[0];
            }
        CK(hipMalloc((void**)&w17[(size_t)cp], (size_t)wbytes)); CK(hipMemcpy(w17[(size_t)cp], hw.data(), (size_t)wbytes, hipMemcpyHostToDevice));
        CK(hipMalloc((void**)&wil[(size_t)cp], (size_t)wbytes)); CK(hipMemcpy(wil[(size_t)cp], il.data(), (size_t)wbytes, hipMemcpyHostToDevice));
    }
    hipStream_t s; CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    int fails = 0;
    for (auto& rs_ : split(rows)) {
        const long long M = std::atoll(rs_.c_str());
        std::vector<uint16_t> hx((size_t)(M * K));
        uint64_t r2 = 0x777ull + (uint64_t)M;
        for (auto& v : hx) { r2 ^= r2 << 13; r2 ^= r2 >> 7; r2 ^= r2 << 17; v = h_to_bf16((float)((int)(r2 % 2001) - 1000) / 250.0f); }
        uint16_t* dx; CK(hipMalloc((void**)&dx, hx.size() * 2)); CK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        std::vector<int32_t> so((size_t)M), off = { 0, (int32_t)M };
        for (long long i = 0; i < M; ++i) so[(size_t)i] = (int32_t)i;
        int32_t *dso, *dof; CK(hipMalloc((void**)&dso, (size_t)M * 4)); CK(hipMalloc((void**)&dof, 8));
        CK(hipMemcpy(dso, so.data(), (size_t)M * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dof, off.data(), 8, hipMemcpyHostToDevice));
        const size_t yb = (size_t)(M * N) * 2;
        std::vector<uint16_t*> dy((size_t)copies);
        for (auto& p : dy) CK(hipMalloc((void**)&p, yb));
        std::vector<std::vector<uint8_t>> ref((size_t)copies);
        std::string line;
        for (size_t fi = 0; fi < fl.size(); ++fi) {
            const Form& f = fl[fi];
            apply(f);
            auto call = [&](int cp) {
                R4dMxMrCall c{};
                c.x = dx; c.x_ld = K; c.x_al = 1; c.AR = (int)M;
                c.w = f.il ? wil[(size_t)cp] : w17[(size_t)cp]; c.wtab = nullptr; c.w_ld = rb; c.w_es = wbytes;
                c.y = dy[(size_t)cp]; c.y_ld = N; c.sorted = dso; c.off = dof;
                c.T = (int)M; c.N = (int)N; c.K = (int)K; c.n_expert = 1; c.top_k = 1; c.a_sorted = 0; c.tokens = (int)M; c.gemv = false;
                return r4d_mx_mr_moe((RadStream)s, c);
            };
            int rc = 0;
            for (int cp = 0; cp < copies; ++cp) { CK(hipMemsetAsync(dy[(size_t)cp], 0xAB, yb, s)); rc |= call(cp); }
            CK(hipStreamSynchronize(s));
            if (rc) { line += " | " + f.name + " DECLINED/" + std::to_string(rc); continue; }
            const std::string desc = r4d_mx_mr_last();
            /* byte check vs the first form that ran */
            int bad = 0;
            for (int cp = 0; cp < copies; ++cp) {
                std::vector<uint8_t> o(yb); CK(hipMemcpy(o.data(), dy[(size_t)cp], yb, hipMemcpyDeviceToHost));
                if (ref[(size_t)cp].empty()) ref[(size_t)cp] = o;
                else if (std::memcmp(o.data(), ref[(size_t)cp].data(), yb)) ++bad;
            }
            fails += bad;
            /* timing: copies in turn, each call its own event pair */
            std::vector<double> us;
            std::vector<hipEvent_t> ev(2 * (size_t)iters);
            for (auto& e : ev) CK(hipEventCreate(&e));
            for (int w = 0; w < copies; ++w) call(w);
            for (int it = 0; it < iters; ++it) {
                CK(hipEventRecord(ev[2 * (size_t)it], s));
                call(it % copies);
                CK(hipEventRecord(ev[2 * (size_t)it + 1], s));
            }
            CK(hipStreamSynchronize(s));
            for (int it = 0; it < iters; ++it) { float ms = 0; CK(hipEventElapsedTime(&ms, ev[2 * (size_t)it], ev[2 * (size_t)it + 1])); us.push_back(ms * 1000.0); }
            for (auto& e : ev) hipEventDestroy(e);
            std::sort(us.begin(), us.end());
            const double md = us[us.size() / 2], p10 = us[us.size() / 10], p90 = us[us.size() * 9 / 10];
            char b[320];
            std::snprintf(b, sizeof b, "\n  M %lld %-10s %7.1f us (p10 %.1f p90 %.1f) %6.1f GB/s %s [%s]", M, f.name.c_str(), md, p10, p90, wbytes / md / 1e3,
                          bad ? "BYTES DIFFER" : (fi ? "= first" : "ref"), desc.c_str());
            line += b;
        }
        std::printf("rows %lld:%s\n", M, line.c_str());
        hipFree(dx); hipFree(dso); hipFree(dof); for (auto& p : dy) hipFree(p);
    }
    std::printf("hbench done, byte mismatches %d\n", fails);
    return fails ? 1 : 0;
}
