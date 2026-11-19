/* tbench (DRAFTER track, tp8 loop 19.11.2026 round 13) -- one card, the TRUNK's decode attention of one CSA layer at a lane's rows
 * (S sequences x B rows at consecutive positions), through libr4d's own entries (r4d_ds41_sparse.hip with the plugin's flags):
 *   served   latent_gather (nvfp4 compressed cache -> bf16 rows of the row's top-k entries) + attn_sparse_sink_rope_roundtrip_gathered
 *            (the decode band's exact kernel with the o rope + fp8 round trip in its epilogue) = lq167 / lq173's ds41_latent_gather_nv4 +
 *            ds41_attn_dec<8,512,2,4,..,ORT> pair; above 48 rows the engine runs it as band pieces (F58): --pieces P splits the rows
 *   packed   attn_sparse_sink_rope_roundtrip on the packed cache (the decode band's NV kernel, no gather)
 *   wmma     attn_sparse_sink's WMMA prefill form (ds41_attn_sparse_sink_wm_kernel, reads the packed cache) forced at these rows by the
 *            bench pin r4d_attn_wm_force (a bench-only patch, not in any image) + rope_rows_roundtrip -- NOT the decode band's bits
 *            (rule B): values vs served printed
 * 16 heads a rank (64 / TP4), the 512-wide MQA latent, window 128 (bf16 window cache), ratio --ratio (CSA 4), top-k --topk (512),
 * context --ctx tokens a sequence. Timing: K issues back to back between two events (dependent launches), median of --iters.
 * usage: tbench [--seqs 16] [--bpr 3] [--ctx 8192] [--ratio 4] [--topk 512] [--iters 200] [--cold 0] [--pieces 1] [--k 10]
 *              [--dxs f1,f2,..] (lever DXS forms, round 14: bytes vs served must be 0; times) [--skip-dsk] */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <stdlib.h>

#include "rad_abi.h"

const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_cap = 0;
int r4d_dispatch_n = 0;
unsigned int* r4d_8a8_split_ctr(RadStream, const void*) { return nullptr; }
int r4d_f32dec_rgs_form(int) { return 0; }

extern "C" int r4d_rad_ds41_attn_sparse_sink(const RadArgs* a, RadStream s);
extern "C" int r4d_rad_ds41_attn_sparse_sink_rope_roundtrip(const RadArgs* a, RadStream s);
extern "C" int r4d_rad_ds41_attn_sparse_sink_rope_roundtrip_gathered(const RadArgs* a, RadStream s);
extern "C" int r4d_rad_ds41_latent_gather(const RadArgs* a, RadStream s);
extern "C" int r4d_rad_rope_rows_roundtrip(const RadArgs* a, RadStream s);
extern "C" int r4d_ds41_entry_store_nv4(const RadArgs* a, RadStream s);
extern "C" void r4d_attn_wm_force(int rows);   /* bench-only patch */
extern "C" int r4d_attn_skw(const RadArgs* a, RadStream s, void* ws);   /* lever DSK prototype (bench-only patch) */
extern "C" long long r4d_attn_skw_ws(int M, int H, int nk);
extern "C" void r4d_attn_skw_gathered(const void* g, long row_elems);
extern "C" void r4d_attn_dxs_pin(int f);   /* lever DXS (round 14): f >= 1 form f - 1, 0 off */
extern "C" void r4d_attn_dec_pin(int c);   /* the decode band's form 0-6 (-1: the rule) */
extern "C" void r4d_dec_skip(int v);       /* bench-only phase skips (timing only) */
extern "C" void r4d_attn_qf(const void* p, long pitch);   /* lever QF bench: q as f32 */

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

static RadTensor T(void* d, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t; std::memset(&t, 0, sizeof(t));
    t.data = d; t.dtype = dt; t.rank = (uint32_t)shape.size();
    int64_t acc = 1;
    for (size_t i = 0; i < shape.size(); ++i) t.shape[i] = shape[i];
    for (int i = (int)shape.size() - 1; i >= 0; --i) { t.stride[i] = acc; acc *= shape[i]; }
    return t;
}
static RadTensor OFFS(RadTensor t, int64_t rows) {   /* a row slice of a rank-2 (or rank-1) tensor */
    t.data = (uint8_t*)t.data + rows * t.stride[0] * (t.dtype == RAD_I32 || t.dtype == RAD_F32 ? 4 : 2);
    return t;
}
static RadParam PI(const char* k, long long v) { RadParam p; std::memset(&p, 0, sizeof(p)); p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
static RadParam PS(const char* k, const char* v) { RadParam p; std::memset(&p, 0, sizeof(p)); p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }
static RadParam PF(const char* k, double v) { RadParam p; std::memset(&p, 0, sizeof(p)); p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }
static uint16_t h_to_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint64_t g_rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd() { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17; return g_rs; }
static float frand() { return (float)((rnd() >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; }
struct Call { std::vector<RadTensor> t; std::vector<RadParam> p; RadArgs a; void fix() { std::memset(&a, 0, sizeof(a)); a.t = t.data(); a.n_t = (int)t.size(); a.p = p.data(); a.n_p = (int)p.size(); a.world_size = 1; a.wgp_count = 32; } };

int main(int argc, char** argv) {
    int S = 16, bpr = 3, ctx = 8192, ratio = 4, topk = 512, iters = 200, coldmb = 0, pieces = 1, K = 10, skipdsk = 0, decpins = 0;
    std::vector<int> dxsf;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto nx = [&]() { return i + 1 < argc ? argv[++i] : (char*)"0"; };
        if (k == "--seqs") S = std::atoi(nx());
        else if (k == "--bpr") bpr = std::atoi(nx());
        else if (k == "--ctx") ctx = std::atoi(nx());
        else if (k == "--ratio") ratio = std::atoi(nx());
        else if (k == "--topk") topk = std::atoi(nx());
        else if (k == "--iters") iters = std::atoi(nx());
        else if (k == "--cold") coldmb = std::atoi(nx());
        else if (k == "--pieces") pieces = std::atoi(nx());
        else if (k == "--k") K = std::atoi(nx());
        else if (k == "--dxs") { std::string v = nx(); size_t q = 0; while (q < v.size()) { size_t e = v.find(',', q); if (e == std::string::npos) e = v.size(); dxsf.push_back(std::atoi(v.substr(q, e - q).c_str())); q = e + 1; } }
        else if (k == "--skip-dsk") skipdsk = 1;
        else if (k == "--decpins") decpins = 1;
        else { std::fprintf(stderr, "unknown %s\n", k.c_str()); return 1; }
    }
    const int H = 16, D = 512, ROT = 64, OFF = D - ROT, HD = H * D, win = 128, bs = 64, cbs = 64;
    const int M = S * bpr, used = ctx + bpr, nwbt = (used + bs - 1) / bs, nblk = S * nwbt + 8;
    const int ncomp = used / ratio;                                     /* compressed entries a sequence */
    const int epb = cbs / ratio, ncbt = (ncomp + epb - 1) / epb, ncblk = S * ncbt + 8;
    const int nvb = 288, cslot = nvb / 2 / ratio;                      /* ds_nv4_bytes(512) = 288 */
    const int maxctx = used + 64;
    if (ncomp < topk) { std::fprintf(stderr, "ctx / ratio %d < topk %d\n", ncomp, topk); return 1; }
    std::printf("tbench: rows %d (%d sequences x %d), heads %d x %d, window %d, ratio %d, topk %d, ctx %d (%d compressed entries a sequence), iters %d, cold %d MiB, pieces %d\n",
                M, S, bpr, H, D, win, ratio, topk, ctx, ncomp, iters, coldmb, pieces);
    std::vector<uint16_t> hq((size_t)M * HD), hc((size_t)nblk * bs * D);
    for (auto& v : hq) v = h_to_bf16(frand());
    for (auto& v : hc) v = h_to_bf16(frand());
    std::vector<int32_t> bt((size_t)S * nwbt), wu(S), pos(M), cu(S + 1), cbt((size_t)S * ncbt), sel((size_t)M * topk);
    auto shuffled = [](int n) { std::vector<int32_t> p(n); for (int i = 0; i < n; ++i) p[i] = i; for (int i = n - 1; i > 0; --i) std::swap(p[i], p[(int)(rnd() % (uint64_t)(i + 1))]); return p; };
    const std::vector<int32_t> perm = shuffled(nblk), cperm = shuffled(ncblk);
    for (int s = 0; s < S; ++s) {
        for (int j = 0; j < nwbt; ++j) bt[(size_t)s * nwbt + j] = perm[(size_t)s * nwbt + j];
        for (int j = 0; j < ncbt; ++j) cbt[(size_t)s * ncbt + j] = cperm[(size_t)s * ncbt + j];
        wu[s] = used; cu[s] = s * bpr;
        /* the sequence's rows at consecutive positions; each row's top-k: a shared core + a few of its own (adjacent positions' selections overlap) */
        std::vector<int32_t> base = shuffled(ncomp);
        for (int r = 0; r < bpr; ++r) {
            const int m = s * bpr + r;
            pos[m] = used - bpr + r;
            std::vector<int32_t> pick(base.begin(), base.begin() + topk);
            for (int q = 0; q < topk / 16; ++q) pick[(size_t)(rnd() % (uint64_t)topk)] = base[(size_t)(topk + (rnd() % (uint64_t)(ncomp - topk)))];
            std::sort(pick.begin(), pick.end()); pick.erase(std::unique(pick.begin(), pick.end()), pick.end());
            while ((int)pick.size() < topk) { const int32_t x = base[(size_t)(rnd() % (uint64_t)ncomp)]; if (!std::binary_search(pick.begin(), pick.end(), x)) { pick.push_back(x); std::sort(pick.begin(), pick.end()); } }
            for (int j = 0; j < topk; ++j) sel[(size_t)m * topk + j] = pick[(size_t)j];
        }
    }
    cu[S] = M;
    std::vector<float> sink(H), cs((size_t)maxctx * ROT);
    for (auto& v : sink) v = frand();
    for (int p = 0; p < maxctx; ++p)
        for (int i = 0; i < ROT / 2; ++i) {
            const double th = p * std::pow(10000.0, -2.0 * i / ROT);
            cs[(size_t)p * ROT + i] = (float)std::cos(th);
            cs[(size_t)p * ROT + ROT / 2 + i] = (float)std::sin(th);
        }
    void *dq, *dc, *dbt, *dwu, *dpos, *dcu, *dsink, *dcs, *dout, *dcc, *dcbt, *dsel, *dg, *dx, *dpage, *dcold = nullptr;
    const size_t ob = (size_t)M * HD * 2, ccb = (size_t)ncblk * cbs * cslot * 2, gb = (size_t)M * topk * D * 2;
    CK(hipMalloc(&dq, ob)); CK(hipMalloc(&dc, hc.size() * 2)); CK(hipMalloc(&dbt, bt.size() * 4)); CK(hipMalloc(&dwu, wu.size() * 4));
    CK(hipMalloc(&dpos, pos.size() * 4)); CK(hipMalloc(&dcu, cu.size() * 4)); CK(hipMalloc(&dsink, sink.size() * 4));
    CK(hipMalloc(&dcs, cs.size() * 4)); CK(hipMalloc(&dout, ob)); CK(hipMalloc(&dcc, ccb)); CK(hipMalloc(&dcbt, cbt.size() * 4));
    CK(hipMalloc(&dsel, sel.size() * 4)); CK(hipMalloc(&dg, gb));
    if (coldmb > 0) CK(hipMalloc(&dcold, (size_t)coldmb << 20));
    CK(hipMemcpy(dq, hq.data(), ob, hipMemcpyHostToDevice)); CK(hipMemcpy(dc, hc.data(), hc.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dbt, bt.data(), bt.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dwu, wu.data(), wu.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dpos, pos.data(), pos.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dcu, cu.data(), cu.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dsink, sink.data(), sink.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dcs, cs.data(), cs.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dcbt, cbt.data(), cbt.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dsel, sel.data(), sel.size() * 4, hipMemcpyHostToDevice));
    hipStream_t st; CK(hipStreamCreate(&st));
    const RadStream rs = (RadStream)st;
    auto run = [&](Call& c, int (*f)(const RadArgs*, RadStream), const char* what) {
        const int rc = f(&c.a, rs);
        if (rc != 0) { std::fprintf(stderr, "%s rc %d\n", what, rc); std::exit(3); }
    };
    /* the packed cache: every compressed entry stored by entry_store_nv4 from random bf16 (valid nvfp4 bytes); the cache viewed as
     * [entries, 1, ratio, cslot] (one entry = ratio rows of cslot slots), page = the physical entry */
    {
        const int NE = ncblk * epb;
        std::vector<uint16_t> hx((size_t)NE * D);
        for (auto& v : hx) v = h_to_bf16(frand());
        std::vector<int32_t> page(NE); for (int i = 0; i < NE; ++i) page[i] = i;
        CK(hipMalloc(&dx, hx.size() * 2)); CK(hipMalloc(&dpage, page.size() * 4));
        CK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice)); CK(hipMemcpy(dpage, page.data(), page.size() * 4, hipMemcpyHostToDevice));
        Call es; es.t = { T(dx, RAD_BF16, { NE, D }), T(dpage, RAD_I32, { NE }), T(dcc, RAD_BF16, { NE, 1, ratio, cslot }) };
        es.p = { PI("n", D), PI("block_size", ratio), PS("format", "nvfp4") }; es.fix();
        run(es, r4d_ds41_entry_store_nv4, "entry_store_nv4"); CK(hipStreamSynchronize(st));
    }
    /* the calls over rows [r0, r0 + m) (whole sequences: r0, m multiples of bpr) */
    auto attn_ts = [&](int r0, int m, void* out) {
        const int s0 = r0 / bpr, sn = m / bpr;
        RadTensor tbt = T(dbt, RAD_I32, { sn, nwbt }); tbt.data = (int32_t*)dbt + (size_t)s0 * nwbt;
        RadTensor tcbt = T(dcbt, RAD_I32, { sn, ncbt }); tcbt.data = (int32_t*)dcbt + (size_t)s0 * ncbt;
        RadTensor twu = T(dwu, RAD_I32, { sn }); twu.data = (int32_t*)dwu + s0;
        return std::vector<RadTensor>{ OFFS(T(dq, RAD_BF16, { m, HD }), r0), T(dc, RAD_BF16, { nblk, 1, bs, D }), tbt, twu,
                                       T(dcc, RAD_BF16, { ncblk, 1, cbs, cslot }), tcbt, OFFS(T(dsel, RAD_I32, { m, topk }), r0),
                                       OFFS(T(dpos, RAD_I32, { m }), r0), T(dcu, RAD_I32, { sn + 1 }), T(dsink, RAD_F32, { H }),
                                       OFFS(T(out, RAD_BF16, { m, HD }), r0) };
    };
    /* cu of a piece: its own sequences from 0 (the engine's piece cu) */
    std::vector<void*> pcu;
    auto piece_cu = [&](int m) {
        std::vector<int32_t> c(m / bpr + 1); for (size_t i = 0; i < c.size(); ++i) c[i] = (int32_t)i * bpr;
        void* d; CK(hipMalloc(&d, c.size() * 4)); CK(hipMemcpy(d, c.data(), c.size() * 4, hipMemcpyHostToDevice)); pcu.push_back(d); return d;
    };
    auto ap = [&](int m) {
        return std::vector<RadParam>{ PI("M", m), PI("heads", H), PI("dim", D), PI("window", win), PI("ratio", ratio), PI("topk", topk),
                                      PF("scale", 1.0 / std::sqrt((double)D)), PS("dtype", "bf16"), PS("latent_format", "nvfp4") };
    };
    auto ortp = [&](std::vector<RadParam> p) {
        for (auto q : { PI("rot", ROT), PI("off", OFF), PI("inverse", 1), PI("block", 32) }) p.push_back(q);
        p.push_back(PS("mode", "gptj")); p.push_back(PS("format", "fp8_e4m3")); p.push_back(PS("block_scale", "ue8m0"));
        return p;
    };
    /* piece split: equal whole-sequence pieces (64 rows / 2 = 32 + 32) */
    std::vector<std::pair<int, int>> pc;
    { const int sp = (S + pieces - 1) / pieces; for (int s = 0; s < S; s += sp) pc.push_back({ s * bpr, std::min(sp, S - s) * bpr }); }
    std::vector<Call> G(pc.size()), A(pc.size()), P(pc.size()), W(1), R(1);
    for (size_t i = 0; i < pc.size(); ++i) {
        const int r0 = pc[i].first, m = pc[i].second;
        void* c = piece_cu(m);
        RadTensor tcbt = T(dcbt, RAD_I32, { m / bpr, ncbt }); tcbt.data = (int32_t*)dcbt + (size_t)(r0 / bpr) * ncbt;
        G[i].t = { T(dcc, RAD_BF16, { ncblk, 1, cbs, cslot }), tcbt, OFFS(T(dsel, RAD_I32, { m, topk }), r0), T(c, RAD_I32, { m / bpr + 1 }),
                   OFFS(T(dg, RAD_BF16, { m, (int64_t)topk * D }), r0) };
        G[i].p = { PI("dim", D), PI("ratio", ratio), PI("topk", topk), PS("latent_format", "nvfp4") }; G[i].fix();
        A[i].t = attn_ts(r0, m, dout); A[i].t[8] = T(c, RAD_I32, { m / bpr + 1 }); A[i].t.push_back(T(dcs, RAD_F32, { maxctx, ROT }));
        A[i].t.push_back(OFFS(T(dg, RAD_BF16, { m, (int64_t)topk * D }), r0)); A[i].p = ortp(ap(m)); A[i].fix();
        P[i].t = attn_ts(r0, m, dout); P[i].t[8] = T(c, RAD_I32, { m / bpr + 1 }); P[i].t.push_back(T(dcs, RAD_F32, { maxctx, ROT }));
        P[i].p = ortp(ap(m)); P[i].fix();
    }
    W[0].t = attn_ts(0, M, dout); W[0].t[8] = T(dcu, RAD_I32, { S + 1 }); W[0].p = ap(M); W[0].fix();
    R[0].t = { T(dout, RAD_BF16, { M, HD }), T(dcs, RAD_F32, { maxctx, ROT }), T(dpos, RAD_I32, { M }) };
    R[0].p = { PI("M", M), PI("n_head", H), PI("head_dim", D), PI("rot", ROT), PI("off", OFF), PS("mode", "gptj"), PI("inverse", 1), PS("dtype", "bf16"),
               PI("block", 32), PS("format", "fp8_e4m3"), PS("scale", "ue8m0") }; R[0].fix();
    /* lever DXS's workspace as the ops' scratch (the decode band takes DXS only under the pin) */
    void* dscr; const size_t scrb = (size_t)M * H * ((win + topk + 31) / 32 * 32) * 4 + (size_t)M * H * 4 + 16 + (size_t)M * ((win + topk + 31) / 32 * 32) * 8 + 4096;
    CK(hipMalloc(&dscr, scrb));
    for (size_t i = 0; i < pc.size(); ++i) { A[i].a.scratch = dscr; A[i].a.scratch_bytes = (int64_t)scrb; P[i].a.scratch = dscr; P[i].a.scratch_bytes = (int64_t)scrb; }
    r4d_attn_dxs_pin(0);
    auto served = [&]() { for (size_t i = 0; i < pc.size(); ++i) { run(G[i], r4d_rad_ds41_latent_gather, "latent_gather"); run(A[i], r4d_rad_ds41_attn_sparse_sink_rope_roundtrip_gathered, "attn gathered"); } };
    auto gather_only = [&]() { for (size_t i = 0; i < pc.size(); ++i) run(G[i], r4d_rad_ds41_latent_gather, "latent_gather"); };
    auto attn_only = [&]() { for (size_t i = 0; i < pc.size(); ++i) run(A[i], r4d_rad_ds41_attn_sparse_sink_rope_roundtrip_gathered, "attn gathered"); };
    auto packed = [&]() { for (size_t i = 0; i < pc.size(); ++i) run(P[i], r4d_rad_ds41_attn_sparse_sink_rope_roundtrip, "attn packed"); };
    void* dws; CK(hipMalloc(&dws, (size_t)r4d_attn_skw_ws(M, H, win + topk)));
    auto skwr = [&]() { const int rc = r4d_attn_skw(&W[0].a, rs, dws); if (rc) { std::fprintf(stderr, "skw rc %d\n", rc); std::exit(3); } run(R[0], r4d_rad_rope_rows_roundtrip, "rope_rows_roundtrip"); };
    auto wmma = [&]() { r4d_attn_wm_force(1); run(W[0], r4d_rad_ds41_attn_sparse_sink, "attn wmma"); r4d_attn_wm_force(0); run(R[0], r4d_rad_rope_rows_roundtrip, "rope_rows_roundtrip"); };
    /* bytes */
    std::vector<uint16_t> h0(ob / 2), h1(ob / 2), h2(ob / 2), h3(ob / 2);
    auto grab = [&](std::vector<uint16_t>& h) { CK(hipStreamSynchronize(st)); CK(hipMemcpy(h.data(), dout, ob, hipMemcpyDeviceToHost)); };
    served(); grab(h0); packed(); grab(h1); wmma(); grab(h2); wmma(); grab(h3);
    long d01 = 0, d23 = 0, d02 = 0, nan0 = 0; double se = 0, sr = 0, mx = 0;
    for (size_t i = 0; i < h0.size(); ++i) {
        d01 += h0[i] != h1[i]; d23 += h2[i] != h3[i]; d02 += h0[i] != h2[i];
        const double a = bf2f(h0[i]), b = bf2f(h2[i]);
        if (!std::isfinite(a)) { ++nan0; continue; }
        se += (a - b) * (a - b); sr += a * a; mx = std::max(mx, std::fabs(a - b));
    }
    {   /* FNV-1a of the served and packed outputs: the same inputs every run (seeded), so builds compare by these */
        auto fnv = [](const std::vector<uint16_t>& h) { uint64_t x = 1469598103934665603ull; for (uint16_t v : h) { x ^= v; x *= 1099511628211ull; } return x; };
        std::printf("  hash: served %016llx packed %016llx\n", (unsigned long long)fnv(h0), (unsigned long long)fnv(h1));
    }
    void* dqf = nullptr;
    if (std::getenv("TB_QF")) {   /* lever QF: q as f32 (the bf16's values); bytes vs served */
        std::vector<float> hqf(hq.size()); for (size_t i = 0; i < hq.size(); ++i) hqf[i] = bf2f(hq[i]);
        CK(hipMalloc(&dqf, hqf.size() * 4)); CK(hipMemcpy(dqf, hqf.data(), hqf.size() * 4, hipMemcpyHostToDevice));
        std::vector<uint16_t> x1(ob / 2), x2(ob / 2);
        r4d_attn_qf(dqf, HD); CK(hipMemset(dout, 0xff, ob)); served(); grab(x1); CK(hipMemset(dout, 0xff, ob)); packed(); grab(x2); r4d_attn_qf(nullptr, 0);
        long a1 = 0, a2 = 0; for (size_t i = 0; i < x1.size(); ++i) { a1 += x1[i] != h0[i]; a2 += x2[i] != h0[i]; }
        std::printf("  QF bytes: gathered vs served %ld of %zu differ; packed (bf16 q on the NV blocks) %ld\n", a1, x1.size(), a2);
    }
    std::printf("  bytes: packed (no gather) vs served %ld of %zu differ; wmma repeat %ld differ; wmma vs served %ld differ (%.2f %%), max |d| %.3e, rms rel %.3e, non-finite in served %ld\n",
                d01, h0.size(), d23, d02, 100.0 * d02 / h0.size(), mx, std::sqrt(se / (sr > 0 ? sr : 1)), nan0);
    if (decpins) for (int c = 0; c <= 6; ++c) {   /* the decode band's forms: bytes vs the rule (all the same bits by construction) */
        std::vector<uint16_t> x1(ob / 2);
        r4d_attn_dec_pin(c); CK(hipMemset(dout, 0xff, ob)); served(); grab(x1); r4d_attn_dec_pin(-1);
        long a1 = 0; for (size_t i = 0; i < x1.size(); ++i) a1 += x1[i] != h0[i];
        std::printf("  decode form %d bytes: gathered vs served (the rule) %ld differ\n", c, a1);
    }
    for (int f : dxsf) {   /* lever DXS: the gathered (served) and the packed ops at form f, bytes vs served; repeat; sequence 0 alone */
        std::vector<uint16_t> x1(ob / 2), x2(ob / 2), x3(ob / 2);
        r4d_attn_dxs_pin(f + 1);
        CK(hipMemset(dout, 0xff, ob)); served(); grab(x1);
        CK(hipMemset(dout, 0xff, ob)); served(); grab(x2);
        CK(hipMemset(dout, 0xff, ob)); packed(); grab(x3);
        r4d_attn_dxs_pin(0);
        long a1 = 0, a2 = 0, a3 = 0;
        for (size_t i = 0; i < x1.size(); ++i) { a1 += x1[i] != h0[i]; a2 += x2[i] != x1[i]; a3 += x3[i] != h0[i]; }
        std::printf("  DXS form %d bytes: gathered vs served %ld of %zu differ; repeat %ld; packed (no gather) vs served %ld\n", f, a1, x1.size(), a2, a3);
    }
    if (!skipdsk) {   /* lever DSK: its bytes vs served / wmma, its repeat, and sequence 0's rows alone (S 1) vs in the pass */
        std::vector<uint16_t> k1(ob / 2), k2(ob / 2);
        skwr(); grab(k1); skwr(); grab(k2);
        long dr = 0, dsv = 0, dwm = 0; double se2 = 0, sr2 = 0, mx2 = 0;
        for (size_t i = 0; i < k1.size(); ++i) {
            dr += k1[i] != k2[i]; dsv += k1[i] != h0[i]; dwm += k1[i] != h2[i];
            const double a = bf2f(h0[i]), b = bf2f(k1[i]);
            if (std::isfinite(a)) { se2 += (a - b) * (a - b); sr2 += a * a; mx2 = std::max(mx2, std::fabs(a - b)); }
        }
        std::printf("  DSK bytes: repeat %ld differ; vs served %ld differ (%.2f %%), max |d| %.3e, rms rel %.3e; vs wmma %ld differ\n",
                    dr, dsv, 100.0 * dsv / k1.size(), mx2, std::sqrt(se2 / (sr2 > 0 ? sr2 : 1)), dwm);
        /* rows of sequence 0 alone */
        Call a1; a1.t = attn_ts(0, bpr, dg); void* c1 = piece_cu(bpr); a1.t[8] = T(c1, RAD_I32, { 2 }); a1.p = ap(bpr); a1.fix();
        CK(hipMemset(dg, 0, (size_t)bpr * HD * 2));
        const int rc = r4d_attn_skw(&a1.a, rs, dws); if (rc) { std::fprintf(stderr, "skw1 rc %d\n", rc); std::exit(3); }
        CK(hipStreamSynchronize(st));
        /* the pass's attention-only output for the comparison (no rope round trip) */
        std::vector<uint16_t> ha((size_t)bpr * HD), hb(ob / 2);
        CK(hipMemcpy(ha.data(), dg, ha.size() * 2, hipMemcpyDeviceToHost));
        { const int rc2 = r4d_attn_skw(&W[0].a, rs, dws); if (rc2) std::exit(3); } grab(hb);
        long d1 = 0; for (size_t i = 0; i < ha.size(); ++i) d1 += ha[i] != hb[i];
        std::printf("  DSK batch invariance: sequence 0 alone (%d rows) vs in the %d-row pass: %ld of %zu differ\n", bpr, M, d1, ha.size());
    }
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    auto cold = [&]() { if (dcold) CK(hipMemsetAsync(dcold, (int)(rnd() & 0xff), (size_t)coldmb << 20, st)); };
    auto timed = [&](const char* name, auto body) {
        std::vector<float> v;
        for (int it = 0; it < iters + 3; ++it) {
            cold();
            CK(hipEventRecord(e0, st));
            for (int k = 0; k < K; ++k) body();
            CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
            float ms; CK(hipEventElapsedTime(&ms, e0, e1));
            if (it >= 3) v.push_back(ms * 1000.0f / K);
        }
        if (std::getenv("TB_SEQ") && std::strstr(name, std::getenv("TB_SEQ"))) {   /* the iterations in order (bimodality: drift or random) */
            std::printf("  seq %s:", name);
            for (size_t i = 0; i < v.size(); ++i) std::printf(" %.0f", v[i]);
            std::printf("\n");
        }
        std::sort(v.begin(), v.end());
        std::printf("  %-44s %8.2f us  (p10 %.2f, p90 %.2f)  %.2f us a row\n", name, v[v.size() / 2], v[v.size() / 10], v[v.size() * 9 / 10], v[v.size() / 2] / M);
        return v[v.size() / 2];
    };
    for (int w = 0; w < 100; ++w) served();
    CK(hipStreamSynchronize(st));
    std::printf("timing (us a layer call, K %d back to back, median of %d); gathered rows %.1f MB, packed entries read %.1f MB\n", K, iters,
                gb / 1e6, (double)M * topk * nvb / 1e6);
    for (int rep = 0; rep < 2; ++rep) {
        timed("served: gather + attn gathered (ORT)", served);
        timed("  gather alone", gather_only);
        timed("  attn gathered alone (ORT)", attn_only);
        timed("packed: attn on the packed cache (ORT)", packed);
        if (dqf) {
            r4d_attn_qf(dqf, HD);
            timed("QF: gather + attn gathered, q as f32", served);
            timed("  QF attn gathered alone", attn_only);
            r4d_attn_qf(nullptr, 0);
            timed("  (control) gather + attn gathered", served);
        }
        if (std::getenv("TB_SKIPS")) for (int sk : { 1, 2, 3, 4, 8, 9, 11 }) {
            char nm[96];
            r4d_dec_skip(sk);
            std::snprintf(nm, sizeof(nm), "  rule, phase skip %d (timing only): attn alone", sk); timed(nm, attn_only);
            r4d_dec_skip(0);
        }
        if (decpins) for (int c = 0; c <= 6; ++c) {
            char nm[96];
            r4d_attn_dec_pin(c);
            std::snprintf(nm, sizeof(nm), "  decode form %d: attn gathered alone", c); timed(nm, attn_only);
            r4d_attn_dec_pin(-1);
        }
        for (int f : dxsf) {
            char nm[96];
            r4d_attn_dxs_pin(f + 1);
            std::snprintf(nm, sizeof(nm), "DXS form %d: gather + attn gathered (ORT)", f); timed(nm, served);
            std::snprintf(nm, sizeof(nm), "  DXS form %d attn gathered alone", f); timed(nm, attn_only);
            std::snprintf(nm, sizeof(nm), "  DXS form %d packed (no gather)", f); timed(nm, packed);
            r4d_attn_dxs_pin(0);
        }
        if (skipdsk) continue;
        timed("wmma: WMMA prefill form + rope_rows_rt", wmma);
        timed("DSK: split-key WMMA (R4D_SKW_TPC) + rope_rows_rt", skwr);
        timed("  DSK attention alone (chunks + merge)", [&]() { if (r4d_attn_skw(&W[0].a, rs, dws)) std::exit(3); });
        timed("  rope_rows_roundtrip alone", [&]() { run(R[0], r4d_rad_rope_rows_roundtrip, "rt"); });
        setenv("R4D_SKW_NOMERGE", "1", 1);
        timed("  DSK chunk kernel alone (no merge)", [&]() { if (r4d_attn_skw(&W[0].a, rs, dws)) std::exit(3); });
        unsetenv("R4D_SKW_NOMERGE");
        /* DSK-G: the chunks read the served gather's bf16 rows (no nvfp4 decode / LDS transpose in the attention) */
        auto skwg = [&]() { gather_only(); r4d_attn_skw_gathered(dg, (long)topk * D); const int rc = r4d_attn_skw(&W[0].a, rs, dws); r4d_attn_skw_gathered(nullptr, 0); if (rc) std::exit(3); run(R[0], r4d_rad_rope_rows_roundtrip, "rt"); };
        if (rep == 0 && pieces == 1) { std::vector<uint16_t> k3(ob / 2), k4(ob / 2); skwr(); grab(k3); skwg(); grab(k4); long dd = 0; for (size_t i = 0; i < k3.size(); ++i) dd += k3[i] != k4[i]; std::printf("  DSK-G bytes vs DSK (packed read): %ld differ\n", dd); }
        if (pieces == 1) timed("DSK-G: gather + split-key WMMA on bf16 rows + rt", skwg);
    }
    for (void* d : pcu) CK(hipFree(d));
    return 0;
}
