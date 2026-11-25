/* tests/r4d_emu: KVRAM (24.11.2026, core/kvram/kvram.h) -- DeepSeek-V4.1's packed latent (nvfp4) in a host-backed group:
 * the cache operand is a SLOT POOL, block b lives at res[b]'s slot when >= 0 and at the host mirror row b otherwise
 * (rad_kernel_kv_host_rows names the pool). Every libr4d form that reads the latent -- attn_sparse_sink's decode band
 * and WMMA forms, the fold d form, latent_gather + the gathered attention, latent_unpack + the unpacked attention, TSK
 * -- must give the plain cache's output BIT FOR BIT under any residency (all, none, a random half, a pool smaller than
 * the id space), and entry_store nvfp4 must write the mirror always and the slot when resident. On the host SIMT
 * emulator (r4d_ds41_sparse.hip).
 *
 * Negative controls (each must change the output / the bytes): a resident block's slot row changed; a non-resident
 * block's mirror row changed; a map entry naming another block's slot; the slot pool passed without its registration
 * (block ids read as slots). */
#include "rad_abi.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" int r4d_rad_ds41_attn_sparse_sink(const RadArgs*, RadStream);
extern "C" int r4d_rad_ds41_attn_sparse_sink_rope_roundtrip(const RadArgs*, RadStream);
extern "C" int r4d_ds41_entry_store_nv4(const RadArgs*, RadStream);
extern "C" int r4d_rad_ds41_latent_unpack(const RadArgs*, RadStream);
extern "C" int r4d_rad_ds41_latent_gather(const RadArgs*, RadStream);
extern "C" int r4d_rad_ds41_attn_sparse_sink_unpacked(const RadArgs*, RadStream);
extern "C" int r4d_rad_ds41_attn_sparse_sink_gathered(const RadArgs*, RadStream);
extern "C" int rad_kernel_kv_host_rows(const void* slots, const int32_t* res, const void* host, int64_t n_blocks, int64_t row);
extern "C" int64_t r4d_rad_ds41_attn_sparse_sink_scratch(const RadArgs*);
extern "C" long long r4d_tsk_declines();
void r4d_tsk_set(int v);
int r4d_tsk_get();

namespace {

constexpr int kD = 512, kSlots = 144, kRow = 288, kRot = 64;

RadTensor tens(const void* p, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t{};
    t.data = const_cast<void*>(p);
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.stride[i] = st;
        st *= shape[i];
    }
    return t;
}
RadParam pint(const char* k, long long v) { return { k, RAD_P_INT, v, 0, nullptr, 0.0 }; }
RadParam pf64(const char* k, double v) { return { k, RAD_P_F64, 0, 0, nullptr, v }; }
RadParam pstr(const char* k, const char* v) { return { k, RAD_P_STR, 0, 0, v, 0.0 }; }

int g_fail = 0, g_check = 0;
void expect(bool ok, const std::string& name, const char* what, long long a = 0, long long b = 0) {
    ++g_check;
    if (ok) return;
    ++g_fail;
    std::printf("FAIL %s: %s (%lld, %lld)\n", name.c_str(), what, a, b);
}

/* quant_roundtrip(fp4_e2m1, e4m3, 16) on one block of 16 (test_ds41dkv's) */
void roundtrip16(uint16_t* v) {
    static const float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(rad_bf16_to_f32(v[i])));
    amax = std::max(amax, 6.0f * 0x1p-9f);
    const float scale = rad_fp8e4m3_to_f32(rad_f32_to_fp8e4m3(amax / 6.0f));
    for (int i = 0; i < 16; ++i) {
        const float x = std::clamp(rad_bf16_to_f32(v[i]) / scale, -6.0f, 6.0f), ax = std::fabs(x);
        unsigned best = 0;
        for (unsigned c = 1; c < 8; ++c) {
            const float d = std::fabs(kMag[c] - ax), db = std::fabs(kMag[best] - ax);
            if (d < db || (d == db && (c & 1u) == 0u)) best = c;
        }
        v[i] = rad_f32_to_bf16((std::signbit(x) ? -1.0f : 1.0f) * kMag[best] * scale);
    }
}

/* test_ds41dkv's fixture: sequences, windows, the packed latent (pk, ncblk blocks of 288 B) at `ratio`, selections */
struct Fix {
    int H = 0, ratio = 1, win = 128, topk = 64, S = 0, M = 0;
    int64_t nwblk = 0, ncblk = 0, nwbt = 0, ncbt = 0, maxp = 0;
    const int bs = 16;
    std::vector<uint16_t> q, wc, cc, pk;
    std::vector<int32_t> wbt, wused, cbt, sel, pos, cu;
    std::vector<float> sink, cs;
};

int store_nv4(const uint16_t* x, int64_t W, const int32_t* page, uint16_t* cache, int64_t cache_blocks, int ratio) {
    RadTensor t[3] = { tens(x, RAD_BF16, { W, kD }), tens(page, RAD_I32, { W }),
                       tens(cache, RAD_BF16, { cache_blocks, 1, ratio, kSlots / ratio }) };
    RadParam p[5] = { pint("M", W), pint("n", kD), pint("block_size", ratio), pstr("dtype", "bf16"), pstr("format", "nvfp4") };
    RadArgs a{};
    a.t = t;
    a.n_t = 3;
    a.p = p;
    a.n_p = 5;
    return r4d_ds41_entry_store_nv4(&a, nullptr);
}

Fix make(uint32_t seed, int H, int ratio, const std::vector<std::pair<int, int>>& seqs, int topk = 64) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> pct(0, 99);
    Fix f;
    f.H = H;
    f.topk = topk;
    f.ratio = ratio;
    f.S = (int)seqs.size();
    f.cu.push_back(0);
    for (const auto& s : seqs) {
        for (int i = 0; i < s.first; ++i) f.pos.push_back(s.second - s.first + 1 + i);
        f.cu.push_back(f.cu.back() + s.first);
        f.maxp = std::max<int64_t>(f.maxp, s.second + 1);
    }
    f.M = f.cu.back();
    auto bf = [&](float sc) { return rad_f32_to_bf16(nd(rng) * sc); };
    f.q.resize((size_t)f.M * H * kD);
    for (auto& x : f.q) x = bf(0.05f);
    f.nwbt = (f.maxp + f.bs - 1) / f.bs + 1;
    f.nwblk = f.S * f.nwbt + 3;
    std::vector<int32_t> perm((size_t)f.nwblk);
    for (int64_t i = 0; i < f.nwblk; ++i) perm[(size_t)i] = (int32_t)i;
    std::shuffle(perm.begin(), perm.end(), rng);
    f.wbt.assign((size_t)(f.S * f.nwbt), -1);
    for (int s = 0; s < f.S; ++s)
        for (int64_t b = 0; b < f.nwbt; ++b) f.wbt[(size_t)(s * f.nwbt + b)] = perm[(size_t)(s * f.nwbt + b)];
    f.wc.resize((size_t)(f.nwblk * f.bs * kD));
    for (auto& x : f.wc) x = bf(1.0f);
    for (const auto& sq : seqs) f.wused.push_back((int32_t)(sq.second + 1));
    const int64_t nent = f.maxp / ratio + 1;
    f.ncbt = nent + 1;
    f.ncblk = f.S * f.ncbt + 5;
    std::vector<int32_t> cperm((size_t)f.ncblk);
    for (int64_t i = 0; i < f.ncblk; ++i) cperm[(size_t)i] = (int32_t)i;
    std::shuffle(cperm.begin(), cperm.end(), rng);
    f.cbt.assign((size_t)(f.S * f.ncbt), -1);
    for (int s = 0; s < f.S; ++s)
        for (int64_t c = 0; c < f.ncbt; ++c)
            f.cbt[(size_t)(s * f.ncbt + c)] = pct(rng) < 2 ? -1 : cperm[(size_t)(s * f.ncbt + c)];
    f.cc.resize((size_t)(f.ncblk * kD));
    for (int64_t e = 0; e < f.ncblk; ++e)
        for (int b = 0; b < kD / 16; ++b) {
            const int k = pct(rng);
            const float sc = k < 8 ? 1e-3f : k < 16 ? 0.02f : k < 18 ? 0.0f : 1.0f;
            uint16_t* v = &f.cc[(size_t)(e * kD + b * 16)];
            for (int i = 0; i < 16; ++i) v[i] = bf(sc);
            roundtrip16(v);
        }
    f.sel.assign((size_t)f.M * f.topk, -1);
    for (int m = 0; m < f.M; ++m) {
        const int64_t reach = ((int64_t)f.pos[(size_t)m] + 1) / ratio;
        std::vector<int32_t> pick;
        if (reach > 0) {
            std::uniform_int_distribution<int64_t> any(0, reach - 1);
            for (int t = 0; t < f.topk; ++t)
                if (pct(rng) < 95) pick.push_back((int32_t)any(rng));
        }
        std::sort(pick.begin(), pick.end());
        pick.erase(std::unique(pick.begin(), pick.end()), pick.end());
        for (size_t t = 0; t < pick.size(); ++t) f.sel[(size_t)m * f.topk + t] = pick[t];
    }
    f.sink.resize((size_t)H);
    for (auto& x : f.sink) x = nd(rng);
    f.cs.resize((size_t)(f.maxp + 1) * kRot);
    for (auto& x : f.cs) x = std::cos(nd(rng));
    std::vector<int32_t> page((size_t)f.ncblk);
    for (int64_t i = 0; i < f.ncblk; ++i) page[(size_t)i] = (int32_t)i;
    f.pk.assign((size_t)(f.ncblk * kSlots), 0x7777);
    if (store_nv4(f.cc.data(), f.ncblk, page.data(), f.pk.data(), f.ncblk, f.ratio) != RAD_OK)
        std::printf("FAIL entry_store nvfp4 refused\n");
    return f;
}

/* A host-backed copy of the fixture's packed cache: `slots` blocks of slot pool, the mirror (= pk's bytes), res. */
struct Hb {
    int64_t n_slots = 0;
    std::vector<uint16_t> pool;          /* [n_slots][kSlots] bf16 slots: the card's slot cache */
    std::vector<unsigned char> mirror;   /* [ncblk][288] */
    std::vector<int32_t> res;            /* [ncblk] */
};
/* residency: `mode` 0 none, 1 all (n_slots = ncblk, a shuffled placement), 2 a random half (slots = ncblk / 2 + 1) */
Hb make_hb(const Fix& f, int mode, uint32_t seed) {
    Hb h;
    std::mt19937 rng(seed);
    h.n_slots = mode == 1 ? f.ncblk : mode == 2 ? f.ncblk / 2 + 1 : 7;
    h.pool.assign((size_t)(h.n_slots * kSlots), 0x6b6b);   /* a non-resident slot's bytes must never be read */
    h.mirror.resize((size_t)(f.ncblk * kRow));
    std::memcpy(h.mirror.data(), f.pk.data(), (size_t)(f.ncblk * kRow));
    h.res.assign((size_t)f.ncblk, -1);
    std::vector<int32_t> sl((size_t)h.n_slots);
    for (int64_t s = 0; s < h.n_slots; ++s) sl[(size_t)s] = (int32_t)s;
    std::shuffle(sl.begin(), sl.end(), rng);
    std::vector<int32_t> blocks((size_t)f.ncblk);
    for (int64_t b = 0; b < f.ncblk; ++b) blocks[(size_t)b] = (int32_t)b;
    std::shuffle(blocks.begin(), blocks.end(), rng);
    const int64_t take = mode == 0 ? 0 : std::min<int64_t>(h.n_slots, mode == 1 ? f.ncblk : f.ncblk / 2);
    for (int64_t i = 0; i < take; ++i) {
        const int32_t b = blocks[(size_t)i], s = sl[(size_t)i];
        h.res[(size_t)b] = s;
        std::memcpy(h.pool.data() + (size_t)s * kSlots, f.pk.data() + (size_t)b * kSlots, kRow);
    }
    return h;
}
void reg(Hb& h, int64_t ncblk) {
    expect(rad_kernel_kv_host_rows(nullptr, nullptr, nullptr, 0, 0) == 0, "kvhb", "clear refused");
    expect(rad_kernel_kv_host_rows(h.pool.data(), h.res.data(), h.mirror.data(), ncblk, kRow) == 0, "kvhb", "register refused");
}

struct View { int r0 = 0, n = 0; };
/* attn_sparse_sink (or the fold d form) over `cache` ([blocks][kSlots]); `extra` = unpacked / gathered rows */
int attn(RadLaunchFn fn, const Fix& f, const View& v, const uint16_t* cache, int64_t blocks, bool fold, uint16_t* out,
         const RadTensor* extra) {
    std::vector<RadTensor> t = {
        tens(f.q.data() + (size_t)v.r0 * f.H * kD, RAD_BF16, { v.n, (int64_t)f.H * kD }),
        tens(f.wc.data(), RAD_BF16, { f.nwblk, 1, f.bs, kD }),
        tens(f.wbt.data(), RAD_I32, { f.S, f.nwbt }),
        tens(f.wused.data(), RAD_I32, { f.S }),
        tens(cache, RAD_BF16, { blocks, 1, f.ratio, kSlots / f.ratio }),
        tens(f.cbt.data(), RAD_I32, { f.S, f.ncbt }),
        tens(f.sel.data() + (size_t)v.r0 * f.topk, RAD_I32, { v.n, f.topk }),
        tens(f.pos.data() + v.r0, RAD_I32, { v.n }),
        tens(f.cu.data(), RAD_I32, { f.S + 1 }),
        tens(f.sink.data(), RAD_F32, { f.H }),
        tens(out, RAD_BF16, { v.n, (int64_t)f.H * kD }),
    };
    std::vector<RadParam> p = { pint("M", v.n), pint("heads", f.H), pint("dim", kD), pint("window", f.win),
                                pint("ratio", f.ratio), pint("topk", f.topk), pf64("scale", 1.0 / std::sqrt((double)kD)),
                                pstr("dtype", "bf16"), pstr("latent_format", "nvfp4") };
    if (fold) {
        t.push_back(tens(f.cs.data(), RAD_F32, { f.maxp + 1, kRot }));
        p.push_back(pint("rot", kRot));
        p.push_back(pint("off", kD - kRot));
        p.push_back(pstr("mode", "gptj"));
        p.push_back(pint("inverse", 1));
        p.push_back(pint("block", 32));
        p.push_back(pstr("format", "fp8_e4m3"));
        p.push_back(pstr("block_scale", "ue8m0"));
    }
    if (extra) t.push_back(*extra);
    RadArgs a{};
    a.t = t.data();
    a.n_t = (int)t.size();
    a.p = p.data();
    a.n_p = (int)p.size();
    /* the op's scratch at the band's upper bound (TSK's chunk partials: without it TSK declines) */
    std::vector<RadParam> p48 = p;
    p48[0] = pint("M", 48);
    RadArgs s48{};
    s48.p = p48.data();
    s48.n_p = (int)p48.size();
    const int64_t need = std::max<int64_t>(0, r4d_rad_ds41_attn_sparse_sink_scratch(&s48));
    std::vector<uint8_t> scr((size_t)need + 64, 0);
    a.scratch = need > 0 ? (void*)(((uintptr_t)scr.data() + 15) & ~(uintptr_t)15) : nullptr;
    a.scratch_bytes = need;
    return fn(&a, nullptr);
}
int gather(const Fix& f, const View& v, const uint16_t* cache, int64_t blocks, uint16_t* g, int64_t pitch) {
    RadTensor t[5] = { tens(cache, RAD_BF16, { blocks, 1, f.ratio, kSlots / f.ratio }),
                       tens(f.cbt.data(), RAD_I32, { f.S, f.ncbt }),
                       tens(f.sel.data() + (size_t)v.r0 * f.topk, RAD_I32, { v.n, f.topk }),
                       tens(f.cu.data(), RAD_I32, { f.S + 1 }), tens(g, RAD_BF16, { v.n, pitch }) };
    RadParam p[5] = { pint("M", v.n), pint("dim", kD), pint("ratio", f.ratio), pint("topk", f.topk),
                      pstr("latent_format", "nvfp4") };
    RadArgs a{};
    a.t = t;
    a.n_t = 5;
    a.p = p;
    a.n_p = 5;
    return r4d_rad_ds41_latent_gather(&a, nullptr);
}
int unpack(const Fix& f, const View& v, const uint16_t* cache, int64_t blocks, uint16_t* u, int64_t rows, int64_t w) {
    RadTensor t[5] = { tens(cache, RAD_BF16, { blocks, 1, f.ratio, kSlots / f.ratio }),
                       tens(f.cbt.data(), RAD_I32, { f.S, f.ncbt }), tens(f.pos.data() + v.r0, RAD_I32, { v.n }),
                       tens(f.cu.data(), RAD_I32, { f.S + 1 }), tens(u, RAD_BF16, { rows, w }) };
    RadParam p[4] = { pint("M", v.n), pint("dim", kD), pint("ratio", f.ratio), pstr("latent_format", "nvfp4") };
    RadArgs a{};
    a.t = t;
    a.n_t = 5;
    a.p = p;
    a.n_p = 4;
    return r4d_rad_ds41_latent_unpack(&a, nullptr);
}
int64_t ndiff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    int64_t d = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) d += a[i] != b[i];
    return d;
}

/* The forms' outputs over a cache (pk or a registered slot pool), concatenated: plain, fold d, latent_gather's rows +
 * the gathered attention, latent_unpack's rows + the unpacked attention. */
std::vector<uint16_t> forms(const Fix& f, const View& v, const uint16_t* cache, int64_t blocks, const std::string& name) {
    const size_t no = (size_t)v.n * f.H * kD;
    std::vector<uint16_t> all;
    std::vector<uint16_t> o(no, 0x5555);
    expect(attn(r4d_rad_ds41_attn_sparse_sink, f, v, cache, blocks, false, o.data(), nullptr) == RAD_OK, name, "attn");
    all.insert(all.end(), o.begin(), o.end());
    std::fill(o.begin(), o.end(), 0x5151);
    expect(attn(r4d_rad_ds41_attn_sparse_sink_rope_roundtrip, f, v, cache, blocks, true, o.data(), nullptr) == RAD_OK, name,
           "attn fold d");
    all.insert(all.end(), o.begin(), o.end());
    if (v.n <= 48) {
        const int64_t pitch = (int64_t)f.topk * kD;
        std::vector<uint16_t> gbuf((size_t)(v.n * pitch + 8), 0x4444);
        uint16_t* g = (uint16_t*)(((uintptr_t)gbuf.data() + 15) & ~(uintptr_t)15);
        for (int64_t i = 0; i < v.n * pitch; ++i) g[i] = 0x4444;
        expect(gather(f, v, cache, blocks, g, pitch) == RAD_OK, name, "latent_gather");
        all.insert(all.end(), g, g + v.n * pitch);
        const RadTensor gt = tens(g, RAD_BF16, { v.n, pitch });
        std::fill(o.begin(), o.end(), 0x5252);
        expect(attn(r4d_rad_ds41_attn_sparse_sink_gathered, f, v, cache, blocks, false, o.data(), &gt) == RAD_OK, name,
               "attn gathered");
        all.insert(all.end(), o.begin(), o.end());
    } else {
        const int64_t rows = v.n, w = 32 * kD;
        std::vector<uint16_t> ubuf((size_t)(rows * w + 8), 0x4444);
        uint16_t* u = (uint16_t*)(((uintptr_t)ubuf.data() + 15) & ~(uintptr_t)15);
        for (int64_t i = 0; i < rows * w; ++i) u[i] = 0x4444;
        expect(unpack(f, v, cache, blocks, u, rows, w) == RAD_OK, name, "latent_unpack");
        all.insert(all.end(), u, u + rows * w);
        const RadTensor ut = tens(u, RAD_BF16, { rows, w });
        std::fill(o.begin(), o.end(), 0x5353);
        expect(attn(r4d_rad_ds41_attn_sparse_sink_unpacked, f, v, cache, blocks, false, o.data(), &ut) == RAD_OK, name,
               "attn unpacked");
        all.insert(all.end(), o.begin(), o.end());
    }
    return all;
}

/* a selection of view row 0 that is valid: its block id */
int32_t selected_block(const Fix& f, const View& v, int which) {
    int seen = 0;
    for (int j = 0; j < f.topk; ++j) {
        const int32_t c = f.sel[(size_t)v.r0 * f.topk + j];
        if (c < 0 || c >= f.ncbt) continue;
        int s = 0;
        while (s + 1 < f.S && f.cu[(size_t)s + 1] <= v.r0) ++s;
        const int32_t b = f.cbt[(size_t)(s * f.ncbt + c)];
        if (b < 0) continue;
        if (seen++ == which) return b;
    }
    return -1;
}

void case_forms(const std::string& name, const Fix& f, const View& v) {
    const std::vector<uint16_t> ref = forms(f, v, f.pk.data(), f.ncblk, name + " (plain)");
    int64_t nz = 0;
    for (uint16_t x : ref) nz += (x & 0x7fffu) != 0 && x != 0x4444;
    expect(nz > (int64_t)ref.size() / 4, name, "the plain outputs are mostly zero", nz, (long long)ref.size());
    for (int mode : { 0, 1, 2 }) {
        Hb h = make_hb(f, mode, 1000 + (uint32_t)mode);
        reg(h, f.ncblk);
        const std::string nm = name + (mode == 0 ? " / none resident" : mode == 1 ? " / all resident" : " / half resident");
        const std::vector<uint16_t> got = forms(f, v, h.pool.data(), h.n_slots, nm);
        const int64_t d = ndiff(ref, got);
        expect(got.size() == ref.size() && d == 0, nm, "a form over the host-backed cache differs from the plain cache", d,
               (long long)ref.size());
        std::printf("%-70s %zu output values, differ %lld\n", nm.c_str(), ref.size(), (long long)d);
        /* negative controls on the half / all states */
        if (mode == 2 || mode == 1) {
            const int32_t b = selected_block(f, v, 0);
            expect(b >= 0, nm, "no selected block to mutate");
            if (b < 0) continue;
            const int32_t s = h.res[(size_t)b];
            unsigned char* row = s >= 0 ? (unsigned char*)(h.pool.data() + (size_t)s * kSlots) : h.mirror.data() + (size_t)b * kRow;
            const std::vector<unsigned char> keep(row, row + kRow);
            for (int k = 0; k < 64; ++k) row[k] ^= 0x22;   /* codes of the first values */
            const int64_t dm = ndiff(ref, forms(f, v, h.pool.data(), h.n_slots, nm + " (mutated)"));
            expect(dm > 0, nm, s >= 0 ? "a changed RESIDENT slot row did not change the output" : "a changed MIRROR row did not change the output", dm, 0);
            std::memcpy(row, keep.data(), kRow);
            /* the other copy of the same block changed: never read, so no change */
            unsigned char* other = s >= 0 ? h.mirror.data() + (size_t)b * kRow : nullptr;
            if (other) {
                const std::vector<unsigned char> k2(other, other + kRow);
                for (int k = 0; k < 64; ++k) other[k] ^= 0x22;
                const int64_t du = ndiff(ref, forms(f, v, h.pool.data(), h.n_slots, nm + " (mirror of a resident block)"));
                expect(du == 0, nm, "the mirror row of a RESIDENT block was read", du, 0);
                std::memcpy(other, k2.data(), kRow);
            }
            /* a stale map: b names another resident block's slot */
            int32_t b2 = -1;
            for (int64_t x = 0; x < f.ncblk && b2 < 0; ++x)
                if (x != b && h.res[(size_t)x] >= 0 &&
                    std::memcmp(h.pool.data() + (size_t)h.res[(size_t)x] * kSlots, f.pk.data() + (size_t)b * kSlots, kRow))
                    b2 = (int32_t)x;
            if (b2 >= 0) {
                const int32_t was = h.res[(size_t)b];
                h.res[(size_t)b] = h.res[(size_t)b2];
                const int64_t ds = ndiff(ref, forms(f, v, h.pool.data(), h.n_slots, nm + " (stale map)"));
                expect(ds > 0, nm, "a map entry naming another block's slot did not change the output", ds, 0);
                h.res[(size_t)b] = was;
            }
        }
        if (mode == 1) {   /* the slot pool without its registration: block ids read as slots of a shuffled pool */
            expect(rad_kernel_kv_host_rows(nullptr, nullptr, nullptr, 0, 0) == 0, nm, "clear refused");
            const int64_t du = ndiff(ref, forms(f, v, h.pool.data(), h.n_slots, nm + " (unregistered)"));
            expect(du > 0, nm, "the unregistered slot pool gave the plain output (the map is not what made it equal)", du, 0);
        }
        expect(rad_kernel_kv_host_rows(nullptr, nullptr, nullptr, 0, 0) == 0, nm, "clear refused");
    }
}

/* entry_store nvfp4 into a registered slot pool: the mirror always, the slot when resident, nothing else */
void case_store(const std::string& name, uint32_t seed) {
    const Fix f = make(seed, 4, 2, { { 1, 600 } });
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int64_t W = 40;
    std::vector<uint16_t> x((size_t)(W * kD));
    for (auto& v : x) v = rad_f32_to_bf16(nd(rng));
    for (int64_t i = 0; i < W * kD; i += 16) roundtrip16(&x[(size_t)i]);
    std::vector<int32_t> page((size_t)W);
    std::vector<int32_t> ids((size_t)f.ncblk);
    for (int64_t i = 0; i < f.ncblk; ++i) ids[(size_t)i] = (int32_t)i;
    std::shuffle(ids.begin(), ids.end(), rng);
    for (int64_t w = 0; w < W; ++w) page[(size_t)w] = ids[(size_t)w];
    /* the plain store */
    std::vector<uint16_t> plain = f.pk;
    expect(store_nv4(x.data(), W, page.data(), plain.data(), f.ncblk, f.ratio) == RAD_OK, name, "plain store");
    for (int mode : { 0, 2, 1 }) {
        Hb h = make_hb(f, mode, 77 + (uint32_t)mode);
        const std::vector<uint16_t> pool0 = h.pool;
        reg(h, f.ncblk);
        expect(store_nv4(x.data(), W, page.data(), h.pool.data(), h.n_slots, f.ratio) == RAD_OK, name, "host-backed store");
        int64_t mirror_bad = 0, slot_bad = 0, slot_touched = 0;
        for (int64_t b = 0; b < f.ncblk; ++b) {
            mirror_bad += std::memcmp(h.mirror.data() + b * kRow, plain.data() + (size_t)b * kSlots, kRow) != 0;
            const int32_t s = h.res[(size_t)b];
            if (s >= 0) slot_bad += std::memcmp(h.pool.data() + (size_t)s * kSlots, plain.data() + (size_t)b * kSlots, kRow) != 0;
        }
        for (int64_t s = 0; s < h.n_slots; ++s) {
            bool held = false;
            for (int64_t b = 0; b < f.ncblk && !held; ++b) held = h.res[(size_t)b] == s;
            if (!held) slot_touched += std::memcmp(h.pool.data() + (size_t)s * kSlots, pool0.data() + (size_t)s * kSlots, kRow) != 0;
        }
        const std::string nm = name + (mode == 0 ? " / none resident" : mode == 1 ? " / all resident" : " / half resident");
        expect(mirror_bad == 0, nm, "a mirror row is not the plain store's", mirror_bad, f.ncblk);
        expect(slot_bad == 0, nm, "a resident slot is not the plain store's", slot_bad, 0);
        expect(slot_touched == 0, nm, "a slot no block holds was written", slot_touched, 0);
        std::printf("%-70s %lld blocks: mirror rows differ %lld, resident slots differ %lld, free slots written %lld\n",
                    nm.c_str(), (long long)f.ncblk, (long long)mirror_bad, (long long)slot_bad, (long long)slot_touched);
        expect(rad_kernel_kv_host_rows(nullptr, nullptr, nullptr, 0, 0) == 0, nm, "clear refused");
    }
    /* refusals */
    expect(rad_kernel_kv_host_rows((void*)&page, nullptr, nullptr, 1, 288) != 0, name, "a registration with no map was taken");
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    if (!std::getenv("RADIANCE_DS41_TSK")) {   /* g_tsk is read at load (test_ds41tsk's rule): 0 = sized, off */
        setenv("RADIANCE_DS41_TSK", "0", 1);
        execv(argv[0], argv);
    }
    case_store("store nvfp4", 11);
    {   /* the decode band (<= 48 rows): the scalar decode kernels, the gathered form, TSK */
        const Fix f = make(21, 16, 1, { { 3, 2047 }, { 5, 3500 } }, 512);
        case_forms("decode band, 8 rows, ratio 1, topk 512", f, { 0, 8 });
        r4d_tsk_set(1);
        expect(r4d_tsk_get() == 1, "tsk", "ds41_tsk 1 not applied", r4d_tsk_get(), 1);
        const long long d0 = r4d_tsk_declines();
        case_forms("decode band + TSK, 8 rows, ratio 1, topk 512", f, { 0, 8 });
        expect(r4d_tsk_declines() == d0, "tsk", "TSK declined a launch (its form was not the one tested)", r4d_tsk_declines() - d0, 0);
        r4d_tsk_set(0);
    }
    {
        const Fix f = make(22, 16, 2, { { 1, 3000 } }, 512);
        case_forms("decode band, 1 row, ratio 2, topk 512", f, { 0, 1 });
    }
    {   /* the WMMA form (> 48 rows) and latent_unpack */
        const Fix f = make(23, 16, 2, { { 64, 3071 } }, 128);
        case_forms("WMMA, 64 rows, ratio 2, topk 128", f, { 0, 64 });
    }
    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "OK", g_check, g_fail);
    return g_fail ? 1 : 0;
}
