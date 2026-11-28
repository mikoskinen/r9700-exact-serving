/* tests/r4d_emu: KVIX (28.11.2026) -- DeepSeek-V4.1's index keys (mxfp4, 80 B an entry) in a HOST-BACKED group
 * (rad_kv_group_host_backed_all): the index cache operand is a SLOT POOL, block b lives at res[b]'s slot when >= 0 and at the
 * host mirror row b otherwise (rad_kernel_kv_host_rows names the pool). Every libr4d form of index_score -- the scalar decode
 * band, the kept kernel, the WMMA forms (decode band under ix_lds bit 1, prefill heights), BFR / MXU (bits 2 / 3), the LDS forms
 * (bit 0, bit 4 LDSM, bit 5 its 64-entry spans) -- must give the plain cache's scores BIT FOR BIT under any residency (all, none,
 * a random half, a pool smaller than the id space), and entry_store mxfp4 must write the mirror always and the slot when
 * resident. On the host SIMT emulator (r4d_ds41_sparse.hip).
 *
 * Negative controls (each must change the scores / the bytes): a resident block's slot row changed; a non-resident block's
 * mirror row changed; the slot pool passed without its registration (block ids read as slots). */
#include "rad_abi.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" int r4d_rad_ds41_index_score(const RadArgs*, RadStream);
extern "C" int r4d_ds41_entry_store_mx4(const RadArgs*, RadStream);
extern "C" int rad_kernel_kv_host_rows(const void* slots, const int32_t* res, const void* host, int64_t n_blocks, int64_t row);
void r4d_ix_lds_set(int v);

namespace {

constexpr int kDim = 128;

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
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
int64_t keep_words(int64_t width, int64_t block) { return ((width + block - 1) / block + 31) / 32; }

/* A step: sequences of rows ending at given positions, their paged index caches (one entry a
 * block of `ratio` slots, as deepseek41's index groups), the candidate layer's query and head
 * weights (q2, w2) and the scoring layer's (q, w). */
struct Fix {
    int H = 0, ratio = 1, S = 0, M = 0;
    int64_t C = 0, nblk = 0, nbt = 0;
    std::vector<uint16_t> q, w, q2, w2, kc;
    std::vector<int32_t> bt, pos, cu;
};

Fix make(uint32_t seed, int H, int ratio, const std::vector<std::pair<int, int64_t>>& seqs) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> pct(0, 9999);
    Fix f;
    f.H = H;
    f.ratio = ratio;
    f.S = (int)seqs.size();
    f.cu.push_back(0);
    std::vector<int64_t> ents;
    for (const auto& s : seqs) {
        for (int i = 0; i < s.first; ++i) f.pos.push_back((int32_t)(s.second - s.first + 1 + i));
        f.cu.push_back(f.cu.back() + s.first);
        ents.push_back((s.second + 1) / ratio);
        f.C = std::max<int64_t>(f.C, (s.second + 1) / ratio);
        f.nbt = std::max<int64_t>(f.nbt, (s.second + 1) / ratio + 2);
    }
    f.M = f.cu.back();
    int64_t total = 0;
    for (int64_t e : ents) total += e;
    f.nblk = total + 7;
    /* every entry its own block, the blocks shuffled over the cache; 0.05 % unmapped */
    std::vector<int32_t> perm((size_t)f.nblk);
    for (int64_t i = 0; i < f.nblk; ++i) perm[(size_t)i] = (int32_t)i;
    std::shuffle(perm.begin(), perm.end(), rng);
    f.bt.assign((size_t)f.S * f.nbt, -1);
    int64_t used = 0;
    for (int s = 0; s < f.S; ++s)
        for (int64_t j = 0; j < ents[(size_t)s]; ++j)
            f.bt[(size_t)s * f.nbt + j] = pct(rng) < 5 ? -1 : perm[(size_t)used++];
    auto bf = [&] { return rad_f32_to_bf16(nd(rng)); };
    f.kc.resize((size_t)f.nblk * kDim);
    for (auto& v : f.kc) v = bf();
    /* exact ties: 1 % of a sequence's entries hold the previous entry's key */
    for (int s = 0; s < f.S; ++s)
        for (int64_t j = 1; j < ents[(size_t)s]; ++j) {
            const int32_t a = f.bt[(size_t)s * f.nbt + j - 1], b = f.bt[(size_t)s * f.nbt + j];
            if (a >= 0 && b >= 0 && pct(rng) < 100)
                std::memcpy(&f.kc[(size_t)b * kDim], &f.kc[(size_t)a * kDim], kDim * 2);
        }
    for (auto* v : { &f.q, &f.q2 }) {
        v->resize((size_t)f.M * H * kDim);
        for (auto& x : *v) x = bf();
    }
    for (auto* v : { &f.w, &f.w2 }) {
        v->resize((size_t)f.M * H);
        for (auto& x : *v) x = bf();
    }
    return f;
}

/* index_score of plane rows from step row `part * plane` (part < 0: the whole step), optionally
 * restricted to `keep` ([krows, KW] for the plane's rows). */
constexpr int kMx4Slots = 40;   /* a packed 128-value key: 80 bytes */
int score(RadLaunchFn fn, const Fix& f, bool second, int64_t plane, int part, const int32_t* keep,
          int64_t krows, int block, float* out, const uint16_t* packed = nullptr) {
    RadTensor t[8] = {
        tens(second ? f.q2.data() : f.q.data(), RAD_BF16, { f.M, (int64_t)f.H * kDim }),
        tens(second ? f.w2.data() : f.w.data(), RAD_BF16, { f.M, f.H }),
        packed ? tens(packed, RAD_BF16, { f.nblk, 1, f.ratio, kMx4Slots / f.ratio })
               : tens(f.kc.data(), RAD_BF16, { f.nblk, 1, f.ratio, kDim / f.ratio }),
        tens(f.bt.data(), RAD_I32, { f.S, f.nbt }),
        tens(f.pos.data(), RAD_I32, { f.M }),
        tens(f.cu.data(), RAD_I32, { f.S + 1 }),
        tens(out, RAD_F32, { plane, f.C }),
        keep ? tens(keep, RAD_I32, { krows, keep_words(f.C, block) }) : RadTensor{},
    };
    std::vector<RadParam> p = { pint("M", plane), pint("heads", f.H), pint("dim", kDim),
                                pint("ratio", f.ratio), pint("width", f.C),
                                pf64("wscale", 1.0 / std::sqrt((double)kDim * f.H)), pstr("dtype", "bf16") };
    if (part >= 0) p.push_back(pint("row_part", part));
    if (keep) p.push_back(pint("block", block));
    if (packed) p.push_back(pstr("key_format", "mxfp4"));
    RadArgs a{};
    a.t = t;
    a.n_t = 8;
    a.p = p.data();
    a.n_p = (int)p.size();
    return fn(&a, nullptr);
}

/* libref's index_candidates, ported: block maxima (std::max, a NaN never replaces), the newest
 * reachable block pinned to +inf, the kb best kept unless -inf, ties to the lower block. The test
 * feeds keep from here: the kernel's ds_emit takes a wave ballot in a branch that lanes past the
 * last block skip, which the card allows and the emulator reports as a divergence. */
void host_candidates(const Fix& f, const float* sc, int64_t rows, const int32_t* pos, int block, int kb,
                     int32_t* keep) {
    const int64_t C = f.C, nb = (C + block - 1) / block, KW = keep_words(C, block);
    for (int64_t m = 0; m < rows; ++m) {
        std::vector<float> bs((size_t)nb, -INFINITY);
        for (int64_t j = 0; j < C; ++j) bs[(size_t)(j / block)] = std::max(bs[(size_t)(j / block)], sc[m * C + j]);
        const int64_t reach = ((int64_t)pos[m] + 1) / f.ratio;
        if (reach >= 1 && (reach - 1) / block < nb) bs[(size_t)((reach - 1) / block)] = INFINITY;
        std::vector<int64_t> idx((size_t)nb);
        for (int64_t i = 0; i < nb; ++i) idx[(size_t)i] = i;
        const int64_t k = std::min<int64_t>(kb, nb);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int64_t x, int64_t y) {
            return bs[(size_t)x] > bs[(size_t)y] || (bs[(size_t)x] == bs[(size_t)y] && x < y);
        });
        for (int64_t w = 0; w < KW; ++w) keep[m * KW + w] = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t b = idx[(size_t)i];
            if (bs[(size_t)b] > -INFINITY) keep[m * KW + b / 32] |= (int32_t)(1u << (b % 32));
        }
    }
}

uint16_t host_mx4_bf16(unsigned c, unsigned e) {   /* the kernel's ds_mx4_bf16 */
    const unsigned m = c & 7u, sg = (c & 8u) << 12;
    if (!m) return (uint16_t)sg;
    const unsigned E = e + (m >> 1) - 1u;
    if (!E) return (uint16_t)(sg | 0x40u);
    return (uint16_t)(sg | (E << 7) | ((m & 1u) && m > 1u ? 0x40u : 0u));
}
void fp4_roundtrip_keys(Fix& f) {
    static const float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    for (int64_t blk = 0; blk < f.nblk; ++blk)
        for (int b = 0; b < kDim / 32; ++b) {
            uint16_t* v = &f.kc[(size_t)(blk * kDim + b * 32)];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(rad_bf16_to_f32(v[i])));
            amax = std::max(amax, 6.0f * 0x1p-126f);
            uint32_t u;
            const float t = amax * (1.0f / 6.0f);
            std::memcpy(&u, &t, 4);
            const int k = (int)((u >> 23) & 0xffu) - 127 + ((u & 0x7fffffu) ? 1 : 0);
            const float scale = std::ldexp(1.0f, k);
            for (int i = 0; i < 32; ++i) {
                const float x = std::clamp(rad_bf16_to_f32(v[i]) / scale, -6.0f, 6.0f);
                unsigned best = 0;
                for (unsigned c = 1; c < 8; ++c) {
                    const float d = std::fabs(kMag[c] - std::fabs(x)), db = std::fabs(kMag[best] - std::fabs(x));
                    if (d < db || (d == db && (c & 1u) == 0u)) best = c;
                }
                v[i] = rad_f32_to_bf16((std::signbit(x) ? -1.0f : 1.0f) * kMag[best] * scale);
            }
        }
}
int store_mx4(RadLaunchFn fn, const Fix& f, uint16_t* packed) {
    std::vector<int32_t> page((size_t)f.nblk);
    for (int64_t i = 0; i < f.nblk; ++i) page[(size_t)i] = (int32_t)i;
    RadTensor t[3] = { tens(f.kc.data(), RAD_BF16, { f.nblk, kDim }), tens(page.data(), RAD_I32, { f.nblk }),
                       tens(packed, RAD_BF16, { f.nblk, 1, f.ratio, kMx4Slots / f.ratio }) };
    RadParam p[5] = { pint("M", f.nblk), pint("n", kDim), pint("block_size", f.ratio), pstr("dtype", "bf16"),
                      pstr("format", "mxfp4") };
    RadArgs a{};
    a.t = t;
    a.n_t = 3;
    a.p = p;
    a.n_p = 5;
    return fn(&a, nullptr);
}

int g_fail = 0, g_check = 0;
void expect(bool ok, const std::string& name, const char* what, long long a = 0, long long b = 0) {
    ++g_check;
    if (ok) return;
    ++g_fail;
    std::printf("FAIL %s: %s (%lld, %lld)\n", name.c_str(), what, a, b);
}

constexpr int64_t kRow = 2 * kMx4Slots;   /* 80 bytes a packed key = a block's row (one entry a block) */

/* A host-backed layout of a packed cache P (nblk rows): the mirror (= P), a slot pool of n_slots rows, the map. mode 0: every
 * block resident (n_slots >= nblk), 1: none, 2: a random half (pool smaller than the id space), 3: a random few, slots permuted. */
struct Hb {
    std::vector<uint8_t> host, slots;
    std::vector<int32_t> res;
    int64_t n_slots = 0;
};
Hb layout(const std::vector<uint16_t>& P, int64_t nblk, int mode, uint32_t seed) {
    Hb h;
    std::mt19937 rng(seed);
    h.host.assign((const uint8_t*)P.data(), (const uint8_t*)P.data() + nblk * kRow);
    h.n_slots = mode == 0 ? nblk + 3 : mode == 3 ? nblk / 8 + 5 : nblk / 2 + 3;
    h.slots.assign((size_t)(h.n_slots * kRow), 0xC3);   /* never a key: a slot read for the wrong block shows */
    h.res.assign((size_t)nblk, -1);
    std::vector<int32_t> fr((size_t)h.n_slots);
    for (int64_t s = 0; s < h.n_slots; ++s) fr[(size_t)s] = (int32_t)s;
    std::shuffle(fr.begin(), fr.end(), rng);
    size_t next = 0;
    for (int64_t b = 0; b < nblk; ++b) {
        const bool want = mode == 0 || (mode == 2 && (rng() & 1u)) || (mode == 3 && rng() % 11u == 0u);
        if (!want || next >= fr.size()) continue;
        const int32_t s = fr[next++];
        h.res[(size_t)b] = s;
        std::memcpy(&h.slots[(size_t)(s * kRow)], &h.host[(size_t)(b * kRow)], (size_t)kRow);
    }
    return h;
}
int64_t resident(const Hb& h) { int64_t n = 0; for (int32_t s : h.res) n += s >= 0; return n; }

/* index_score over the slot pool as the cache operand ([n_slots, 1, ratio, 40 / ratio]) */
int score_pool(const Fix& f, const Hb& h, int64_t plane, const int32_t* keep, int block, float* out) {
    Fix g = f;
    g.nblk = h.n_slots;   /* the operand's own extent: the pool */
    return score(r4d_rad_ds41_index_score, g, false, plane, -1, keep, keep ? plane : 0, block, out, (const uint16_t*)h.slots.data());
}

int64_t differ(const std::vector<float>& a, const std::vector<float>& b) {
    int64_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += bits(a[i]) != bits(b[i]);
    return d;
}

void forms(const char* name, Fix f, int block, int kb) {
    fp4_roundtrip_keys(f);
    const int64_t M = f.M, C = f.C, KW = keep_words(C, block);
    std::vector<uint16_t> P((size_t)(f.nblk * kMx4Slots), 0);
    expect(store_mx4(r4d_ds41_entry_store_mx4, f, P.data()) == RAD_OK, name, "entry_store mxfp4 (plain)");
    std::vector<float> sc20((size_t)(M * C));
    std::vector<int32_t> keep((size_t)(M * KW), 0);
    expect(score(r4d_rad_ds41_index_score, f, true, M, -1, nullptr, 0, block, sc20.data()) == RAD_OK, name, "cand score");
    host_candidates(f, sc20.data(), M, f.pos.data(), block, kb, keep.data());
    for (int ixl : { 0, 1, 2, 6, 14, 30, 62 }) {
        r4d_ix_lds_set(ixl);
        std::vector<float> ref((size_t)(M * C)), refk((size_t)(M * C));
        expect(score(r4d_rad_ds41_index_score, f, false, M, -1, nullptr, 0, block, ref.data(), P.data()) == RAD_OK, name, "plain");
        expect(score(r4d_rad_ds41_index_score, f, false, M, -1, keep.data(), M, block, refk.data(), P.data()) == RAD_OK, name,
               "plain kept");
        int64_t live = 0;
        for (float v : ref) live += v > -INFINITY;
        for (int mode : { 0, 1, 2, 3 }) {
            Hb h = layout(P, f.nblk, mode, 1000u + (uint32_t)mode + 17u * (uint32_t)ixl);
            expect(rad_kernel_kv_host_rows(h.slots.data(), h.res.data(), h.host.data(), f.nblk, kRow) == 0, name, "register");
            std::vector<float> got((size_t)(M * C)), gotk((size_t)(M * C));
            expect(score_pool(f, h, M, nullptr, block, got.data()) == RAD_OK, name, "host-backed");
            expect(score_pool(f, h, M, keep.data(), block, gotk.data()) == RAD_OK, name, "host-backed kept");
            const int64_t d = differ(ref, got), dk = differ(refk, gotk);
            const std::string nm = std::string(name) + " ix_lds " + std::to_string(ixl) + " mode " + std::to_string(mode);
            expect(d == 0, nm, "host-backed scores differ from the plain cache's", d, (long long)ref.size());
            expect(dk == 0, nm, "host-backed kept scores differ from the plain cache's", dk, (long long)ref.size());
            /* negative controls on the mixed layout: a resident slot row / a mirror row of a non-resident block changed */
            if (mode == 2) {
                int64_t rb = -1, nb = -1;
                for (int s = 0; s < f.S && (rb < 0 || nb < 0); ++s)
                    for (int64_t j = 0; j < f.nbt; ++j) {
                        const int32_t b = f.bt[(size_t)s * f.nbt + j];
                        if (b < 0) continue;
                        if (rb < 0 && h.res[(size_t)b] >= 0) rb = b;
                        if (nb < 0 && h.res[(size_t)b] < 0) nb = b;
                    }
                Hb h1 = h, h2 = h;
                if (rb >= 0) for (int k = 0; k < 32; ++k) h1.slots[(size_t)(h1.res[(size_t)rb] * kRow + k)] ^= 0x11;
                if (nb >= 0) for (int k = 0; k < 32; ++k) h2.host[(size_t)(nb * kRow + k)] ^= 0x11;
                std::vector<float> c1((size_t)(M * C)), c2((size_t)(M * C));
                expect(rad_kernel_kv_host_rows(h1.slots.data(), h1.res.data(), h1.host.data(), f.nblk, kRow) == 0, nm, "register c1");
                expect(score_pool(f, h1, M, nullptr, block, c1.data()) == RAD_OK, nm, "ctl slot");
                expect(rad_kernel_kv_host_rows(h2.slots.data(), h2.res.data(), h2.host.data(), f.nblk, kRow) == 0, nm, "register c2");
                expect(score_pool(f, h2, M, nullptr, block, c2.data()) == RAD_OK, nm, "ctl mirror");
                expect(rb >= 0 && differ(ref, c1) > 0, nm, "control: a changed resident slot row was not seen", rb);
                expect(nb >= 0 && differ(ref, c2) > 0, nm, "control: a changed mirror row was not seen", nb);
                /* the pool without its registration: block ids read as slots */
                expect(rad_kernel_kv_host_rows(nullptr, nullptr, nullptr, 0, 0) == 0, nm, "clear");
                std::vector<float> c3((size_t)(M * C));
                (void)score_pool(f, h, M, nullptr, block, c3.data());
                expect(differ(ref, c3) > 0, nm, "control: the unregistered pool scored like the host-backed one");
                if (ixl == 0)
                    std::printf("  %-46s mode 2: controls seen (slot %lld, mirror %lld, unregistered %lld differing scores)\n", name,
                                (long long)differ(ref, c1), (long long)differ(ref, c2), (long long)differ(ref, c3));
            }
            expect(rad_kernel_kv_host_rows(nullptr, nullptr, nullptr, 0, 0) == 0, nm, "clear");
            if (ixl == 0 || mode == 2)
                std::printf("%-48s ix_lds %2d residency %d (%lld of %lld blocks in %lld slots): %lld live scores, differ %lld / kept %lld\n",
                            name, ixl, mode, (long long)resident(h), (long long)f.nblk, (long long)h.n_slots, (long long)live,
                            (long long)d, (long long)dk);
        }
    }
    r4d_ix_lds_set(0);
}

/* entry_store mxfp4 into a host-backed pool: the mirror row of every page always, the slot of a resident page, nothing else */
void writer(const char* name, Fix f) {
    fp4_roundtrip_keys(f);
    std::vector<uint16_t> P((size_t)(f.nblk * kMx4Slots), 0);
    expect(store_mx4(r4d_ds41_entry_store_mx4, f, P.data()) == RAD_OK, name, "plain store");
    std::vector<uint16_t> Z((size_t)(f.nblk * kMx4Slots), 0);
    for (int mode : { 0, 1, 2 }) {
        Hb h = layout(Z, f.nblk, mode, 77u + (uint32_t)mode);   /* zero mirror, the slots of resident blocks zero too */
        std::vector<uint8_t> slots0 = h.slots;
        expect(rad_kernel_kv_host_rows(h.slots.data(), h.res.data(), h.host.data(), f.nblk, kRow) == 0, name, "register");
        std::vector<int32_t> page((size_t)f.nblk);
        for (int64_t i = 0; i < f.nblk; ++i) page[(size_t)i] = (int32_t)i;
        RadTensor t[3] = { tens(f.kc.data(), RAD_BF16, { f.nblk, kDim }), tens(page.data(), RAD_I32, { f.nblk }),
                           tens(h.slots.data(), RAD_BF16, { h.n_slots, 1, f.ratio, kMx4Slots / f.ratio }) };
        RadParam p[5] = { pint("M", f.nblk), pint("n", kDim), pint("block_size", f.ratio), pstr("dtype", "bf16"), pstr("format", "mxfp4") };
        RadArgs a{};
        a.t = t;
        a.n_t = 3;
        a.p = p;
        a.n_p = 5;
        expect(r4d_ds41_entry_store_mx4(&a, nullptr) == RAD_OK, name, "host-backed store");
        expect(rad_kernel_kv_host_rows(nullptr, nullptr, nullptr, 0, 0) == 0, name, "clear");
        int64_t mbad = 0, sbad = 0, sother = 0;
        mbad += std::memcmp(h.host.data(), P.data(), (size_t)(f.nblk * kRow)) != 0;
        std::vector<char> used((size_t)h.n_slots, 0);
        for (int64_t b = 0; b < f.nblk; ++b) {
            const int32_t s = h.res[(size_t)b];
            if (s < 0) continue;
            used[(size_t)s] = 1;
            sbad += std::memcmp(&h.slots[(size_t)(s * kRow)], (const uint8_t*)P.data() + b * kRow, (size_t)kRow) != 0;
        }
        for (int64_t s = 0; s < h.n_slots; ++s)
            if (!used[(size_t)s]) sother += std::memcmp(&h.slots[(size_t)(s * kRow)], &slots0[(size_t)(s * kRow)], (size_t)kRow) != 0;
        const std::string nm = std::string(name) + " mode " + std::to_string(mode);
        expect(mbad == 0, nm, "the mirror is not the plain store's bytes", mbad);
        expect(sbad == 0, nm, "a resident slot is not its block's plain bytes", sbad);
        expect(sother == 0, nm, "a slot no block names was written", sother);
        std::printf("%-48s residency %d (%lld of %lld blocks resident): mirror %s, resident slots %lld differing, other slots %lld written\n",
                    name, mode, (long long)resident(h), (long long)f.nblk, mbad ? "DIFFERS" : "= plain", (long long)sbad, (long long)sother);
    }
}

}  // namespace

int main() {
    forms("scalar decode rows, ratio 1", make(31, 32, 1, { { 1, 2800 }, { 3, 2999 } }), 8, 64);
    forms("scalar decode rows, ratio 2", make(32, 32, 2, { { 3, 4001 } }), 8, 40);
    forms("WMMA 66 rows, ratio 1", make(33, 32, 1, { { 2, 1900 }, { 64, 2999 } }), 8, 64);
    forms("WMMA 52 rows, 20 heads, ratio 2", make(34, 20, 2, { { 52, 1499 * 2 + 1 } }), 8, 40);
    writer("entry_store mxfp4, ratio 1", make(35, 32, 1, { { 1, 2999 } }));
    writer("entry_store mxfp4, ratio 2", make(36, 32, 2, { { 1, 3999 } }));
    std::printf("ds41 KVIX index keys host-backed: %d checks, %d failure(s)\n", g_check, g_fail);
    return g_fail ? 1 : 0;
}
