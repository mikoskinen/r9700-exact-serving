/* tests/r4d_emu: DeepSeek-V4.1's indexer (r4d_ds41_sparse.hip) on the host SIMT emulator -- the
 * candidate restriction and the row split over the ranks.
 *
 * (a) index_score with `keep` scores only index_candidates' kept blocks. What a layer past the
 *     candidate layer selects, index_topk(score, keep), must be the same set, bit for bit, as from
 *     the unrestricted score deepseek41 issued before; every kept score must be the unrestricted
 *     score's bits and every other one -inf. Checked at the decode form (the scalar kernel) and the
 *     prefill form (WMMA, > 48 rows), at a power-of-two block (8, DeepSeek's) and another (3), ratio
 *     1 and 2, with unmapped blocks, rows of several sequences and exact ties.
 * (b) a step's runs (row_part) dealt over the ranks by arch/deepseek41/ds41_index_split.h, each
 *     rank's candidates, restricted scores and selections of its own runs, joined as the all_gather
 *     concatenates them: every row must be the unsplit runs' selection, at worlds 2, 3 and 4; and
 *     under the balanced deal (idx_split 1: other run heights where the world does not divide the
 *     runs) every row's score bits and selection the unsplit runs', at the scalar and WMMA forms.
 * libref (RADIANCE_HOME's libref.so) is held to the kernels: its index_topk over the restricted
 * score and keep is the kernel's selection, its index_candidates the test's keep (a host port of
 * it), its index_score with keep the scalar kernel's bits, and at every kept position its own
 * unrestricted score.
 *
 * Contexts: 5,000- and 2,500-position rows on both forms; 300,000-position rows (past 2^18) on the
 * decode form; with --long also on the prefill form (49 rows, minutes on the emulator). */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "../../arch/deepseek41/ds41_index_split.h"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" int r4d_rad_ds41_index_score(const RadArgs*, RadStream);
extern "C" int r4d_rad_ds41_index_topk(const RadArgs*, RadStream);
extern "C" int64_t r4d_rad_ds41_index_topk_scratch(const RadArgs*);
extern "C" int r4d_ds41_entry_store_mx4(const RadArgs*, RadStream);
void r4d_ix_lds_set(int v);   /* libr4d's fn4 ix_lds (D87's case reads the scalar and BEST's WMMA decode forms) */
extern "C" void r4d_ix_mutate(int which);                               /* (g): mutation 7 = lever TK2's control */
extern "C" int rad_ix_tk2_rows(unsigned long long* out, int n, int reset);   /* (g): lever TK2's row counters */
extern "C" void rad_ix_tk2_count(int on);
extern "C" void r4d_emu_mx4_unpack(uint32_t w, uint32_t e, uint32_t* old4, uint32_t* fast4);   /* (f), host builds only */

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

/* libref's launch for `op`, through the plugin's own exports, or null. */
struct Ref {
    RadLaunchFn score = nullptr, cand = nullptr, topk = nullptr, store = nullptr;
};
Ref load_libref() {
    Ref r;
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home || !*home) return r;
    const std::string p = std::string(home) + "/kernels/libref.so";
    void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) return r;
    auto open = (int (*)(void))dlsym(h, "rad_plugin_open");
    if (open && open() < 0) return r;
    auto cnt = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!cnt || !at) return r;
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* k = at(i);
        if (!k || !k->op) continue;
        if (!std::strcmp(k->op, "index_score")) r.score = k->launch;
        if (!std::strcmp(k->op, "index_candidates")) r.cand = k->launch;
        if (!std::strcmp(k->op, "index_topk")) r.topk = k->launch;
        if (!std::strcmp(k->op, "entry_store")) r.store = k->launch;
    }
    return r;
}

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

int candidates(RadLaunchFn fn, const Fix& f, const float* sc, int64_t rows, const int32_t* pos,
               int block, int kb, int32_t* keep) {
    RadTensor t[3] = { tens(sc, RAD_F32, { rows, f.C }), tens(pos, RAD_I32, { rows }),
                       tens(keep, RAD_I32, { rows, keep_words(f.C, block) }) };
    RadParam p[5] = { pint("M", rows), pint("width", f.C), pint("block", block), pint("topk_blocks", kb),
                      pint("ratio", f.ratio) };
    RadArgs a{};
    a.t = t;
    a.n_t = 3;
    a.p = p;
    a.n_p = 5;
    return fn(&a, nullptr);
}

/* index_topk over [rows, C] with keep; `split` gives the r4d kernel its scratch (the
 * chunk-parallel form at <= 16 rows). */
int topk(RadLaunchFn fn, const Fix& f, const float* sc, int64_t rows, const int32_t* keep,
         const int32_t* pos, int block, int k, bool split, int32_t* sel) {
    RadTensor t[4] = { tens(sc, RAD_F32, { rows, f.C }),
                       keep ? tens(keep, RAD_I32, { rows, keep_words(f.C, block) }) : RadTensor{},
                       tens(pos, RAD_I32, { rows }), tens(sel, RAD_I32, { rows, k }) };
    RadParam p[5] = { pint("M", rows), pint("width", f.C), pint("topk", k), pint("ratio", f.ratio),
                      pint("block", block) };
    RadArgs a{};
    a.t = t;
    a.n_t = 4;
    a.p = p;
    a.n_p = keep ? 5 : 4;
    std::vector<uint64_t> scratch;
    if (split && fn == r4d_rad_ds41_index_topk) {
        const int64_t need = r4d_rad_ds41_index_topk_scratch(&a);
        scratch.assign((size_t)(need / 8 + 2), 0xA5A5A5A5A5A5A5A5ull);
        a.scratch = scratch.data();
        a.scratch_bytes = need;
    }
    return fn(&a, nullptr);
}

/* The selection index_topk must make, on the host: a row's candidates are its positions below
 * reach in a kept block with a score above -inf (a NaN is none), the k best by (score desc,
 * position asc), written in position order, -1 after. */
void host_topk(const Fix& f, const float* sc, int64_t rows, const int32_t* keep, const int32_t* pos, int block,
               int k, int32_t* sel) {
    const int64_t C = f.C, KW = keep_words(C, block);
    for (int64_t m = 0; m < rows; ++m) {
        const int64_t reach = std::max<int64_t>(0, std::min<int64_t>(C, ((int64_t)pos[m] + 1) / f.ratio));
        std::vector<int64_t> c;
        for (int64_t j = 0; j < reach; ++j) {
            const int64_t b = j / block;
            if (keep && !(((uint32_t)keep[m * KW + b / 32] >> (b % 32)) & 1u)) continue;
            const float v = sc[m * C + j];
            if (v > -INFINITY) c.push_back(j);
        }
        const int64_t n = std::min<int64_t>(k, (int64_t)c.size());
        std::partial_sort(c.begin(), c.begin() + n, c.end(), [&](int64_t x, int64_t y) {
            const float a = sc[m * C + x] + 0.0f, b = sc[m * C + y] + 0.0f;
            return a > b || (a == b && x < y);
        });
        std::sort(c.begin(), c.begin() + n);
        for (int64_t i = 0; i < k; ++i) sel[m * k + i] = i < n ? (int32_t)c[(size_t)i] : -1;
    }
}

int g_fail = 0, g_check = 0;
void expect(bool ok, const char* name, const char* what, long long a = 0, long long b = 0) {
    ++g_check;
    if (ok) return;
    ++g_fail;
    std::printf("FAIL %s: %s (%lld, %lld)\n", name, what, a, b);
}

/* (a) at one pass height: the whole step as one plane. */
void restriction(const char* name, const Fix& f, int block, int kb, int k, const Ref& ref) {
    const int64_t M = f.M, C = f.C, KW = keep_words(C, block);
    std::vector<float> sc20((size_t)(M * C)), scA((size_t)(M * C)), scB((size_t)(M * C));
    std::vector<int32_t> keep((size_t)(M * KW), 0x5A5A5A5A), keepR((size_t)(M * KW), 0);
    std::vector<int32_t> selA((size_t)(M * k), 0x55555555), selB((size_t)(M * k), 0x33333333);
    expect(score(r4d_rad_ds41_index_score, f, true, M, -1, nullptr, 0, block, sc20.data()) == RAD_OK,
           name, "candidate layer's index_score");
    host_candidates(f, sc20.data(), M, f.pos.data(), block, kb, keep.data());
    expect(score(r4d_rad_ds41_index_score, f, false, M, -1, nullptr, 0, block, scA.data()) == RAD_OK,
           name, "unrestricted index_score");
    expect(score(r4d_rad_ds41_index_score, f, false, M, -1, keep.data(), M, block, scB.data()) == RAD_OK,
           name, "restricted index_score");
    const bool split = M <= 16;
    expect(topk(r4d_rad_ds41_index_topk, f, scA.data(), M, keep.data(), f.pos.data(), block, k, split,
                selA.data()) == RAD_OK, name, "index_topk (unrestricted score)");
    expect(topk(r4d_rad_ds41_index_topk, f, scB.data(), M, keep.data(), f.pos.data(), block, k, split,
                selB.data()) == RAD_OK, name, "index_topk (restricted score)");
    /* the selections: the same set, in the same order, every row */
    int64_t diff = 0, nsel = 0;
    for (int64_t i = 0; i < M * k; ++i) {
        diff += selA[(size_t)i] != selB[(size_t)i];
        nsel += selB[(size_t)i] >= 0;
    }
    expect(diff == 0, name, "selection differs from the unrestricted score's", diff, M * k);
    /* and both are the host's selection over the unrestricted score (kept blocks only) */
    {
        std::vector<int32_t> selH((size_t)(M * k), 0x44444444);
        host_topk(f, scA.data(), M, keep.data(), f.pos.data(), block, k, selH.data());
        int64_t dh = 0;
        for (int64_t i = 0; i < M * k; ++i) dh += selH[(size_t)i] != selB[(size_t)i];
        expect(dh == 0, name, "index_topk differs from the host's selection", dh, M * k);
    }
    /* the scores: kept and passed = the unrestricted bits, else -inf */
    int64_t kept = 0, bad = 0, passed = 0;
    for (int64_t m = 0; m < M; ++m) {
        const int64_t reach = std::min<int64_t>(C, ((int64_t)f.pos[(size_t)m] + 1) / f.ratio);
        for (int64_t j = 0; j < C; ++j) {
            const int64_t b = j / block;
            const bool kb_ = ((uint32_t)keep[(size_t)(m * KW + b / 32)] >> (b % 32)) & 1u;
            const float a = scA[(size_t)(m * C + j)], v = scB[(size_t)(m * C + j)];
            passed += j < reach;
            if (kb_ && j < reach) {
                ++kept;
                bad += bits(a) != bits(v);
            } else {
                bad += !(std::isinf(v) && v < 0);
            }
        }
    }
    expect(bad == 0, name, "restricted scores differ from the unrestricted at kept positions or are not -inf elsewhere", bad, kept);
    /* the same selection when the chunk-parallel form is not taken (or is) */
    {
        std::vector<int32_t> selC((size_t)(M * k), 0x11111111);
        expect(topk(r4d_rad_ds41_index_topk, f, scB.data(), M, keep.data(), f.pos.data(), block, k, !split,
                    selC.data()) == RAD_OK, name, "index_topk (other form)");
        int64_t d = 0;
        for (int64_t i = 0; i < M * k; ++i) d += selC[(size_t)i] != selB[(size_t)i];
        expect(d == 0, name, "the two index_topk forms disagree", d, M * k);
    }
    int64_t refmis = -1;
    if (ref.score && ref.cand && ref.topk) {
        expect(candidates(ref.cand, f, sc20.data(), M, f.pos.data(), block, kb, keepR.data()) == RAD_OK,
               name, "libref index_candidates");
        int64_t dk = 0;
        for (int64_t i = 0; i < M * KW; ++i) dk += keepR[(size_t)i] != keep[(size_t)i];
        expect(dk == 0, name, "libref's keep differs from the test's port of it", dk, M * KW);
        std::vector<int32_t> selR((size_t)(M * k), 0x22222222);
        expect(topk(ref.topk, f, scB.data(), M, keep.data(), f.pos.data(), block, k, false, selR.data()) == RAD_OK,
               name, "libref index_topk");
        int64_t ds = 0;
        for (int64_t i = 0; i < M * k; ++i) ds += selR[(size_t)i] != selB[(size_t)i];
        expect(ds == 0, name, "libref's index_topk over the restricted score differs", ds, M * k);
        std::vector<float> rA((size_t)(M * C)), rB((size_t)(M * C));
        expect(score(ref.score, f, false, M, -1, nullptr, 0, block, rA.data()) == RAD_OK, name, "libref index_score");
        expect(score(ref.score, f, false, M, -1, keep.data(), M, block, rB.data()) == RAD_OK, name,
               "libref index_score with keep");
        int64_t self = 0;
        refmis = 0;
        for (int64_t m = 0; m < M; ++m)
            for (int64_t j = 0; j < C; ++j) {
                const float v = rB[(size_t)(m * C + j)];
                if (std::isinf(v) && v < 0) {
                    const float u = scB[(size_t)(m * C + j)];
                    self += !(std::isinf(u) && u < 0);
                    continue;
                }
                self += bits(v) != bits(rA[(size_t)(m * C + j)]);
                refmis += bits(v) != bits(scB[(size_t)(m * C + j)]);
            }
        expect(self == 0, name, "libref's keep path differs from its unrestricted path or the kernel's -inf set", self, kept);
        /* the decode form is libref's bits; the WMMA form moves a score only where the f32 dot sat at
         * a bf16 rounding boundary (its summation order) */
        if (M <= 48) expect(refmis == 0, name, "scalar kernel differs from libref", refmis, kept);
    }
    std::printf("%-48s rows %lld width %lld heads %d ratio %d block %d: kept %lld of %lld passed "
                "(%.1f %%), %lld selected; libref score mismatches %lld (%s form)\n",
                name, (long long)M, (long long)C, f.H, f.ratio, block, (long long)kept, (long long)passed,
                passed ? 100.0 * (double)kept / (double)passed : 0.0, (long long)nsel, (long long)refmis,
                M > 48 ? "WMMA" : "scalar");
}

/* (b) a step scored in runs of at most `irows` rows, the runs dealt over `world` ranks: each rank's
 * candidates, restricted scores and selections of its own runs, the parts concatenated as the
 * all_gather lays them, against the unsplit runs (world 1). Then the balanced deal (deepseek41's
 * idx_split 1) wherever it differs from the plain one: other run heights, the same rows -- every
 * row's two score rows (the candidate layer's, the restricted one) must be the unsplit runs' bits,
 * and its selection the same, at the row the gather lays it. */
void deal(const char* name, const Fix& f, int64_t irows, int block, int kb, int k) {
    const int64_t M = f.M, C = f.C, KW = keep_words(C, block);
    /* sel: the gathered selections; s1 / s2: each step row's candidate-layer and restricted score
     * rows, as its rank computed them (bits, -inf past reach included). */
    auto run_world = [&](int world, bool bal, std::vector<int32_t>* out, std::vector<float>* s1,
                         std::vector<float>* s2) {
        const Ds41IdxRuns r0 = ds41_idx_runs(M, irows, C, world, 0, true, kDs41SplitMinLive, bal);
        const int64_t rows_all = world > 1 && r0.split ? (int64_t)world * r0.q * r0.R : M;
        out->assign((size_t)(std::max(rows_all, M) * k), 0x77777777);
        s1->assign((size_t)(M * C), 0.0f);
        s2->assign((size_t)(M * C), 0.0f);
        for (int rank = 0; rank < world; ++rank) {
            const Ds41IdxRuns r = ds41_idx_runs(M, irows, C, world, rank, true, kDs41SplitMinLive, bal);
            expect(r.n == r0.n && r.R == r0.R && r.q == r0.q && r.split == r0.split && r.balanced == r0.balanced,
                   name, "the ranks deal differently");
            std::vector<int32_t> keep((size_t)(M * KW), 0x0F0F0F0F);
            std::vector<int32_t> part((size_t)(r.q * r.R * k), 0x66666666);
            std::vector<float> plane((size_t)(r.R * C));
            for (int64_t p = r.p0; p < r.p1; ++p) {
                const int64_t rr0 = p * r.R, rows = std::min(r.R, M - rr0);
                expect(rows >= 1, name, "a run past the step");
                expect(score(r4d_rad_ds41_index_score, f, true, r.R, (int)p, nullptr, 0, block, plane.data()) ==
                       RAD_OK, name, "run score (candidate layer)");
                std::memcpy(s1->data() + rr0 * C, plane.data(), (size_t)(rows * C) * 4);
                host_candidates(f, plane.data(), rows, f.pos.data() + rr0, block, kb, keep.data() + rr0 * KW);
                expect(score(r4d_rad_ds41_index_score, f, false, r.R, (int)p, keep.data() + rr0 * KW, rows,
                             block, plane.data()) == RAD_OK, name, "run restricted score");
                std::memcpy(s2->data() + rr0 * C, plane.data(), (size_t)(rows * C) * 4);
                int32_t* dst = r.split ? part.data() + (p - r.p0) * r.R * k : out->data() + rr0 * k;
                expect(topk(r4d_rad_ds41_index_topk, f, plane.data(), rows, keep.data() + rr0 * KW,
                            f.pos.data() + rr0, block, k, rows <= 16, dst) == RAD_OK, name, "run topk");
            }
            /* the all_gather: rank r's q R rows at r q R */
            if (r.split)
                std::memcpy(out->data() + (size_t)(rank * r.q * r.R * k), part.data(),
                            (size_t)(r.q * r.R * k) * 4);
            if (!r.split) break;   /* unsplit: one rank holds the whole step */
        }
    };
    std::vector<int32_t> one;
    std::vector<float> one1, one2;
    run_world(1, false, &one, &one1, &one2);
    const Ds41IdxRuns u = ds41_idx_runs(M, irows, C, 1, 0, true);
    for (int world : { 2, 3, 4 })
        for (const bool bal : { false, true }) {
            const Ds41IdxRuns r = ds41_idx_runs(M, irows, C, world, 0, true, kDs41SplitMinLive, bal);
            if (bal && !r.balanced) {   /* the plain deal again (world divides n, or the form guard) */
                const Ds41IdxRuns pl = ds41_idx_runs(M, irows, C, world, 0, true);
                expect(r.n == pl.n && r.R == pl.R && r.q == pl.q, name, "balanced off but not the plain deal");
                std::printf("%-48s world %d balanced: the plain deal (%s)\n", name, world,
                            !pl.split ? "no split" : pl.n % world == 0 ? "world divides the runs" : "the form guard");
                continue;
            }
            std::vector<int32_t> got;
            std::vector<float> g1, g2;
            run_world(world, bal, &got, &g1, &g2);
            int64_t d = 0, ds = 0;
            for (int64_t i = 0; i < M * k; ++i) d += got[(size_t)i] != one[(size_t)i];
            for (int64_t i = 0; i < M * C; ++i)
                ds += (bits(g1[(size_t)i]) != bits(one1[(size_t)i])) + (bits(g2[(size_t)i]) != bits(one2[(size_t)i]));
            char what[200];
            std::snprintf(what, sizeof what, "world %d %s (%lld runs of %lld rows, %lld a rank, split %d) differs "
                          "from the unsplit runs", world, bal ? "balanced" : "plain", (long long)r.n, (long long)r.R,
                          (long long)r.q, (int)r.split);
            expect(d == 0, name, what, d, M * k);
            expect(ds == 0, name, "score bits differ from the unsplit runs'", ds, 2 * M * C);
            std::printf("%-48s world %d %s: %lld runs of %lld rows, %lld a rank, split %d (unsplit %lld runs of "
                        "%lld, %s form both): %lld of %lld entries, %lld of %lld score bits differ\n",
                        name, world, bal ? "balanced" : "plain", (long long)r.n, (long long)r.R, (long long)r.q,
                        (int)r.split, (long long)u.n, (long long)u.R, r.R > kDs41IdxFormRows ? "WMMA" : "scalar",
                        (long long)d, (long long)(M * k), (long long)ds, (long long)(2 * M * C));
        }
}

/* (c) MXFP4 index keys. The fixture's keys made quant_roundtrip(fp4_e2m1, ue8m0, 32) values (a host
 * port of libref's rule), packed by entry_store format mxfp4 (the kernel; libref's when loadable),
 * every packed key decoded on the host back to the stored bf16 bits, then every form of index_score
 * (decode band, the kept kernel, WMMA) over the packed cache against the bf16 cache: bit for bit. */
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
void packed_keys(const char* name, Fix f, int block, int kb, const Ref& ref) {
    fp4_roundtrip_keys(f);
    const int64_t M = f.M, C = f.C, KW = keep_words(C, block);
    std::vector<uint16_t> pk((size_t)(f.nblk * kMx4Slots), 0x7777), pr((size_t)(f.nblk * kMx4Slots), 0x6666);
    expect(store_mx4(r4d_ds41_entry_store_mx4, f, pk.data()) == RAD_OK, name, "entry_store mxfp4");
    int64_t dec = 0;
    for (int64_t blk = 0; blk < f.nblk; ++blk) {
        const uint8_t* e = (const uint8_t*)&pk[(size_t)(blk * kMx4Slots)];
        for (int d = 0; d < kDim; ++d)
            dec += host_mx4_bf16((e[d / 2] >> (4 * (d & 1))) & 15u, e[kDim / 2 + d / 32]) != f.kc[(size_t)(blk * kDim + d)];
        for (int z = kDim / 2 + kDim / 32; z < 2 * kMx4Slots; ++z) dec += e[z] != 0;
    }
    expect(dec == 0, name, "a packed key does not decode to the stored bf16 bits", dec, f.nblk * kDim);
    if (ref.store) {
        expect(store_mx4(ref.store, f, pr.data()) == RAD_OK, name, "libref entry_store mxfp4");
        int64_t d = 0;
        for (size_t i = 0; i < pk.size(); ++i) d += pk[i] != pr[i];
        expect(d == 0, name, "libref's packed cache differs from the kernel's", d, (long long)pk.size());
    }
    std::vector<float> sc20((size_t)(M * C)), a1((size_t)(M * C)), a2((size_t)(M * C)), b1((size_t)(M * C)),
        b2((size_t)(M * C));
    std::vector<int32_t> keep((size_t)(M * KW), 0);
    expect(score(r4d_rad_ds41_index_score, f, true, M, -1, nullptr, 0, block, sc20.data()) == RAD_OK, name, "cand score");
    host_candidates(f, sc20.data(), M, f.pos.data(), block, kb, keep.data());
    expect(score(r4d_rad_ds41_index_score, f, false, M, -1, nullptr, 0, block, a1.data()) == RAD_OK, name, "bf16");
    expect(score(r4d_rad_ds41_index_score, f, false, M, -1, nullptr, 0, block, a2.data(), pk.data()) == RAD_OK, name,
           "mxfp4");
    expect(score(r4d_rad_ds41_index_score, f, false, M, -1, keep.data(), M, block, b1.data()) == RAD_OK, name,
           "bf16 kept");
    expect(score(r4d_rad_ds41_index_score, f, false, M, -1, keep.data(), M, block, b2.data(), pk.data()) == RAD_OK,
           name, "mxfp4 kept");
    int64_t da = 0, db = 0, live = 0;
    for (size_t i = 0; i < a1.size(); ++i) {
        da += bits(a1[i]) != bits(a2[i]);
        db += bits(b1[i]) != bits(b2[i]);
        live += a1[i] > -INFINITY;
    }
    expect(da == 0, name, "mxfp4 keys score differently from bf16 keys", da, (long long)a1.size());
    expect(db == 0, name, "mxfp4 keys score differently from bf16 keys (kept)", db, (long long)b1.size());
    int64_t dr = -1;
    if (ref.score) {
        std::vector<float> r1((size_t)(M * C)), r2((size_t)(M * C));
        expect(score(ref.score, f, false, M, -1, nullptr, 0, block, r1.data()) == RAD_OK, name, "libref bf16");
        expect(score(ref.score, f, false, M, -1, nullptr, 0, block, r2.data(), pk.data()) == RAD_OK, name,
               "libref mxfp4");
        dr = 0;
        for (size_t i = 0; i < r1.size(); ++i) dr += bits(r1[i]) != bits(r2[i]);
        expect(dr == 0, name, "libref: mxfp4 keys score differently from bf16 keys", dr, (long long)r1.size());
    }
    std::printf("%-48s rows %lld width %lld heads %d ratio %d: %lld keys packed (80 B each), %lld live scores; "
                "differ from bf16 keys: %lld (unrestricted), %lld (kept), libref %lld (%s form)\n",
                name, (long long)M, (long long)C, f.H, f.ratio, (long long)f.nblk, (long long)live, (long long)da,
                (long long)db, (long long)dr, M > 48 ? "WMMA" : "scalar");
}

/* (d) tp8 loop D87, the short-step split (deepseek41 idx_split v >= 2): a step the plain deal leaves as ONE run of its
 * M rows -- a decode / verify step, every rank scoring every row today -- dealt over `world` ranks by
 * ds41_idx_short_split (runs of ceil(M / world) rows, run r on rank r): each rank scores its run through row_part (the
 * candidate layer's score, the host's candidates into keep, the restricted score), selects it (index_topk at the run's
 * height: the chunk-parallel form at <= 16 rows, as the engine's scratch gives), and the parts are laid as the
 * all_gather lays them (rank r's R rows at r R). Every row's two score rows and its selection must be the one-run
 * step's bits, at the decode form the run heights keep (ix_lds 0: the scalar kernel; ix_lds 6: IXW + BFR's WMMA
 * decode form, BEST's). mut 1 (a control that must FAIL): the gather lays rank r's part one row late. */
int64_t short_deal(const char* name, const Fix& f, int block, int kb, int k, int ixl, int mut = 0) {
    const int64_t M = f.M, C = f.C, KW = keep_words(C, block);
    r4d_ix_lds_set(ixl);
    const Ds41IdxRuns u = ds41_idx_runs(M, 96, C, 1, 0, true);   /* deepseek41's irows floor 96: one run */
    expect(u.n == 1 && u.R == M && !u.split, name, "the fixture is not a one-run step", u.n, u.R);
    /* the one-run step (what every rank computes today) */
    std::vector<int32_t> one((size_t)(M * k), 0x77777777), keep1((size_t)(M * KW), 0x0F0F0F0F);
    std::vector<float> one1((size_t)(M * C)), one2((size_t)(M * C));
    expect(score(r4d_rad_ds41_index_score, f, true, M, 0, nullptr, 0, block, one1.data()) == RAD_OK, name, "one-run cand score");
    host_candidates(f, one1.data(), M, f.pos.data(), block, kb, keep1.data());
    expect(score(r4d_rad_ds41_index_score, f, false, M, 0, keep1.data(), M, block, one2.data()) == RAD_OK, name,
           "one-run restricted score");
    expect(topk(r4d_rad_ds41_index_topk, f, one2.data(), M, keep1.data(), f.pos.data(), block, k, M <= 16, one.data()) ==
           RAD_OK, name, "one-run topk");
    int64_t bad_all = 0;
    for (int world : { 2, 3, 4 }) {
        const Ds41IdxRuns uw = ds41_idx_runs(M, 96, C, world, 0, false);   /* today's decode deal at this world: unsplit */
        const Ds41IdxRuns r0 = ds41_idx_short_split(uw, M, C, world, 0, 1024, 2);
        expect(r0.split && r0.q == 1 && r0.n >= 2 && r0.n <= world && r0.R <= M, name, "no short split taken", r0.n, r0.R);
        const int64_t rows_all = (int64_t)world * r0.R;
        std::vector<int32_t> got((size_t)(std::max(rows_all + 1, M) * k), 0x77777777);
        std::vector<float> g1((size_t)(M * C)), g2((size_t)(M * C));
        int64_t covered = 0;
        for (int rank = 0; rank < world; ++rank) {
            const Ds41IdxRuns uk = ds41_idx_runs(M, 96, C, world, rank, false);
            const Ds41IdxRuns r = ds41_idx_short_split(uk, M, C, world, rank, 1024, 2);
            expect(r.n == r0.n && r.R == r0.R && r.q == 1 && r.split, name, "the ranks deal differently");
            expect(r.p1 - r.p0 == (rank < r.n ? 1 : 0), name, "a rank's runs", r.p0, r.p1);
            std::vector<int32_t> keep((size_t)(M * KW), 0x0F0F0F0F);
            std::vector<int32_t> part((size_t)(r.R * k), 0x66666666);
            std::vector<float> plane((size_t)(r.R * C));
            for (int64_t p = r.p0; p < r.p1; ++p) {
                const int64_t rr0 = p * r.R, rows = std::min(r.R, M - rr0);
                expect(rows >= 1 && (r.R > kDs41IdxFormRows) == (M > kDs41IdxFormRows), name, "a run past the step or "
                       "across the form", rows, r.R);
                covered += rows;
                expect(score(r4d_rad_ds41_index_score, f, true, r.R, (int)p, nullptr, 0, block, plane.data()) == RAD_OK,
                       name, "run cand score");
                std::memcpy(g1.data() + rr0 * C, plane.data(), (size_t)(rows * C) * 4);
                host_candidates(f, plane.data(), rows, f.pos.data() + rr0, block, kb, keep.data() + rr0 * KW);
                expect(score(r4d_rad_ds41_index_score, f, false, r.R, (int)p, keep.data() + rr0 * KW, rows, block,
                             plane.data()) == RAD_OK, name, "run restricted score");
                std::memcpy(g2.data() + rr0 * C, plane.data(), (size_t)(rows * C) * 4);
                expect(topk(r4d_rad_ds41_index_topk, f, plane.data(), rows, keep.data() + rr0 * KW, f.pos.data() + rr0,
                            block, k, rows <= 16, part.data()) == RAD_OK, name, "run topk");
            }
            /* the all_gather: rank r's q R = R rows at r R (every rank sends its part, a rank without a run too) */
            std::memcpy(got.data() + (size_t)((rank * r.R + (mut == 1 ? 1 : 0)) * k), part.data(), (size_t)(r.R * k) * 4);
        }
        expect(covered == M, name, "the runs do not cover the step once", covered, M);
        int64_t d = 0, ds = 0;
        for (int64_t i = 0; i < M * k; ++i) d += got[(size_t)i] != one[(size_t)i];
        for (int64_t i = 0; i < M * C; ++i)
            ds += (bits(g1[(size_t)i]) != bits(one1[(size_t)i])) + (bits(g2[(size_t)i]) != bits(one2[(size_t)i]));
        bad_all += d + ds;
        if (!mut) {
            char what[160];
            std::snprintf(what, sizeof what, "world %d short split (%lld runs of %lld rows) differs from the one-run step",
                          world, (long long)r0.n, (long long)r0.R);
            expect(d == 0, name, what, d, M * k);
            expect(ds == 0, name, "short split: score bits differ from the one-run step's", ds, 2 * M * C);
        }
        std::printf("%-48s ix_lds %d world %d: %lld runs of %lld rows (one run of %lld on every rank today), %s form; "
                    "%lld of %lld entries, %lld of %lld score bits differ%s\n",
                    name, ixl, world, (long long)r0.n, (long long)r0.R, (long long)M,
                    (ixl & 2) ? "WMMA decode" : "scalar decode", (long long)d, (long long)(M * k), (long long)ds,
                    (long long)(2 * M * C), mut ? " (mutation: gather one row late)" : "");
    }
    r4d_ix_lds_set(0);
    return bad_all;
}

/* (e) tp8 loop LC4 (DECODE round 85): the SERVED decode path with lossless MXFP4 index keys (deepseek41
 * RADIANCE_DS41_IDXKEY=mxfp4: 80 bytes an entry instead of 256; the keys deepseek41 stores are quant_roundtrip(fp4_e2m1, ue8m0, 32)
 * values, so the packed cache holds every stored bit) -- BEST's decode form (ix_lds 6: IXW's WMMA decode band + BFR) and lever
 * D87's short split (the step's rows dealt over `world` ranks through row_part, the parts joined as the all_gather lays them):
 * every bit of the candidate layer's score and of the restricted score, the keep words and every selection over the packed cache
 * equal the bf16 cache's one-run step, at worlds 1 (the one run), 2 and 4. mut 1 (a control that must FAIL): one live entry's
 * first scale byte one higher in the packed cache (its first 32 values doubled). Returns the differing words.
 * tp8 loop LC5 (a): ixl = the packed side's ix_lds (14 = BEST's 6 + lever MXU's bit 3: the branch-free unpack); the bf16
 * side stays at 6 (bit 3 moves nothing over bf16 keys), so 14 must give the same bits as 6 does. */
int64_t packed_served(const char* name, Fix f, int block, int kb, int k, int mut = 0, bool deal = true, int ixl = 6) {
    fp4_roundtrip_keys(f);
    const int64_t M = f.M, C = f.C, KW = keep_words(C, block);
    std::vector<uint16_t> pk((size_t)(f.nblk * kMx4Slots), 0x7777);
    expect(store_mx4(r4d_ds41_entry_store_mx4, f, pk.data()) == RAD_OK, name, "entry_store mxfp4");
    if (mut == 1) {   /* the first sequence's newest mapped entry: every row of it reaches it */
        int64_t blk = -1;
        for (int64_t c = 0; c < f.nbt; ++c)
            if (f.bt[(size_t)c] >= 0 && f.bt[(size_t)c] < f.nblk && (c + 1) * f.ratio <= f.pos[0]) blk = f.bt[(size_t)c];
        expect(blk >= 0, name, "no mapped entry to mutate");
        if (blk >= 0) ((uint8_t*)&pk[(size_t)(blk * kMx4Slots)])[kDim / 2] += 1;
    }
    r4d_ix_lds_set(6);
    /* the one-run step over a key cache (packed or bf16): the candidate score, the host's keep, the restricted score, topk */
    auto one_run = [&](const uint16_t* packed, std::vector<float>& s1, std::vector<float>& s2, std::vector<int32_t>& keep,
                       std::vector<int32_t>& sel) {
        r4d_ix_lds_set(packed ? ixl : 6);
        expect(score(r4d_rad_ds41_index_score, f, true, M, 0, nullptr, 0, block, s1.data(), packed) == RAD_OK, name, "cand score");
        host_candidates(f, s1.data(), M, f.pos.data(), block, kb, keep.data());
        expect(score(r4d_rad_ds41_index_score, f, false, M, 0, keep.data(), M, block, s2.data(), packed) == RAD_OK, name,
               "restricted score");
        expect(topk(r4d_rad_ds41_index_topk, f, s2.data(), M, keep.data(), f.pos.data(), block, k, M <= 16, sel.data()) == RAD_OK,
               name, "topk");
    };
    std::vector<float> b1((size_t)(M * C)), b2((size_t)(M * C)), m1((size_t)(M * C)), m2((size_t)(M * C));
    std::vector<int32_t> bk((size_t)(M * KW), 0x0F0F0F0F), mk((size_t)(M * KW), 0x0F0F0F0F);
    std::vector<int32_t> bs((size_t)(M * k), 0x77777777), ms((size_t)(M * k), 0x66666666);
    one_run(nullptr, b1, b2, bk, bs);
    one_run(pk.data(), m1, m2, mk, ms);
    r4d_ix_lds_set(ixl);   /* the dealt runs below read the packed cache */
    int64_t d1 = 0, dk = 0, dsel = 0, live = 0;
    for (int64_t i = 0; i < M * C; ++i) {
        d1 += (bits(b1[(size_t)i]) != bits(m1[(size_t)i])) + (bits(b2[(size_t)i]) != bits(m2[(size_t)i]));
        live += b2[(size_t)i] > -INFINITY;
    }
    for (int64_t i = 0; i < M * KW; ++i) dk += bk[(size_t)i] != mk[(size_t)i];
    for (int64_t i = 0; i < M * k; ++i) dsel += bs[(size_t)i] != ms[(size_t)i];
    int64_t bad = d1 + dk + dsel;
    if (!mut) {
        expect(d1 == 0, name, "mxfp4 keys: one-run score bits differ from the bf16 cache's", d1, 2 * M * C);
        expect(dk == 0 && dsel == 0, name, "mxfp4 keys: one-run keep / selections differ", dk, dsel);
    }
    std::printf("%-48s ix_lds %d world 1: %lld rows x %lld, %lld live restricted scores; mxfp4 vs bf16 cache: %lld of %lld score "
                "bits, %lld keep words, %lld of %lld entries differ%s\n", name, ixl, (long long)M, (long long)C, (long long)live,
                (long long)d1, (long long)(2 * M * C), (long long)dk, (long long)dsel, (long long)(M * k),
                mut ? " (mutation: one scale byte)" : "");
    for (int world : { 2, 4 }) {
        if (!deal) break;   /* a prefill-height step (> 48 rows): D87 deals no such step (the form guard) */
        const Ds41IdxRuns uw = ds41_idx_runs(M, 96, C, world, 0, false);
        const Ds41IdxRuns r0 = ds41_idx_short_split(uw, M, C, world, 0, 1024, 2);
        expect(r0.split && r0.q == 1 && r0.n >= 2, name, "no short split taken", r0.n, r0.R);
        std::vector<int32_t> got((size_t)(std::max((int64_t)world * r0.R, M) * k), 0x77777777);
        std::vector<int32_t> keep((size_t)(M * KW), 0x0F0F0F0F);
        std::vector<float> g1((size_t)(M * C)), g2((size_t)(M * C)), plane((size_t)(r0.R * C));
        for (int rank = 0; rank < world; ++rank) {
            const Ds41IdxRuns r = ds41_idx_short_split(ds41_idx_runs(M, 96, C, world, rank, false), M, C, world, rank, 1024, 2);
            std::vector<int32_t> part((size_t)(r.R * k), 0x66666666);
            for (int64_t p = r.p0; p < r.p1; ++p) {
                const int64_t rr0 = p * r.R, rows = std::min(r.R, M - rr0);
                expect(score(r4d_rad_ds41_index_score, f, true, r.R, (int)p, nullptr, 0, block, plane.data(), pk.data()) == RAD_OK,
                       name, "run cand score");
                std::memcpy(g1.data() + rr0 * C, plane.data(), (size_t)(rows * C) * 4);
                host_candidates(f, plane.data(), rows, f.pos.data() + rr0, block, kb, keep.data() + rr0 * KW);
                expect(score(r4d_rad_ds41_index_score, f, false, r.R, (int)p, keep.data() + rr0 * KW, rows, block, plane.data(),
                             pk.data()) == RAD_OK, name, "run restricted score");
                std::memcpy(g2.data() + rr0 * C, plane.data(), (size_t)(rows * C) * 4);
                expect(topk(r4d_rad_ds41_index_topk, f, plane.data(), rows, keep.data() + rr0 * KW, f.pos.data() + rr0, block, k,
                            rows <= 16, part.data()) == RAD_OK, name, "run topk");
            }
            std::memcpy(got.data() + (size_t)(rank * r.R * k), part.data(), (size_t)(r.R * k) * 4);
        }
        int64_t ds = 0, dkw = 0, de = 0;
        for (int64_t i = 0; i < M * C; ++i)
            ds += (bits(g1[(size_t)i]) != bits(b1[(size_t)i])) + (bits(g2[(size_t)i]) != bits(b2[(size_t)i]));
        for (int64_t i = 0; i < M * KW; ++i) dkw += keep[(size_t)i] != bk[(size_t)i];
        for (int64_t i = 0; i < M * k; ++i) de += got[(size_t)i] != bs[(size_t)i];
        bad += ds + dkw + de;
        if (!mut) {
            expect(ds == 0, name, "mxfp4 keys, dealt runs: score bits differ from the bf16 one-run step", ds, 2 * M * C);
            expect(dkw == 0 && de == 0, name, "mxfp4 keys, dealt runs: keep / selections differ from the bf16 one-run step", dkw, de);
        }
        std::printf("%-48s ix_lds %d world %d: %lld runs of %lld rows over the mxfp4 cache vs the bf16 one-run step: %lld score "
                    "bits, %lld keep words, %lld of %lld entries differ%s\n", name, ixl, world, (long long)r0.n, (long long)r0.R,
                    (long long)ds, (long long)dkw, (long long)de, (long long)(M * k), mut ? " (mutation: one scale byte)" : "");
    }
    r4d_ix_lds_set(0);
    return bad;
}

/* (f) tp8 loop LC5 (a), lever MXU: ds_mx4_unpack8_fast against ds_mx4_unpack8 and against the exact value's bf16, EXHAUSTIVELY over
 * the words a key can hold -- every one of the 16 codes at each of a word's 8 nibbles (the other 7 nibbles another code each, so a
 * nibble's bits are seen not to leak into its neighbours) at every scale byte e 1 .. 254 where all 8 values e2m1(c) 2^(e-127) are
 * finite bf16 (entry_store's rule writes e >= 1, the scale floor, and from finite bf16 values e <= 253 with no code above 4 at 253),
 * plus the zero key's words (codes 0 / 8) at e 0: there both unpacks must give every value's exact bf16 (the f32's high half: at most
 * two significant bits; 2^-127 the subnormal 0x0040). The rest -- e 255 (OCP E8M0's NaN byte: never stored), a value past bf16's
 * range, a nonzero code at e 0 (ds_mx4_bf16's exponent wraps and spills into the pair's other half there) -- is counted, not held. */
int64_t mxu_unpack_exhaustive() {
    const char* nm = "MXU unpack, 16 codes x 8 nibbles x 256 scales";
    static const float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    int64_t in = 0, words_in = 0, words_out = 0, out_diff = 0, bad_fast = 0, bad_old = 0;
    auto check_word = [&](uint32_t w, uint32_t e) {
        uint32_t o[4], f[4];
        r4d_emu_mx4_unpack(w, e, o, f);
        bool dom = e >= 1 && e <= 254;
        for (int n = 0; n < 8 && dom; ++n) {
            const uint32_t m = (w >> (4 * n)) & 7u;
            dom = std::ldexp((double)kMag[m], (int)e - 127) <= 0x1.FEp127;
        }
        if (e == 0) {
            dom = true;
            for (int n = 0; n < 8; ++n) dom = dom && ((w >> (4 * n)) & 7u) == 0u;
        }
        if (!dom) {
            ++words_out;
            for (int k = 0; k < 4; ++k) out_diff += o[k] != f[k];
            return;
        }
        ++words_in;
        for (int n = 0; n < 8; ++n) {
            const uint32_t cn = (w >> (4 * n)) & 15u, m = cn & 7u;
            const uint32_t ov = (o[n / 2] >> (16 * (n & 1))) & 0xffffu, fv = (f[n / 2] >> (16 * (n & 1))) & 0xffffu;
            float vf = e >= 1 ? std::ldexp(kMag[m], (int)e - 127) : 0.0f;   /* exact (the subnormal 2^-127 too) */
            if (cn & 8u) vf = -vf;
            uint32_t u;
            std::memcpy(&u, &vf, 4);
            ++in;
            bad_fast += fv != (u >> 16);
            bad_old += ov != (u >> 16);
        }
    };
    for (uint32_t e = 0; e < 256; ++e)
        for (uint32_t c = 0; c < 16; ++c)
            for (int pos = 0; pos < 8; ++pos) {
                uint32_t w = 0;
                for (int n = 0; n < 8; ++n) w |= (n == pos ? c : (c * 5u + 3u * (uint32_t)n + 1u) & 15u) << (4 * n);
                check_word(w, e);
            }
    for (uint32_t w : { 0x00000000u, 0x88888888u, 0x80808080u, 0x08080808u, 0x80000008u }) check_word(w, 0u);   /* the zero key's words */
    expect(bad_fast == 0, nm, "the branch-free unpack differs from the exact value's bf16", bad_fast, in);
    expect(bad_old == 0, nm, "ds_mx4_unpack8 differs from the exact value's bf16 (the reference unpack)", bad_old, in);
    expect(words_in > 30000 && words_out > 0, nm, "the domain split (of 32,773 words)", words_in, words_out);
    std::printf("%-48s %lld words / %lld values a key can hold: fast %lld / old %lld differ from the exact bf16; %lld words outside (e 255, "
                "past bf16's range, nonzero codes at e 0): %lld of their pair words differ between the forms\n", nm, (long long)words_in,
                (long long)in, (long long)bad_fast, (long long)bad_old, (long long)words_out, (long long)out_diff);
    return bad_fast + bad_old;
}

/* (d) the deal's own rules, host arithmetic: today's switch values change nothing, the thresholds, the form guard, the
 * values the switch takes. */
void short_rules() {
    const char* nm = "short split rules";
    for (int64_t T = 1; T <= 200; ++T)
        for (int world : { 1, 2, 3, 4 })
            for (int64_t irows : { (int64_t)48, (int64_t)96 }) {
                const Ds41IdxRuns u = ds41_idx_runs(T, irows, 70000, world, 0, false);
                /* off (min_live 0), below the live threshold, below the rows threshold: u unchanged */
                for (const Ds41IdxRuns& r : { ds41_idx_short_split(u, T, 70000, world, 0, 0, 2),
                                              ds41_idx_short_split(u, T, 70000, world, 0, 70001, 2),
                                              ds41_idx_short_split(u, T, 70000, world, 0, 1024, T + 1) })
                    expect(r.n == u.n && r.R == u.R && r.split == u.split && r.p0 == u.p0 && r.p1 == u.p1, nm,
                           "an inactive short split changed the deal", T, world);
                const Ds41IdxRuns s = ds41_idx_short_split(u, T, 70000, world, 0, 1024, 2);
                const int64_t R = (T + world - 1) / world, n = world > 0 ? (T + R - 1) / R : 0;
                const bool want = world >= 2 && T >= 2 && u.n < world && n >= 2 && (R > 48) == (u.R > 48);
                expect(s.split == want, nm, "taken where it must not be or not where it must", T, world);
                if (s.split) {
                    expect(s.R == R && s.n == n && s.q == 1 && s.R <= u.R && s.R <= irows, nm, "the short deal's runs", T, s.R);
                    /* the gather lays row p R + i of run p at p R + i: rank r's part at r q R */
                    for (int rank = 0; rank < world; ++rank) {
                        const Ds41IdxRuns rr = ds41_idx_short_split(ds41_idx_runs(T, irows, 70000, world, rank, false), T,
                                                                    70000, world, rank, 1024, 2);
                        expect(rr.p0 == std::min<int64_t>(rank, n) && rr.p1 == std::min<int64_t>(rank + 1, n), nm,
                               "rank's run", rank, rr.p0);
                        expect(rr.p0 * rr.R == (int64_t)rank * rr.q * rr.R || rr.p0 == rr.p1, nm, "gather placement", rank, rr.p0);
                    }
                }
                /* a split deal is never touched */
                const Ds41IdxRuns sp = ds41_idx_runs(T, irows, 70000, world, 0, true);
                const Ds41IdxRuns s2 = ds41_idx_short_split(sp, T, 70000, world, 0, 1024, 2);
                expect(!sp.split || (s2.n == sp.n && s2.R == sp.R && s2.q == sp.q), nm, "a split deal re-dealt", T, world);
            }
    /* the form guard: a one-run 60-row step (WMMA at 60 > 48) is not cut into 15-row (decode form) runs */
    {
        const Ds41IdxRuns u = ds41_idx_runs(60, 96, 70000, 4, 0, false);
        const Ds41IdxRuns s = ds41_idx_short_split(u, 60, 70000, 4, 0, 1024, 2);
        expect(!s.split && s.R == 60, nm, "the form guard", s.R, 60);
    }
    /* the switch: 0 / 1 = before D87 (no short split), the fields, refused values */
    expect(ds41_idx_switch(0).min_live == 0 && !ds41_idx_switch(0).balance, nm, "v 0");
    expect(ds41_idx_switch(1).min_live == 0 && ds41_idx_switch(1).balance, nm, "v 1");
    expect(ds41_idx_switch(-1).min_live == 0 && !ds41_idx_switch(-1).balance, nm, "v -1 (unread)");
    {
        const Ds41IdxSwitch s = ds41_idx_switch(1 + 2 * 16 + 2048 * 9);
        expect(s.balance && s.min_live == 16 * 1024 && s.min_rows == 9, nm, "v 1 + 2 x 16 + 2048 x 9", s.min_live, s.min_rows);
        const Ds41IdxSwitch t = ds41_idx_switch(2 * 8);
        expect(!t.balance && t.min_live == 8 * 1024 && t.min_rows == 2, nm, "v 16", t.min_live, t.min_rows);
    }
    for (int v : { 0, 1, 3, 17, 33, 2047, 1 + 2 * 4 + 2048 * 48 })
        expect(ds41_idx_switch_known(v), nm, "a value refused", v);
    for (int v : { -1, 2048, 2049, 1 + 2048 * 49 + 2, 1 + 2048 * 5 })
        expect(!ds41_idx_switch_known(v), nm, "a value taken", v);
    std::printf("%-48s T 1..200 x worlds 1-4 x irows 48 / 96: inactive values keep the deal, the short deal where "
                "it must be, the form guard, the switch's fields\n", nm);
}

/* (g) tp8 loop P99, lever TK2 (libr4d fn4 ix_lds bit 6): index_topk's one-block-a-row kernel over rows past 8,192 keys
 * compacts the keys at or above the K-th key's digit into LDS after the 11-bit histogram (2 plane reads) or the 22-bit one
 * (3), else reads the plane 4 times as before. Each plane below: the selection under ix_lds 64 = under 0 (the stock kernel),
 * byte for byte, = the host's (score desc, position asc, in position order, -1 after); the rows' paths by the kernel's own
 * counters (compacted at 11 / 22 bits, not fitting, every candidate taken, <= 8,192 keys) = the plane's design; the split
 * form (<= 16 rows with scratch) ignores the bit. Mutation 7 (the K-th key's bucket left out of the pairs) must differ. */
struct Tk2Plane {
    Fix f;                       /* C, ratio, pos only */
    std::vector<float> sc;       /* [M, C] */
};

Tk2Plane tk2_plane(uint32_t seed, int M, int64_t C, int kind, const std::vector<int64_t>& reach) {
    Tk2Plane p;
    p.f.C = C;
    p.f.ratio = 1;
    p.f.M = M;
    for (int m = 0; m < M; ++m) p.f.pos.push_back((int32_t)((m < (int)reach.size() ? reach[(size_t)m] : C) - 1));
    p.sc.assign((size_t)(M * C), 0.f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(1e-7f, 1.f);
    for (int m = 0; m < M; ++m)
        for (int64_t j = 0; j < C; ++j) {
            float& v = p.sc[(size_t)(m * C + j)];
            const float u = u01(rng);
            switch (kind) {
            case 0: v = -std::log(u) * 3.f; break;                       /* exponential tail: the K-th bucket small */
            case 1: v = 96.f + 2.f * u; break;                           /* a narrow band: one 11-bit bucket, ~80 keys a 22-bit one */
            case 2: v = (j % 61 == 7) ? 6.f + u : (j % 3 == 0 ? 5.f : 4.f * u); break;   /* ~6,560 keys exactly at the K-th value */
            case 3: v = (j % 50 == 1) ? -std::log(u) : -INFINITY; break; /* 400 candidates of 20,000: every one taken */
            case 4: v = -1.f - (-std::log(u)) * 3.f; break;              /* negative keys (the key's complemented half) */
            case 5: {                                                     /* the exponential tail with special values */
                v = -std::log(u) * 3.f;
                const int r = (int)(j % 97);
                if (r == 3) v = NAN;
                else if (r == 5) v = -INFINITY;
                else if (r == 11 && j % 5 == 0) v = INFINITY;
                else if (r == 13) v = (j & 1) ? -0.0f : 0.0f;
                else if (r == 17) v = -3.4028235e38f;
                else if (r == 19) v = 1e-40f;
                else if (r == 23) v = 25.f;                              /* ties above the K-th key */
                break;
            }
            default: v = 0.f;
            }
        }
    return p;
}

/* path counts want[5] (-1 = not checked); returns the selections that differ from the stock kernel's */
int64_t tk2_case(const char* name, const Tk2Plane& p, const int32_t* keep, int block, int k, const std::vector<long long>& want,
                 int mut = 0) {
    const int64_t M = p.f.M;
    std::vector<int32_t> s0((size_t)(M * k), 0x55555555), s1((size_t)(M * k), 0x33333333), sh((size_t)(M * k), 0x44444444);
    r4d_ix_lds_set(0);
    expect(topk(r4d_rad_ds41_index_topk, p.f, p.sc.data(), M, keep, p.f.pos.data(), block, k, false, s0.data()) == RAD_OK, name,
           "index_topk ix_lds 0");
    r4d_ix_lds_set(64);
    rad_ix_tk2_count(1);
    unsigned long long z[5], c[5] = { 0, 0, 0, 0, 0 };
    rad_ix_tk2_rows(z, 5, 1);
    if (mut) r4d_ix_mutate(mut);
    expect(topk(r4d_rad_ds41_index_topk, p.f, p.sc.data(), M, keep, p.f.pos.data(), block, k, false, s1.data()) == RAD_OK, name,
           "index_topk ix_lds 64");
    r4d_ix_mutate(0);
    expect(rad_ix_tk2_rows(c, 5, 1) == 5, name, "TK2's counters read");
    rad_ix_tk2_count(0);
    r4d_ix_lds_set(0);
    int64_t d = 0;
    for (int64_t i = 0; i < M * k; ++i) d += s0[(size_t)i] != s1[(size_t)i];
    if (mut) {
        std::printf("%-48s mutation %d: %lld of %lld selection words differ from the stock kernel's (must be > 0)\n", name, mut,
                    (long long)d, (long long)(M * k));
        return d;
    }
    host_topk(p.f, p.sc.data(), M, keep, p.f.pos.data(), block, k, sh.data());
    int64_t dh = 0;
    for (int64_t i = 0; i < M * k; ++i) dh += sh[(size_t)i] != s0[(size_t)i];
    expect(d == 0, name, "TK2's selection differs from the stock kernel's", d, M * k);
    expect(dh == 0, name, "the stock kernel's selection differs from the host's", dh, M * k);
    int64_t bad = 0;
    for (int i = 0; i < 5; ++i) bad += want[(size_t)i] >= 0 && (long long)c[i] != want[(size_t)i];
    expect(bad == 0, name, "TK2's row paths differ from the plane's design", bad, 5);
    std::printf("%-48s %lld rows x %lld, top %d%s: selection = stock = host (%lld words); rows compacted at 11 bits %llu, "
                "at 22 bits %llu, not fitting %llu, every candidate taken %llu, <= 8,192 keys %llu\n",
                name, (long long)M, (long long)p.f.C, k, keep ? " (keep)" : "", (long long)(M * k), c[0], c[1], c[2], c[3], c[4]);
    return d + dh;
}

void tk2_cases() {
    const int64_t C = 20000;
    const int M = 5;
    tk2_case("TK2 exponential tail", tk2_plane(91, M, C, 0, {}), nullptr, 1, 512, { M, 0, 0, 0, 0 });
    tk2_case("TK2 narrow band (22 bits)", tk2_plane(92, M, C, 1, {}), nullptr, 1, 512, { 0, M, 0, 0, 0 });
    tk2_case("TK2 ~6,560 ties at the K-th key (no fit)", tk2_plane(93, M, C, 2, {}), nullptr, 1, 512, { 0, 0, M, 0, 0 });
    tk2_case("TK2 400 candidates (every one taken)", tk2_plane(94, M, C, 3, {}), nullptr, 1, 512, { 0, 0, 0, M, 0 });
    tk2_case("TK2 negative keys", tk2_plane(95, M, C, 4, {}), nullptr, 1, 512, { M, 0, 0, 0, 0 });
    tk2_case("TK2 special values", tk2_plane(96, M, C, 5, {}), nullptr, 1, 512, { M, 0, 0, 0, 0 });
    /* rows of several reaches in one launch: <= 8,192 keys (the stock row), 8,193, a short and a full row */
    tk2_case("TK2 reaches 5,000 / 8,192 / 8,193 / 12,000 / 20,000", tk2_plane(97, M, C, 0, { 5000, 8192, 8193, 12000, 20000 }),
             nullptr, 1, 512, { 3, 0, 0, 0, 2 });
    tk2_case("TK2 top 2048", tk2_plane(98, M, C, 0, {}), nullptr, 1, 2048, { M, 0, 0, 0, 0 });
    tk2_case("TK2 top 64", tk2_plane(99, M, C, 4, {}), nullptr, 1, 64, { M, 0, 0, 0, 0 });
    tk2_case("TK2 top 4,200 (> the pairs: no fit)", tk2_plane(100, M, C, 0, {}), nullptr, 1, 4200, { 0, 0, M, 0, 0 });
    /* keep: the kept walk (block 8, 2,000 of 2,500 blocks = 16,000 entries) and, past the list (4,500 of 5,000 blocks of 4),
     * the position walk through keep's bits */
    {
        const Tk2Plane p = tk2_plane(101, M, C, 0, {});
        std::mt19937 rng(102);
        for (const auto& kb : { std::pair<int, int>{ 8, 2000 }, std::pair<int, int>{ 4, 4500 } }) {
            const int block = kb.first, nb = (int)((C + block - 1) / block), KW = (int)keep_words(C, block);
            std::vector<int32_t> keep((size_t)(M * KW), 0);
            for (int m = 0; m < M; ++m) {
                std::vector<int> b((size_t)nb);
                for (int i = 0; i < nb; ++i) b[(size_t)i] = i;
                std::shuffle(b.begin(), b.end(), rng);
                for (int i = 0; i < kb.second; ++i) keep[(size_t)(m * KW + b[(size_t)i] / 32)] |= (int32_t)(1u << (b[(size_t)i] % 32));
            }
            tk2_case(block == 8 ? "TK2 keep, kept walk (2,000 of 2,500 blocks)" : "TK2 keep, position walk (4,500 of 5,000)", p,
                     keep.data(), block, 512, { M, 0, 0, 0, 0 });
        }
    }
    /* the split form (<= 16 rows with scratch: 40,000 positions = 5 chunks) ignores the bit: the same selection, no TK2 row */
    {
        const Tk2Plane p = tk2_plane(103, 4, 40000, 0, {});
        std::vector<int32_t> s0(4 * 512, 0x55555555), s1(4 * 512, 0x33333333);
        r4d_ix_lds_set(0);
        expect(topk(r4d_rad_ds41_index_topk, p.f, p.sc.data(), 4, nullptr, p.f.pos.data(), 1, 512, true, s0.data()) == RAD_OK,
               "TK2 split form", "ix_lds 0");
        r4d_ix_lds_set(64);
        rad_ix_tk2_count(1);
        unsigned long long z[5], c[5] = { 0, 0, 0, 0, 0 };
        rad_ix_tk2_rows(z, 5, 1);
        expect(topk(r4d_rad_ds41_index_topk, p.f, p.sc.data(), 4, nullptr, p.f.pos.data(), 1, 512, true, s1.data()) == RAD_OK,
               "TK2 split form", "ix_lds 64");
        rad_ix_tk2_rows(c, 5, 1);
        rad_ix_tk2_count(0);
        r4d_ix_lds_set(0);
        int64_t d = 0;
        for (size_t i = 0; i < s0.size(); ++i) d += s0[i] != s1[i];
        expect(d == 0 && c[0] + c[1] + c[2] + c[3] + c[4] == 0, "TK2 split form", "the split form took the bit", d,
               (long long)(c[0] + c[1] + c[2] + c[3] + c[4]));
        std::printf("%-48s 4 rows x 40,000 with scratch: the split form's selection under 64 = under 0, 0 TK2 rows\n", "TK2 split form");
    }
    /* the mutation control: the K-th key's bucket left out (count check off) must change selections */
    const int64_t m1 = tk2_case("TK2 MUTATION 7 (exponential tail)", tk2_plane(91, M, C, 0, {}), nullptr, 1, 512, {}, 7);
    expect(m1 > 0, "TK2 mutation", "the K-th key's bucket left out was not caught (11 bits)", m1, 0);
    const int64_t m2 = tk2_case("TK2 MUTATION 7 (narrow band, 22 bits)", tk2_plane(92, M, C, 1, {}), nullptr, 1, 512, {}, 7);
    expect(m2 > 0, "TK2 mutation", "the K-th key's bucket left out was not caught (22 bits)", m2, 0);
}

}  // namespace

int main(int argc, char** argv) {
    const bool longrun = argc > 1 && !std::strcmp(argv[1], "--long");
    if (argc > 1 && !std::strcmp(argv[1], "--tk2")) {   /* (g) alone (tp8 loop P99) */
        tk2_cases();
        std::printf("ds41 indexer (g) only: %d checks, %d failure(s)\n", g_check, g_fail);
        return g_fail ? 1 : 0;
    }
    const Ref ref = load_libref();
    if (!ref.score || !ref.cand || !ref.topk)
        std::printf("note: libref not loadable (set RADIANCE_HOME): its checks are skipped\n");
    /* DeepSeek-V4.1-Flash's geometry: 32 heads of 128, top-512 positions, 2048 candidate blocks of
     * 8 at the candidate layer (ratio 1); smaller selections where the context is short. */
    {
        /* a prefill chunk of 64 rows at 4,936.. beside two decode rows of another sequence */
        const Fix f = make(11, 32, 1, { { 2, 3100 }, { 64, 4999 } });
        restriction("WMMA, chunk beside decode rows", f, 8, 64, 128, ref);
        restriction("WMMA, block 3", f, 3, 100, 96, ref);
    }
    {
        const Fix f = make(12, 20, 2, { { 52, 2499 * 2 + 1 } });
        restriction("WMMA, 20 heads, ratio 2", f, 8, 40, 64, ref);
    }
    {
        const Fix f = make(13, 32, 1, { { 1, 4800 }, { 3, 4999 } });
        restriction("scalar, decode rows", f, 8, 64, 128, ref);
        restriction("scalar, every block kept", f, 8, 4096, 128, ref);
    }
    {
        /* rows past 2^18: decode rows of two sequences, DeepSeek's block 8 / 2048 blocks / top 512 */
        const Fix f = make(14, 32, 1, { { 1, 262144 + 1000 }, { 2, 299999 } });
        restriction("scalar, 300k context", f, 8, 2048, 512, ref);
    }
    {
        /* index_topk over the kept blocks only: more kept blocks a row than the one-block-a-row
         * kernel lists (4500 > 4096: it walks the positions), the split form dealing them over
         * its chunks; and block 2 / block 1 with every block kept (the split's lists fit at block
         * 2, not at block 1: it walks the positions) */
        const Fix f = make(18, 16, 1, { { 3, 39999 } });
        restriction("kept walk, 4500 of 5000 blocks", f, 8, 4500, 256, ref);
        restriction("kept walk, block 2, all kept", f, 2, 20000, 128, ref);
        restriction("kept walk, block 1, 30000 kept", f, 1, 30000, 128, ref);
    }
    {
        /* (c): packed keys, both forms, ratio 1 and 2 */
        packed_keys("mxfp4 keys, scalar, decode rows", make(21, 32, 1, { { 1, 4800 }, { 3, 4999 } }), 8, 64, ref);
        packed_keys("mxfp4 keys, WMMA, 66 rows", make(22, 32, 1, { { 2, 3100 }, { 64, 4999 } }), 8, 64, ref);
        packed_keys("mxfp4 keys, WMMA, 20 heads, ratio 2", make(23, 20, 2, { { 52, 2499 * 2 + 1 } }), 8, 40, ref);
        packed_keys("mxfp4 keys, scalar, ratio 2", make(24, 32, 2, { { 3, 4001 } }), 8, 40, ref);
    }
    {
        /* (b): 200 prefill rows in runs of <= 64 (4 runs of 50, WMMA); and 130 rows in runs of
         * <= 48 (3 runs of 44, scalar) */
        const Fix f = make(15, 32, 1, { { 200, 6199 } });
        deal("row split, 200 rows, runs <= 64", f, 64, 8, 64, 128);
        const Fix g = make(16, 16, 1, { { 3, 2000 }, { 127, 5000 } });
        deal("row split, 130 rows, runs <= 48", g, 48, 8, 48, 96);
        /* the balanced deal where the plain one leaves ranks short (a mixed step: decode rows beside
         * a prefill chunk; 3 runs of 87 -> 4 of 65 at worlds 2 and 4), and at ratio 2 (4 runs of 100,
         * dealt 2 / 2 / 0 at world 3 -> 6 of 67, 2 a rank); widths past kDs41SplitMinLive, so split */
        const Fix h = make(25, 16, 1, { { 3, 4400 }, { 257, 5000 } });
        deal("row split, 260 rows, runs <= 128", h, 128, 8, 64, 128);
        const Fix i = make(26, 16, 2, { { 400, 8399 } });
        deal("row split, 400 rows, ratio 2, runs <= 128", i, 128, 8, 48, 96);
    }
    {
        /* (d) tp8 loop D87: decode / verify steps of one run dealt over the ranks -- 10 rows of 3 sequences (3 / 5 / 2,
         * reach 3,000-5,000, ratio 1), a c8 lane's 21 rows of 4 sequences (ratio 1), 3 one-row sequences (ratio 2: the
         * source layers 2 / 8 / 14); the scalar decode form and BEST's (ix_lds 6); then the mutation, which must differ */
        short_rules();
        const Fix a = make(31, 32, 1, { { 3, 4999 }, { 5, 4200 }, { 2, 3000 } });
        const Fix b = make(32, 16, 1, { { 5, 4999 }, { 6, 4500 }, { 4, 4000 }, { 6, 3500 } });
        const Fix c = make(33, 32, 2, { { 1, 4001 }, { 1, 3501 }, { 1, 2999 } });
        for (int ixl : { 0, 6 }) {
            short_deal("short split, 10 decode rows, 3 sequences", a, 8, 64, 128, ixl);
            short_deal("short split, 21 rows (a c8 lane)", b, 8, 48, 96, ixl);
            short_deal("short split, 3 one-row sequences, ratio 2", c, 8, 40, 64, ixl);
        }
        const int64_t m = short_deal("short split MUTATION (gather one row late)", a, 8, 64, 128, 6, 1);
        expect(m > 0, "short split mutation", "the gather one row late was not caught", m, 0);
    }
    {
        /* (e) tp8 loop LC4: the served decode path (ix_lds 6 + D87's deal) over lossless MXFP4 keys = the bf16 cache's -- the
         * same three fixture shapes as (d) (10 rows of 3 sequences, a c8 lane's 21 rows of 4, 3 one-row sequences at ratio 2:
         * the source layers 2 / 8 / 14), then the mutation, which must differ */
        packed_served("mxfp4 served, 10 decode rows, 3 sequences", make(41, 32, 1, { { 3, 4999 }, { 5, 4200 }, { 2, 3000 } }), 8,
                      64, 128);
        packed_served("mxfp4 served, 21 rows (a c8 lane)", make(42, 16, 1, { { 5, 4999 }, { 6, 4500 }, { 4, 4000 }, { 6, 3500 } }),
                      8, 48, 96);
        packed_served("mxfp4 served, 3 one-row sequences, ratio 2", make(43, 32, 2, { { 1, 4001 }, { 1, 3501 }, { 1, 2999 } }), 8,
                      40, 64);
        /* a prefill-height step on the WMMA form under ix_lds 6 (BFR's rounding as selects): 2 decode rows beside a 64-row chunk */
        packed_served("mxfp4 served, 66 rows (WMMA prefill height)", make(44, 32, 1, { { 2, 3100 }, { 64, 4999 } }), 8, 64, 128, 0,
                      false);
        const int64_t m = packed_served("mxfp4 served MUTATION (one scale byte)",
                                        make(41, 32, 1, { { 3, 4999 }, { 5, 4200 }, { 2, 3000 } }), 8, 64, 128, 1);
        expect(m > 0, "mxfp4 served mutation", "a scale byte one higher was not caught", m, 0);
    }
    {
        /* (f) tp8 loop LC5 (a), lever MXU (ix_lds bit 3): the branch-free unpack exhaustively, then (e)'s served path at ix_lds 14
         * (BEST's 6 + MXU) over the packed cache = the bf16 cache's bits -- the same shapes (D87's deal at worlds 2 / 4, keep, ratio
         * 2, 16 heads = the HT 1 forms, a prefill-height step), a 7 (IX-LDSR2's bit beside, no keep: the LDS form takes the
         * prefill-height run) and the mutation, which must differ under 14 too */
        mxu_unpack_exhaustive();
        packed_served("mxfp4 MXU, 10 decode rows, 3 sequences", make(41, 32, 1, { { 3, 4999 }, { 5, 4200 }, { 2, 3000 } }), 8, 64,
                      128, 0, true, 14);
        packed_served("mxfp4 MXU, 21 rows (a c8 lane)", make(42, 16, 1, { { 5, 4999 }, { 6, 4500 }, { 4, 4000 }, { 6, 3500 } }), 8,
                      48, 96, 0, true, 14);
        packed_served("mxfp4 MXU, 3 one-row sequences, ratio 2", make(43, 32, 2, { { 1, 4001 }, { 1, 3501 }, { 1, 2999 } }), 8, 40,
                      64, 0, true, 14);
        packed_served("mxfp4 MXU, 66 rows (WMMA prefill height)", make(44, 32, 1, { { 2, 3100 }, { 64, 4999 } }), 8, 64, 128, 0,
                      false, 14);
        packed_served("mxfp4 MXU + LDSR2, 66 rows", make(44, 32, 1, { { 2, 3100 }, { 64, 4999 } }), 8, 64, 128, 0, false, 15);
        packed_served("mxfp4 MXU no BFR, 10 decode rows", make(41, 32, 1, { { 3, 4999 }, { 5, 4200 }, { 2, 3000 } }), 8, 64, 128,
                      0, true, 10);
        const int64_t m = packed_served("mxfp4 MXU MUTATION (one scale byte)",
                                        make(41, 32, 1, { { 3, 4999 }, { 5, 4200 }, { 2, 3000 } }), 8, 64, 128, 1, true, 14);
        expect(m > 0, "mxfp4 MXU mutation", "a scale byte one higher was not caught under ix_lds 14", m, 0);
    }
    /* (g) tp8 loop P99, lever TK2 (ix_lds bit 6) */
    tk2_cases();
    if (longrun) {
        const Fix f = make(17, 16, 1, { { 49, 299999 } });
        restriction("WMMA, 300k context (--long)", f, 8, 2048, 512, ref);
    }
    std::printf("ds41 indexer: %d checks, %d failure(s)\n", g_check, g_fail);
    return g_fail ? 1 : 0;
}
