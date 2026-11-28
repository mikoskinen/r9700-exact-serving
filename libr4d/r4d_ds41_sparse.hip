// R4D -- DeepSeek-V4.1's sparse ops. Each kernel rounds where its libref function does
// (libref/ref_sparse_kv.cpp) and sums in libref's order, so the outputs are libref's bits:
//
//   index_score       one thread an entry (or HS waves an entry group, each a slice of the heads,
//                     the head sum then closed in head order from LDS): the dot in d order,
//                     rounded to bf16, relu x the rounded head weight, rounded, the head sum in head
//                     order, rounded. With `keep` (index_candidates' bits, the candidate restriction)
//                     an entry outside the kept blocks scores -inf without a key read, and every
//                     kept entry is computed by the same instructions as without keep (same bits).
//   index_candidates  one 1024-thread block a row: block maxima, the newest block pinned, an
//   index_topk        exact radix select of the k largest (value desc, position asc: libref's
//                     partial_sort order), then an ordered compaction. index_topk at decode
//                     heights over long rows splits a row into chunks (each keeps its exact top-k,
//                     which holds every global winner) and merges them in a second launch.
//   attn_sparse_sink  one workgroup a (d half, head group, row): every score q.k in d order (keys
//                     transposed through a wave-private LDS tile so the loads stay coalesced), the
//                     max, p = exp(s - max) by glibc's expf algorithm (the same double table and
//                     polynomial, so p is std::exp's float), sum p and sum p k in key order, then
//                     exp(sink - max), the division and one bf16 rounding.
//
// q.k and q_h.k_j multiply two bf16 values, exact in f32, so a fused multiply-add rounds exactly
// where libref's multiply-then-add does; p k is not exact and stays an unfused multiply and add.
//
// Prefill heights (more than kWmRows = 48 rows a pass) take WMMA forms instead, which are NOT
// libref's bits (kbench tolerance): attn_sparse_sink with an online softmax, v_exp_f32 and P as
// bf16 hi + lo; index_score with only the dot's summation order changed (every rounding after it
// is libref's). The decode band keeps the exact kernels, so speculative verify reproduces decode.
// (fn4 ix_lds bit 1, lever IXW: index_score's decode band on the WMMA form too -- every height the same form.)
// (fn4 ix_lds bit 2, lever BFR, tp8 loop P38: the WMMA forms' roundings without a branch -- the same bits.)
#include "r4d.h"
#include "r4d_ika.h"   // lever IKA (DRAFTER track round 50): R4D_IKA_ENTRY()
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_ds41_qrt.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#include <atomic>
#include <climits>
#include <map>
#include <mutex>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

/* The ops' dynamic LDS. tests/r4d_emu runs these sources on the host, which has no extern
 * __shared__: there it is the launch's dynamic LDS, read at each use. */
#ifdef R4D_EMU_HOST
#define r4d_ds41_sparse_dyn ((unsigned char*)emu_dyn_lds())
#else
extern __shared__ __align__(16) unsigned char r4d_ds41_sparse_dyn[];
#endif

/* ================================================================== KVRAM: host-backed KV groups (24.11.2026)
 * The engine names every host-backed group's layer once it is carved (rad_kernel_kv_host_rows, rad_abi.h): the slot
 * pool's base for that layer (what a RAD_KV operand of the layer resolves to), the group's residency map and the
 * layer's host mirror rows. A launch whose compressed cache is such a base reads block b through the map (r4d_kvhb_find
 * in attn_setup / lat_setup: DsAttnArgs::cres / chost) and entry_store writes both copies. Unnamed bases: as before. */
struct R4dKvHb {
    const void* slots;
    const int32_t* res;
    const unsigned char* host;
    long n_blocks, row;
};
static R4dKvHb g_kvhb[512];
static int g_kvhb_n = 0;
static std::mutex g_kvhb_mu;
static const R4dKvHb* r4d_kvhb_find(const void* slots) {
    const int n = __atomic_load_n(&g_kvhb_n, __ATOMIC_ACQUIRE);
    for (int i = 0; slots && i < n; ++i)
        if (g_kvhb[i].slots == slots) return &g_kvhb[i];
    return nullptr;
}
extern "C" int rad_kernel_kv_host_rows(const void* slots, const int32_t* res, const void* host, int64_t n_blocks,
                                       int64_t row) {
    std::lock_guard<std::mutex> lk(g_kvhb_mu);
    if (!slots) {   /* clear the table (a new carve) */
        __atomic_store_n(&g_kvhb_n, 0, __ATOMIC_RELEASE);
        return 0;
    }
    if (!res || !host || n_blocks <= 0 || row <= 0) return -1;
    for (int i = 0; i < g_kvhb_n; ++i)
        if (g_kvhb[i].slots == slots) {
            g_kvhb[i] = R4dKvHb{ slots, res, (const unsigned char*)host, (long)n_blocks, (long)row };
            return 0;
        }
    if (g_kvhb_n >= (int)(sizeof g_kvhb / sizeof g_kvhb[0])) return -1;
    g_kvhb[g_kvhb_n] = R4dKvHb{ slots, res, (const unsigned char*)host, (long)n_blocks, (long)row };
    __atomic_store_n(&g_kvhb_n, g_kvhb_n + 1, __ATOMIC_RELEASE);
    return 0;
}

namespace {

constexpr float kDsInf = __builtin_huge_valf();

/* ================================================================== scalar helpers */

/* rad_f32_to_bf16 (abi/rad_plugin.h): NaN quieted, everything else to nearest even. */
__device__ __forceinline__ uint32_t ds_bf16_bits(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ((u >> 16) | 0x0040u) & 0xffffu;
    return ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16) & 0xffffu;
}
__device__ __forceinline__ float ds_round_bf16(float f) { return __uint_as_float(ds_bf16_bits(f) << 16); }
__device__ __forceinline__ float ds_bf(uint32_t h) { return __uint_as_float((h & 0xffffu) << 16); }
/* tp8 loop P38 (lever BFR, fn4 ix_lds bit 2): ds_round_bf16 without a branch. ds_bf16_bits' NaN test is an early return,
 * which clang keeps as a divergent if / else around every call (exec-mask saves + SALU + s_wait_alu, both sides issued):
 * index_score's WMMA tile loop (HT 2, no keep, gfx1201) is 1,334 instructions for its 16 WMMAs, 159 of them exec saves and
 * 270 s_wait_alu, for 33 roundings a tile. Here both words are formed and the quiet NaN is SELECTED when isnan(f) -- the
 * same function for every input: NaN -> (u & 0xffff0000) | 0x00400000 = (((u >> 16) | 0x40) & 0xffff) << 16; otherwise
 * (u + 0x7fff + lsb) & 0xffff0000 = ((u + 0x7fff + lsb) >> 16 & 0xffff) << 16 (no carry out of the word: the largest
 * non-NaN word, -inf 0xff800000, + 0x8000 stays below 2^32). The loop becomes 415 instructions (VALU slots 458 -> 267 =
 * 212 + 39 cndmask + 16 dual-issue pairs, 2 exec saves, 51 waits). Every finite / infinite score is bit for bit; a NaN score
 * is a NaN, its payload / sign the f32 add's / multiply's operand order (the compiler's per instantiation, the stock form's
 * too), which index_topk (v > -inf) and index_candidates (bs < v) do not read. M 2 = the selftest's mutation 6 only (NOT
 * exact): an infinity taken for a NaN, so a check
 * whose data reaches the non-finite path (overflowing dots) must see it. */
template <int M>
__device__ __forceinline__ float ds_round_bf16_sel(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t rn = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    const uint32_t qn = (u & 0xffff0000u) | 0x00400000u;
    const bool nan = M == 2 ? (u & 0x7fffffffu) >= 0x7f800000u : __builtin_isnan(f);
    return __uint_as_float(nan ? qn : rn);
}
/* BF 0: ds_round_bf16 (the program before); 1: the select form (lever BFR); 2: its mutation (tests only). */
template <int BF>
__device__ __forceinline__ float ds_rbf(float f) {
    if constexpr (BF == 0) return ds_round_bf16(f);
    else return ds_round_bf16_sel<BF>(f);
}

/* libref's seq_of_row: the s with cu[s] <= row < cu[s+1], by bisection. */
__device__ __forceinline__ int ds_seq_of_row(const int* cu, long cs, int S, long row) {
    int lo = 0, hi = S;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if ((long)cu[(long)mid * cs] <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}

/* glibc's expf (sysdeps/ieee754/flt-32/e_expf.c, EXP2F_TABLE_BITS 5): 2^(k/32) from a table and a
 * cubic for 2^(r/32), in double, rounded once to float. A host replica of exactly these steps
 * matched libm's expf on 685k arguments (subnormal and overflow edges included). */
__constant__ unsigned long long kDsExp2fTab[32] = {
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull,
    0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
    0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
    0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
    0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull,
    0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull,
    0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull,
};
__device__ __forceinline__ float ds_expf(float x) {
    const uint32_t ux = __float_as_uint(x);
    const uint32_t abstop = (ux >> 20) & 0x7ffu;
    if (abstop >= 0x42bu) {                          /* |x| >= 88, or inf/nan */
        if (ux == 0xff800000u) return 0.0f;
        if (abstop >= 0x7f8u) return x + x;
        if (x > 0x1.62e42ep6f) return kDsInf;
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double xd = (double)x;
    double z = 0x1.71547652b82fep+5 * xd;            /* x * 32 / ln 2 */
    double kd = z + 0x1.8p+52;
    const unsigned long long ki = (unsigned long long)__double_as_longlong(kd);
    kd -= 0x1.8p+52;
    const double r = z - kd;
    unsigned long long t = kDsExp2fTab[ki % 32];
    t += ki << 47;
    const double s = __longlong_as_double((long long)t);
    z = 0x1.c6af84b912394p-20 * r + 0x1.ebfce50fac4f3p-13;
    const double r2 = r * r;
    double y = 0x1.62e42ff0c52d6p-6 * r + 1.0;
    y = z * r2 + y;
    y = y * s;
    return (float)y;
}

/* An order-preserving image of a float with -0 folded onto +0 (libref's comparator calls them
 * equal). A candidate is > -inf, so its key is > 0x007fffff; 0 marks "not a candidate". */
__device__ __forceinline__ uint32_t ds_key(float v) {
    const uint32_t u = __float_as_uint(v + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ void ds_wave_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

/* ================================================================== index_score */
/* q, w and pos start at the run's first row (row_part); row0 is that row's index in cu_seqlens.
 * M is the score's rows (the pass height, which picks the form), Mv how many of them the step
 * holds: a row from Mv on is past the step and scores -inf without a read. */
struct DsScoreArgs {
    const uint16_t* q;
    const uint16_t* w;
    const uint16_t* kc;
    const int* bt;
    const int* pos;
    const int* cu;
    float* sc;
    /* keep (optional): index_candidates' bits, row m for score row m, a bit a block of `block`
     * positions (bshift = log2(block) for a power of two, else -1); null scores every entry. */
    const int* keep;
    long qr, wr, wc, btr, btc, nblk, ps, cs, sr, scs, row0, kr, kcs;
    int nbt, S, M, Mv, C, H, ratio, cbs, slot, block, bshift;
    int kmx;                                         /* key_format mxfp4: the cache holds packed keys */
    /* KVIX (28.11.2026; the index keys host-backed, rad_kv_group_host_backed_all): non-null when kc is a slot pool of a host-backed
     * group -- block blk is kres[blk]'s slot of kc when >= 0, else its row of the host mirror khost (the same bytes: the writer
     * keeps both, the engine copies before it maps); nblk is then the group's id space. Null: kc addressed by block as before. */
    const int* kres;
    const unsigned char* khost;
    float wscale;
    /* lever IX-NI (ds41-int9b, libr4d fn4 ix_ni): 1 = no -inf is written past a row's reach (a row from Mv on: none
     * at all) -- index_topk reads a row only below its reach (ds_topk_reach), and index_candidates under ix_ni only
     * below it too (DsBlockKey::lim), so no reader sees those words; 0 = every word to C as before. 2 = the selftest's
     * mutation control (r4d_i9b_mutate 4: the row's last live entry left unwritten too -- NOT exact). */
    int ni;
};

/* ---- MXFP4 index keys (index_score key_format mxfp4, entry_store format mxfp4): an n-value key as
 * n/2 bytes of e2m1 codes (value 2i in byte i's low nibble, 2i+1 in its high nibble; bit 3 the
 * sign), then n/32 ue8m0 scale bytes (a block of 32 values each, scale 2^(e-127)), then zeros to a
 * multiple of 16 bytes: 80 bytes (40 bf16 slots) for the 128-value key. The scale is quant_roundtrip's
 * (fp4_e2m1, ue8m0, block 32): the power of two at or above max(amax, 6 x 2^-126) x f32(1/6). For
 * values that rule already produced (every index key deepseek41 stores) the codes are exact and the
 * unpacked bf16 is the stored bf16, bit for bit: such a block is c_i 2^k with c_i e2m1 codes, and
 * the rule on it picks 2^k / 2^j with c_max 2^j in (3, 6], where every |c_i| <= c_max times 2^j is
 * again a code (docs/OPS.md). */
__host__ __device__ constexpr int ds_mx4_bytes(int n) { return (n / 2 + n / 32 + 15) / 16 * 16; }
constexpr int kDsMx4Bytes = ds_mx4_bytes(128);       /* 80 */

/* bf16 bits of e2m1 code c (bit 3 the sign) times 2^(e-127), e >= 1 (the scale floor): exponent
 * e + (m >> 1) - 1 for magnitude code m = 1..7 (0.5, 1, 1.5, 2, 3, 4, 6), mantissa 0x40 at m = 3, 5,
 * 7; 0.5 x 2^-126 is bf16's denormal 0x0040. */
__host__ __device__ __forceinline__ uint32_t ds_mx4_bf16(uint32_t c, uint32_t e) {
    const uint32_t m = c & 7u, s = (c & 8u) << 12;
    if (m == 0u) return s;
    const uint32_t E = e + (m >> 1) - 1u;
    if (E == 0u) return s | 0x40u;
    return s | (E << 7) | ((m & 1u) && m > 1u ? 0x40u : 0u);
}
/* Eight codes (a word, value i at bits 4i) at scale byte e -> four bf16 pairs (value 2t low). */
__device__ __forceinline__ uint4 ds_mx4_unpack8(uint32_t w, uint32_t e) {
    uint32_t o[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
        o[t] = ds_mx4_bf16((w >> (8 * t)) & 15u, e) | (ds_mx4_bf16((w >> (8 * t + 4)) & 15u, e) << 16);
    return make_uint4(o[0], o[1], o[2], o[3]);
}
/* tp8 loop LC5 (a), lever MXU (DECODE round 89, fn4 ix_lds bit 3): ds_mx4_unpack8's bits without a branch or a select a
 * value. ds_mx4_bf16's two early returns and its exponent arithmetic are ~10-14 VALU a value in the WMMA forms' tile loop
 * (a lane unpacks 64 values a 16-entry tile, every row again), which is why a one-row index_score over MXFP4 keys ran 2.8x
 * the bf16 cache's (tp8 loop lq303-prep ixd87, 64k ratio 1: 144.9 vs 51.4 us) although it reads 80 bytes an entry, not 256.
 * Here a group of four codes becomes four OCP e4m3 bytes by one byte permute (the e2m1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4,
 * 6 ARE e4m3 values: 0x00 0x30 0x38 0x3C 0x40 0x44 0x48 0x4C, the code's sign bit moved to bit 7), gfx12's
 * v_cvt_pk_f32_fp8 makes their f32 (exact), one multiply by sc = 2^(e-127) scales them (exact: a power of two; 0.5 x 2^-126
 * is f32's subnormal 0x00400000, kept -- denorm mode 3, as ds_e4m3_half), and the bf16 is the f32's high half (exact: at
 * most two significant bits). About three instructions a value. The same bits as ds_mx4_unpack8(w, e) for every code at
 * every e in 1 .. 254 whose value e2m1(c) 2^(e-127) is a finite bf16 -- every key entry_store's rule writes from finite
 * bf16 values (e <= 253, and at 253 no code above 4); outside that (a value past bf16's range) this form gives the f32's
 * infinity where ds_mx4_bf16 wraps its exponent. tests/r4d_emu ds41idx (f) checks all 16 codes x 256 scale bytes. */
__device__ __forceinline__ float ds_mx4_scale(uint32_t e) { return __uint_as_float(e << 23); }
__device__ __forceinline__ uint4 ds_mx4_unpack8_fast(uint32_t w, float sc) {
    constexpr uint32_t kLo = 0x3C383000u, kHi = 0x4C484440u;   /* e4m3 of the magnitudes 0 .. 3 | 4 .. 7 */
    const uint32_t fe = __builtin_amdgcn_perm(kHi, kLo, w & 0x07070707u) | ((w & 0x08080808u) << 4);   /* values 0, 2, 4, 6 */
    const uint32_t fo = __builtin_amdgcn_perm(kHi, kLo, (w >> 4) & 0x07070707u) | (w & 0x80808080u);   /* values 1, 3, 5, 7 */
    const auto e01 = __builtin_amdgcn_cvt_pk_f32_fp8((int)fe, false), e23 = __builtin_amdgcn_cvt_pk_f32_fp8((int)fe, true);
    const auto o01 = __builtin_amdgcn_cvt_pk_f32_fp8((int)fo, false), o23 = __builtin_amdgcn_cvt_pk_f32_fp8((int)fo, true);
    /* value 2t in the low half, 2t + 1 in the high half: the two products' high halves */
    const auto pk = [sc](float lo, float hi) {
        return (uint32_t)__builtin_amdgcn_perm(__float_as_uint(hi * sc), __float_as_uint(lo * sc), 0x07060302u);
    };
    return make_uint4(pk(e01[0], o01[0]), pk(e01[1], o01[1]), pk(e23[0], o23[0]), pk(e23[1], o23[1]));
}
/* ---- the packed compressed latent (attn_sparse_sink latent_format nvfp4, entry_store format nvfp4):
 * an n-value entry as n/2 bytes of e2m1 codes (value 2i in byte i's low nibble, 2i+1 in its high
 * nibble, bit 3 the sign), then n/16 OCP e4m3 scale bytes (a block of 16 values each), then zeros to
 * a multiple of 16 bytes: 288 bytes (144 bf16 slots) for the 512-value latent. A value is
 * e2m1(c) x e4m3(s) in f32, exact, and its bf16 is the high half: the latent DeepSeek-V4 stores is
 * quant_roundtrip(fp4_e2m1, e4m3, 16), every value c_i s exactly, so unpacked it is the stored bf16
 * bit for bit. The packer (ds41_entry_store_nv4_kernel) searches the block's scale among amax / c,
 * c = 6, 4, 3, 2, 1.5, 1, 0.5, for one that is an e4m3 value and gives every value back exactly (the
 * block's own scale is always among them; re-deriving it by the rule is not exact where e4m3 is
 * subnormal), and falls back to the rule (lossy) for values the rule did not produce. */
__host__ __device__ constexpr int ds_nv4_bytes(int n) { return (n / 2 + n / 16 + 15) / 16 * 16; }
constexpr int kDsNv4Bytes = ds_nv4_bytes(512);          /* 288: the 512-value latent */

/* OCP e4m3 (fn) byte -> f32, exact (rad_fp8e4m3_to_f32's rule; 0x7f / 0xff NaN). */
__host__ __device__ __forceinline__ float ds_e4m3_f32(uint32_t b) {
    const uint32_t sg = (b & 0x80u) << 24, e = (b >> 3) & 15u;
    uint32_t m = b & 7u, u;
    if (e == 0u) {
        if (m == 0u) {
            u = sg;
        } else {
            int sh = 0;
            while (!(m & 8u)) { m <<= 1; ++sh; }
            u = sg | ((uint32_t)(127 - 6 - sh) << 23) | ((m & 7u) << 20);
        }
    } else if (e == 15u && m == 7u) {
        u = sg | 0x7fc00000u;
    } else {
        u = sg | ((e - 7u + 127u) << 23) | (m << 20);
    }
    return __builtin_bit_cast(float, u);
}
/* f32 -> OCP e4m3, round to nearest even, saturating at 448 (rad_f32_to_fp8e4m3's rule). */
__host__ __device__ __forceinline__ uint32_t ds_f32_e4m3(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f), sg = (u >> 24) & 0x80u, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return sg | 0x7fu;
    if (a >= 0x43e00000u) return sg | 0x7eu;
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return sg;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        uint32_t q = m >> sh;
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return sg | q;
    }
    uint32_t q = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    int ee = e + 7;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    if (q == 8u) { q = 0u; ++ee; }
    if (ee > 15 || (ee == 15 && q == 7u)) return sg | 0x7eu;
    return sg | ((uint32_t)ee << 3) | q;
}
/* bf16 bits of e2m1 code c (bit 3 the sign) times scale s (an e4m3 value): the f32 product's high
 * half, exact for every value the roundtrip stored. */
__host__ __device__ __forceinline__ uint32_t ds_nv4_bf16(uint32_t c, float s) {
    const uint32_t m = c & 7u;
    const float mag = m < 4u ? 0.5f * (float)m : (float)(2u << ((m - 4u) >> 1)) * ((m & 1u) ? 1.5f : 1.0f);
    return (__builtin_bit_cast(uint32_t, mag * s) >> 16) | ((c & 8u) << 12);
}
/* Eight codes (a word, value i at bits 4i), one 16-block's scale s -> four bf16 pairs. */
__device__ __forceinline__ uint4 ds_nv4_unpack8(uint32_t w, float s) {
    uint32_t o[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
        o[t] = ds_nv4_bf16((w >> (8 * t)) & 15u, s) | (ds_nv4_bf16((w >> (8 * t + 4)) & 15u, s) << 16);
    return make_uint4(o[0], o[1], o[2], o[3]);
}

/* ---- the decode kernels' unpack (8.11.): branch-free, about six instructions a value. A value is e2m1(c) x s,
 * exact in f32; it is computed as (2 |e2m1(c)|) x (s / 2): 2 |e2m1| is an integer 0..12 from a nibble table (0xC8643210:
 * 0 1 2 3 4 6 8 12), s / 2 is exact (ds_e4m3_half), so the product is the f32 the reference's mag x s is -- and its bf16,
 * the high half, the stored bit -- with the code's sign bit or-ed in as ds_nv4_bf16 does. All 256 scale bytes x 16 codes
 * give ds_nv4_bf16's bits (NaN scales: NaN). ds_e4m3_f32's subnormal loop and ds_nv4_bf16's selects compiled to some 180
 * branches and 27 instructions a value in the decode kernels' unrolled loops: 240 us a call against bf16's 15 at one row. */
/* 8.11. (v3): the magnitude bits of b at bit 20 are an f32 whose value is e4m3's times 2^-120 -- normal and subnormal
 * alike, since the f32 subnormal field lines up with e4m3's (exponent 0: m 2^-3 2^-126 = m 2^-9 2^-120) -- so one exact
 * multiply by 2^119 gives s / 2 (f32 subnormals are kept: denorm mode 3). The same bits as the select form it replaces
 * for all 256 bytes (NaN 0x7f / 0xff -> 0x7fc00000 | sign), in about seven instructions instead of fifteen; the decode
 * kernels run it once a scale byte (16 values in the scores, 2 in the direct PV). */
__device__ __forceinline__ float ds_e4m3_half(uint32_t b) {
    const uint32_t mg = (b << 20) & 0x07f00000u;
    uint32_t u = __builtin_bit_cast(uint32_t, __builtin_bit_cast(float, mg) * 0x1p119f);
    u = mg == 0x07f00000u ? 0x7fc00000u : u;
    return __builtin_bit_cast(float, u | ((b & 0x80u) << 24));
}
/* The f32 of code c (its low four bits; bit 3 the sign) at half scale sh. */
__device__ __forceinline__ float ds_nv4_val(uint32_t c, float sh) {
    const float v = (float)((0xC8643210u >> ((c & 7u) << 2)) & 15u) * sh;
    return __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, v) | ((c & 8u) << 28));
}
/* The same for the code at bits [T, T + 4) of w (T a constant): a bit-field extract, the table's field, a convert, a
 * multiply and the sign -- eight instructions. */
template <int T>
__device__ __forceinline__ float ds_nv4_at(uint32_t w, float sh) {
    const uint32_t m4 = ((w >> T) & 7u) << 2;
    const float v = (float)((0xC8643210u >> m4) & 15u) * sh;
    const uint32_t sg = T + 3 <= 31 ? (w >> (T + 3)) << 31 : 0u;
    return __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, v) | sg);
}
/* ds_nv4_unpack8 by ds_nv4_val: eight codes (a word) at half scale sh -> four bf16 pairs, the same bits. */
__device__ __forceinline__ uint4 ds_nv4_unpack8_fast(uint32_t w, float sh) {
    uint32_t o[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
        o[t] = (__builtin_bit_cast(uint32_t, ds_nv4_val(w >> (8 * t), sh)) >> 16) |
               (__builtin_bit_cast(uint32_t, ds_nv4_val(w >> (8 * t + 4), sh)) & 0xffff0000u);
    return make_uint4(o[0], o[1], o[2], o[3]);
}

/* e2m1's code of v (quant_roundtrip's e2m1_code): nearest magnitude, ties to the even code, past 6
 * the largest; NaN 0. */
__host__ __device__ __forceinline__ uint32_t ds_e2m1_code(float v) {
    if (v != v) return 0u;
    const float a = v < 0.0f ? -v : v;
    const uint32_t m = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    return (__builtin_bit_cast(uint32_t, v) >> 28 & 8u) | m;
}

/* keep's block of position j. */
__device__ __forceinline__ long ds_keep_block(const DsScoreArgs& a, long j) {
    return a.bshift >= 0 ? (j >> a.bshift) : j / a.block;
}
/* Is position j kept: bit b % 32 of word b / 32 of the row, b = j's block. */
__device__ __forceinline__ bool ds_kept(const DsScoreArgs& a, const int* krow, long j) {
    const long b = ds_keep_block(a, j);
    return (((unsigned)krow[(b >> 5) * a.kcs] >> (b & 31)) & 1u) != 0u;
}
/* KVIX: the index key at slot offset `off` of block blk -- the cache row as before, or under KVIX the slot's row / the mirror
 * row in place (ds_centry's rule for the latent: the same bytes either way). */
__device__ __forceinline__ const uint16_t* ds_ikey(const DsScoreArgs& a, long blk, long off) {
    if (!a.kres) return a.kc + (blk * a.cbs + off) * (long)a.slot;
    const int sl = a.kres[blk];
    return sl >= 0 ? a.kc + ((long)sl * a.cbs + off) * (long)a.slot
                   : (const uint16_t*)(a.khost + (blk * a.cbs + off) * (long)a.slot * 2);
}
/* Position j's index key in row m's sequence s, or null (past the row's reach or C, an unmapped or
 * out-of-range block). */
__device__ __forceinline__ const uint16_t* ds_entry_key(const DsScoreArgs& a, int s, long j, long reach) {
    if (j >= a.C || j >= reach) return nullptr;
    const long col = (j * a.ratio) / a.cbs;
    if (col >= a.nbt) return nullptr;
    const long blk = a.bt[(long)s * a.btr + col * a.btc];
    if (blk < 0 || blk >= a.nblk) return nullptr;
    return ds_ikey(a, blk, (j * a.ratio) % a.cbs);
}

/* One entry's score from its key kp (null: none): the dot in d order rounded to bf16, relu x the
 * rounded head weight, rounded, summed in head order -- this wave's heads [h0, h1); with HS > 1 the
 * waves' slices meet in `part` ([H][EPB]) and wave sub 0 closes the sum in head order. Called
 * block-uniformly (HS > 1 holds two barriers). Sub 0's result is the entry's f32 sum (before the
 * final rounding). */
template <int HS>
__device__ __forceinline__ float ds_score_entry(const DsScoreArgs& a, long m, const uint16_t* kp, float* part,
                                                int e, int sub, int h0, int h1) {
    constexpr int DM = 128, EPB = 256 / HS;
    float acc = 0.0f;
    if (kp) {
        float k[DM];
        /* mxfp4: 64 code bytes then 4 scale bytes, unpacked to the bf16 the rule stored (same floats) */
        [[maybe_unused]] const uint32_t sc4 = a.kmx ? *(const uint32_t*)((const unsigned char*)kp + DM / 2) : 0u;
#pragma unroll
        for (int c = 0; c < DM / 8; ++c) {
            const uint4 v = a.kmx ? ds_mx4_unpack8(((const uint32_t*)kp)[c], (sc4 >> (8 * (c / 4))) & 0xffu)
                                  : *(const uint4*)(kp + c * 8);
            k[c * 8 + 0] = bf16w_lo(v.x); k[c * 8 + 1] = bf16w_hi(v.x);
            k[c * 8 + 2] = bf16w_lo(v.y); k[c * 8 + 3] = bf16w_hi(v.y);
            k[c * 8 + 4] = bf16w_lo(v.z); k[c * 8 + 5] = bf16w_hi(v.z);
            k[c * 8 + 6] = bf16w_lo(v.w); k[c * 8 + 7] = bf16w_hi(v.w);
        }
        const uint32_t* qrow = (const uint32_t*)(a.q + m * a.qr);
        const uint16_t* wrow = a.w + m * a.wr;
        for (int h = h0; h < h1; h += 4) {
            const int nh = min(4, h1 - h);
            const uint32_t* q0 = qrow + (long)h * (DM / 2);
            const uint32_t* q1 = qrow + (long)(nh > 1 ? h + 1 : h) * (DM / 2);
            const uint32_t* q2 = qrow + (long)(nh > 2 ? h + 2 : h) * (DM / 2);
            const uint32_t* q3 = qrow + (long)(nh > 3 ? h + 3 : h) * (DM / 2);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int i = 0; i < DM / 2; ++i) {
                const uint32_t w0 = q0[i], w1 = q1[i], w2 = q2[i], w3 = q3[i];
                d0 = __builtin_fmaf(bf16w_lo(w0), k[2 * i], d0);
                d1 = __builtin_fmaf(bf16w_lo(w1), k[2 * i], d1);
                d2 = __builtin_fmaf(bf16w_lo(w2), k[2 * i], d2);
                d3 = __builtin_fmaf(bf16w_lo(w3), k[2 * i], d3);
                d0 = __builtin_fmaf(bf16w_hi(w0), k[2 * i + 1], d0);
                d1 = __builtin_fmaf(bf16w_hi(w1), k[2 * i + 1], d1);
                d2 = __builtin_fmaf(bf16w_hi(w2), k[2 * i + 1], d2);
                d3 = __builtin_fmaf(bf16w_hi(w3), k[2 * i + 1], d3);
            }
            const float dd[4] = { d0, d1, d2, d3 };
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (u >= nh) break;
                const int hh = h + u;
                const float dot = ds_round_bf16(dd[u]);
                const float wh = ds_round_bf16(ds_bf(wrow[(long)hh * a.wc]) * a.wscale);
                const float c = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh);
                if (HS == 1) acc = acc + c;
                else part[hh * EPB + e] = c;
            }
        }
    }
    if (HS > 1) {
        __syncthreads();
        if (sub == 0 && kp) {
            acc = 0.0f;
            for (int hh = 0; hh < a.H; ++hh) acc = acc + part[hh * EPB + e];
        }
        __syncthreads();
    }
    return acc;
}

/* One thread an entry; HS waves of a block share 32 entries, each wave a slice of the heads (its
 * q then uniform, read through scalar loads). A thread holds its key as 128 floats. Without keep
 * (the candidate restriction takes ds41_index_score_kept_kernel below). */
template <int HS>
__global__ __launch_bounds__(256) void ds41_index_score_kernel(DsScoreArgs a) { R4D_IKA_ENTRY();
    constexpr int EPB = 256 / HS;
    float* part = (float*)r4d_ds41_sparse_dyn;       /* [H][EPB], HS > 1 */
    /* The wave index through readfirstlane, so a wave's head slice (and its q) is provably uniform
     * and q stays in scalar loads. */
    const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const int grp = wave / HS, sub = wave % HS;
    const int e = grp * 32 + lane;
    const long jb = (long)blockIdx.x * EPB, j = jb + e;
    const int hp = (a.H + HS - 1) / HS, h0 = sub * hp, h1 = min(a.H, h0 + hp);
    for (long m = blockIdx.y; m < a.M; m += gridDim.y) {
        float* srow = a.sc + m * a.sr;
        const long reach = m < a.Mv ? ((long)a.pos[m * a.ps] + 1) / a.ratio : 0;
        if (jb >= reach) {                           /* block-uniform: no key in this block */
            if (sub == 0 && j < a.C && !a.ni) srow[j * a.scs] = -kDsInf;
            continue;
        }
        const int s = ds_seq_of_row(a.cu, a.cs, a.S, a.row0 + m);
        const uint16_t* kp = ds_entry_key(a, s, j, reach);
        const float acc = ds_score_entry<HS>(a, m, kp, part, e, sub, h0, h1);
        if (sub == 0 && j < a.C && !(a.ni && j >= reach)) srow[j * a.scs] = kp ? ds_round_bf16(acc) : -kDsInf;
    }
}

/* ---- the candidate restriction over the kept blocks only (index_score's decode band and
 * index_topk): a row's keep words below its reach, their kept blocks ranked in block order. */

/* Word w of a row's keep, masked to its blocks below nb. */
__device__ __forceinline__ uint32_t ds_keep_word(const int* krow, long kcs, long w, long nb) {
    uint32_t bits = (uint32_t)krow[w * kcs];
    const long lo = w << 5;
    if (lo + 32 > nb) bits &= nb - lo >= 32 ? ~0u : ((1u << (uint32_t)(nb - lo)) - 1u);
    return bits;
}

/* A block-wide exclusive scan of NT threads (NT a multiple of 32, at most 1024); *total is the
 * sum. ws holds 33 words. Ends on a barrier. */
template <int NT>
__device__ __forceinline__ uint32_t ds_excl_scan(uint32_t v, uint32_t* ws, uint32_t* total) {
    constexpr int NW = NT / 32;
    static_assert(NT % 32 == 0 && NW <= 32, "a block of 32 waves at most");
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const uint32_t inc = r4d_wave_prefix_u32(v, lane);
    if (lane == 31) ws[wave] = inc;
    __syncthreads();
    if (wave == 0) {
        const uint32_t w = lane < NW ? ws[lane] : 0u;
        const uint32_t wi = r4d_wave_prefix_u32(w, lane);
        if (lane < NW) ws[lane] = wi - w;
        if (lane == 31) ws[32] = wi;
    }
    __syncthreads();
    const uint32_t r = ws[wave] + inc - v;
    *total = ws[32];
    __syncthreads();
    return r;
}

/* Thread t's share of a row's keep words below nb blocks: words [t W, t W + W), W = ceil(nw / NT). */
template <int NT>
struct DsKeptScan {
    long w0, w1;                                     /* this thread's words */
    uint32_t off;                                    /* kept blocks before them (block order) */
    uint32_t total;                                  /* the row's kept blocks below nb */
};

template <int NT>
__device__ __forceinline__ DsKeptScan<NT> ds_kept_scan(const int* krow, long kcs, long nb, uint32_t* ws) {
    DsKeptScan<NT> k;
    const long nw = (nb + 31) >> 5, per = (nw + NT - 1) / NT;
    k.w0 = (long)threadIdx.x * per;
    k.w1 = k.w0 + per < nw ? k.w0 + per : nw;
    uint32_t c = 0;
    for (long w = k.w0; w < k.w1; ++w) c += (uint32_t)__builtin_popcount(ds_keep_word(krow, kcs, w, nb));
    k.off = ds_excl_scan<NT>(c, ws, &k.total);
    return k;
}

/* The kept blocks of rank [r0, r0 + n) to list[rank - r0], in block order. The caller's barrier
 * publishes the list. */
template <int NT>
__device__ __forceinline__ void ds_kept_list(const DsKeptScan<NT>& k, const int* krow, long kcs, long nb,
                                             uint32_t r0, uint32_t n, uint32_t* list) {
    uint32_t r = k.off;
    for (long w = k.w0; w < k.w1 && r < r0 + n; ++w) {
        uint32_t bits = ds_keep_word(krow, kcs, w, nb);
        const uint32_t c = (uint32_t)__builtin_popcount(bits);
        if (r + c <= r0) { r += c; continue; }       /* the whole word is before the range */
        while (bits) {
            const uint32_t b = (uint32_t)__builtin_ctz(bits);
            bits &= bits - 1u;
            if (r >= r0 && r < r0 + n) list[r - r0] = (uint32_t)(w << 5) + b;
            ++r;
        }
    }
}

/* kDsKeptEst: kept positions a row is expected to hold (DeepSeek-V4.1: 2048 blocks of 8), which
 * sizes the kept kernel's grid and head split -- any grid gives the same bits. kDsKeptSpan: the
 * kept blocks a workgroup's entries can touch, EPB / block + 2 at block >= 1. */
constexpr long kDsKeptEst = 16384;
constexpr int kDsKeptSpan = 258;

/* index_score with keep on the scalar kernel's arithmetic (the decode band, and any pass the WMMA
 * form does not take): a row's kept positions below its reach are compacted (block order, then
 * position order) and dealt EPB to a workgroup over a grid-stride loop, so the work is the kept
 * count's, not the context's. A kept entry runs ds_score_entry exactly as the unrestricted kernel
 * does (same bits); every other position of the row, to C, is written -inf by a sweep the grid
 * shares. */
template <int HS>
__global__ __launch_bounds__(256) void ds41_index_score_kept_kernel(DsScoreArgs a) { R4D_IKA_ENTRY();
    constexpr int EPB = 256 / HS;
    float* part = (float*)r4d_ds41_sparse_dyn;       /* [H][EPB], HS > 1 */
    __shared__ uint32_t ws[33];
    __shared__ uint32_t list[kDsKeptSpan];
    const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const int grp = wave / HS, sub = wave % HS;
    const int e = grp * 32 + lane;
    const int hp = (a.H + HS - 1) / HS, h0 = sub * hp, h1 = min(a.H, h0 + hp);
    const long block = a.block;
    for (long m = blockIdx.y; m < a.M; m += gridDim.y) {
        float* srow = a.sc + m * a.sr;
        const long reach = m < a.Mv ? ((long)a.pos[m * a.ps] + 1) / a.ratio : 0;
        const int* krow = reach > 0 ? a.keep + m * a.kr : nullptr;
        /* the sweep: positions [x C / G, (x + 1) C / G) of this workgroup, -inf unless kept below reach */
        {
            const long g = gridDim.x, x = blockIdx.x;
            const long p0 = (long)a.C * x / g, p1 = (long)a.C * (x + 1) / g;
            for (long j = p0 + threadIdx.x; j < p1; j += 256)
                if (j >= reach ? !a.ni : !ds_kept(a, krow, j)) srow[j * a.scs] = -kDsInf;   /* ix_ni: none past reach */
        }
        if (reach <= 0) continue;                    /* block-uniform */
        const long nbr = (reach < a.C ? reach : (long)a.C) + block - 1;
        const long nb = nbr / block;                 /* blocks holding a passed position */
        const DsKeptScan<256> ks = ds_kept_scan<256>(krow, a.kcs, nb, ws);
        const long nk = (long)ks.total * block;      /* compacted entries (some past reach) */
        const int s = ds_seq_of_row(a.cu, a.cs, a.S, a.row0 + m);
        for (long x0 = (long)blockIdx.x * EPB; x0 < nk; x0 += (long)gridDim.x * EPB) {
            const long r0 = x0 / block, r1 = (x0 + EPB - 1) / block + 1;   /* ranks [r0, r1) */
            const long rn = (r1 < (long)ks.total ? r1 : (long)ks.total) - r0;
            ds_kept_list<256>(ks, krow, a.kcs, nb, (uint32_t)r0, (uint32_t)rn, list);
            __syncthreads();
            const long x = x0 + e;
            long j = -1;
            if (x < nk) {
                const long r = x / block;
                j = (long)list[r - r0] * block + (x - r * block);
            }
            const uint16_t* kp = j >= 0 ? ds_entry_key(a, s, j, reach) : nullptr;
            const float acc = ds_score_entry<HS>(a, m, kp, part, e, sub, h0, h1);
            if (sub == 0 && j >= 0 && j < reach && j < a.C) srow[j * a.scs] = kp ? ds_round_bf16(acc) : -kDsInf;
            __syncthreads();                         /* the list is rewritten next round */
        }
    }
}

/* ================================================================== exact top-k by radix select
 *
 * One block of 1024 threads selects, among n keys (0 = not a candidate), the K largest under (key
 * desc, index asc). Three histogram passes (11, 11, 10 bits) find the K-th key T and how many keys
 * equal to T are taken (`need`, the lowest-indexed ones); an emit pass then walks the keys in index
 * order with a block scan, so each taken key knows its rank. A thread folds runs of one digit into
 * a single LDS add, which keeps the first pass (most keys share their top bits) off the atomic
 * unit. Up to kDsCache keys stay in LDS after the first pass. */
constexpr int kDsSelThreads = 1024;
constexpr int kDsCache = 8192;
constexpr int kDsCacheUse = kDsCache;               /* rows up to this many keys run from LDS */

struct DsSelShared {
    uint32_t hist[2048];
    uint32_t ws[33];
    uint32_t prefix, need, total, all, digit;
};

__device__ __forceinline__ uint32_t ds_block_excl_scan(uint32_t v, uint32_t* ws, uint32_t* total) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const uint32_t inc = r4d_wave_prefix_u32(v, lane);
    if (lane == 31) ws[wave] = inc;
    __syncthreads();
    if (wave == 0) {
        const uint32_t w = ws[lane];
        const uint32_t wi = r4d_wave_prefix_u32(w, lane);
        ws[lane] = wi - w;
        if (lane == 31) ws[32] = wi;
    }
    __syncthreads();
    const uint32_t r = ws[wave] + inc - v;
    *total = ws[32];
    __syncthreads();
    return r;
}

/* The digit (from the top) whose cumulative count reaches `need`; updates need and total. */
__device__ __forceinline__ void ds_find_digit(DsSelShared* s, int nbins) {
    const int t = threadIdx.x;
    const uint32_t need = s->need;
    const int r0 = 2 * t, r1 = 2 * t + 1;
    const uint32_t c0 = r0 < nbins ? s->hist[nbins - 1 - r0] : 0u;
    const uint32_t c1 = r1 < nbins ? s->hist[nbins - 1 - r1] : 0u;
    uint32_t total;
    const uint32_t above = ds_block_excl_scan(c0 + c1, s->ws, &total);
    if (c0 && above < need && need <= above + c0) {
        s->digit = (uint32_t)(nbins - 1 - r0);
        s->need = need - above;
    } else if (c1 && above + c0 < need && need <= above + c0 + c1) {
        s->digit = (uint32_t)(nbins - 1 - r1);
        s->need = need - above - c0;
    }
    if (t == 0) s->total = total;
    __syncthreads();
}

template <class Get>
__device__ void ds_select(const Get& get, uint32_t n, uint32_t K, uint32_t* cache, DsSelShared* s) {
    const int t = threadIdx.x;
    for (int i = t; i < 2048; i += kDsSelThreads) s->hist[i] = 0u;
    if (t == 0) { s->need = K; s->prefix = 0u; s->all = 0u; }
    __syncthreads();
    {
        uint32_t cur = ~0u, cnt = 0u;
        for (uint32_t i = t; i < n; i += kDsSelThreads) {
            const uint32_t key = get(i);
            if (cache) cache[i] = key;
            if (key) {
                const uint32_t d = key >> 21;
                if (d == cur) ++cnt;
                else {
                    if (cnt) atomicAdd(&s->hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        }
        if (cnt) atomicAdd(&s->hist[cur], cnt);
    }
    __syncthreads();
    ds_find_digit(s, 2048);
    if (s->total <= K) {                             /* every candidate is taken */
        __syncthreads();
        if (t == 0) s->all = 1u;
        __syncthreads();
        return;
    }
    uint32_t prefix = s->digit;
    for (int pass = 1; pass < 3; ++pass) {
        const int shift = pass == 1 ? 10 : 0, nbits = pass == 1 ? 11 : 10, hi = shift + nbits;
        const uint32_t mask = (1u << nbits) - 1u;
        __syncthreads();
        for (int i = t; i < 2048; i += kDsSelThreads) s->hist[i] = 0u;
        __syncthreads();
        uint32_t cur = ~0u, cnt = 0u;
        for (uint32_t i = t; i < n; i += kDsSelThreads) {
            const uint32_t key = cache ? cache[i] : get(i);
            if (key && (key >> hi) == prefix) {
                const uint32_t d = (key >> shift) & mask;
                if (d == cur) ++cnt;
                else {
                    if (cnt) atomicAdd(&s->hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        }
        if (cnt) atomicAdd(&s->hist[cur], cnt);
        __syncthreads();
        ds_find_digit(s, 1 << nbits);
        prefix = (prefix << nbits) | s->digit;
    }
    __syncthreads();
    if (t == 0) s->prefix = prefix;
    __syncthreads();
}

/* Walks the keys in index order: emit(i, take, out) for every i < n, `out` the taken key's rank in
 * index order; then finish(count taken). */
template <class Get, class Emit, class Finish>
__device__ void ds_emit(const Get& get, uint32_t n, const uint32_t* cache, DsSelShared* s,
                        const Emit& emit, const Finish& finish) {
    const bool all = s->all != 0u;
    const uint32_t T = all ? 0u : s->prefix, need = all ? 0u : s->need;
    uint32_t base_gt = 0u, base_eq = 0u;
    for (uint32_t i0 = 0; i0 < n; i0 += kDsSelThreads) {
        const uint32_t i = i0 + threadIdx.x;
        const uint32_t key = i < n ? (cache ? cache[i] : get(i)) : 0u;
        const uint32_t gt = key > T ? 1u : 0u;
        const uint32_t eq = (T != 0u && key == T) ? 1u : 0u;
        uint32_t tot;
        const uint32_t ex = ds_block_excl_scan(gt | (eq << 16), s->ws, &tot);
        const uint32_t eq_rank = base_eq + (ex >> 16);
        const bool take = gt || (eq && eq_rank < need);
        const uint32_t out = base_gt + (ex & 0xffffu) + min(eq_rank, need);
        if (i < n) emit(i, take, out);
        base_gt += tot & 0xffffu;
        base_eq += tot >> 16;
    }
    finish(base_gt + min(base_eq, need));
}

/* ------------------------------------------------------------------ index_topk */
/* keep: index_candidates' bits, a bit a block of `block` positions (bshift = log2(block) when
 * block is a power of two, else -1). kept: walk only the kept blocks (keep given, block <= 2^16). */
struct DsTopkArgs {
    const float* sc;
    const int* keep;
    const int* pos;
    int* sel;
    long sr, scs, kr, kcs, ps, selr, selc;
    int M, C, K, ratio, block, bshift, kept;
};

__device__ __forceinline__ long ds_topk_reach(const DsTopkArgs& a, long m) {
    long reach = ((long)a.pos[m * a.ps] + 1) / a.ratio;
    if (reach > a.C) reach = a.C;
    return reach < 0 ? 0 : reach;
}

/* The key of position j0 + i of a row: not a candidate outside keep's blocks or at -inf (or NaN). */
struct DsTopkKey {
    const float* row;
    const int* krow;
    long scs, kcs, j0;
    int block, bshift;
    __device__ __forceinline__ long pos(uint32_t i) const { return j0 + (long)i; }
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const {
        const long j = j0 + (long)i;
        if (krow) {
            const uint32_t b = bshift >= 0 ? (uint32_t)j >> bshift : (uint32_t)j / (uint32_t)block;
            if (!(((uint32_t)krow[(long)(b >> 5) * kcs] >> (b & 31u)) & 1u)) return 0u;
        }
        const float v = row[j * scs];
        return v > -kDsInf ? ds_key(v) : 0u;
    }
};

/* The same keys over the kept blocks only: entry i is offset i % block of the (i / block)-th
 * listed block (list: kept blocks in block order). Positions keep their order, so (key desc, index
 * asc) over these entries is (key desc, position asc) over the row's candidates -- the selection
 * DsTopkKey makes over [0, reach), whose other positions are not candidates. Past reach (in the
 * last kept block) an entry is not a candidate either. */
struct DsKeptKey {
    const float* row;
    const uint32_t* list;
    long scs, reach;
    int block, bshift;
    __device__ __forceinline__ long pos(uint32_t i) const {
        const uint32_t r = bshift >= 0 ? i >> bshift : i / (uint32_t)block;
        return (long)list[r] * block + (long)(i - r * (uint32_t)block);
    }
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const {
        const long j = pos(i);
        if (j >= reach) return 0u;
        const float v = row[j * scs];
        return v > -kDsInf ? ds_key(v) : 0u;
    }
};

/* kDsKeptMax: kept blocks of a row index_topk lists in LDS (a row with more walks its positions). */
constexpr int kDsKeptMax = 4096;

/* One row's top-K into srow: the selection over n keys of `get`, positions in order, -1 after. */
template <class Get>
__device__ __forceinline__ void ds_topk_row(const Get& get, uint32_t n, uint32_t* cache, DsSelShared* s,
                                            int* srow, long selc, int K) {
    uint32_t* c = n <= (uint32_t)kDsCacheUse ? cache : nullptr;
    ds_select(get, n, (uint32_t)K, c, s);
    ds_emit(get, n, c, s,
            [&](uint32_t i, bool take, uint32_t out) { if (take) srow[(long)out * selc] = (int)get.pos(i); },
            [&](uint32_t tot) {
                for (long t = (long)tot + threadIdx.x; t < K; t += kDsSelThreads) srow[t * selc] = -1;
            });
    __syncthreads();
}

__global__ __launch_bounds__(kDsSelThreads) void ds41_index_topk_kernel(DsTopkArgs a) { R4D_IKA_ENTRY();
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    __shared__ uint32_t list[kDsKeptMax];
    for (long m = blockIdx.x; m < a.M; m += gridDim.x) {
        const uint32_t n = (uint32_t)ds_topk_reach(a, m);
        const int* krow = a.keep ? a.keep + m * a.kr : nullptr;
        int* srow = a.sel + m * a.selr;
        if (krow && a.kept) {                        /* the kept blocks only, when they fit the list */
            const long nb = ((long)n + a.block - 1) / a.block;
            const DsKeptScan<kDsSelThreads> ks = ds_kept_scan<kDsSelThreads>(krow, a.kcs, nb, s.ws);
            if (ks.total <= (uint32_t)kDsKeptMax) {  /* block-uniform */
                ds_kept_list<kDsSelThreads>(ks, krow, a.kcs, nb, 0u, ks.total, list);
                __syncthreads();
                const DsKeptKey get{ a.sc + m * a.sr, list, a.scs, (long)n, a.block, a.bshift };
                ds_topk_row(get, ks.total * (uint32_t)a.block, cache, &s, srow, a.selc, a.K);
                continue;
            }
        }
        const DsTopkKey get{ a.sc + m * a.sr, krow, a.scs, a.kcs, 0, a.block, a.bshift };
        ds_topk_row(get, n, cache, &s, srow, a.selc, a.K);
    }
}

/* ------------------------------------------------------------------ lever TK2 (tp8 loop P99)
 * index_topk's one-block-a-row kernel over a row of more than kDsCacheUse keys reads the row FOUR times: three radix
 * histograms (11 / 11 / 10 bits) and the emit walk (at 917k context, ratio 2: 1.88 GB a 1,024-row plane a pass, ~530 GB/s
 * = DRAM-bound on one card, lq316). Under libr4d fn4 ix_lds bit 6 (64) it runs ds41_index_topk_tk2_kernel instead: after a
 * histogram pass the keys whose top bits are at or above the K-th key's digit so far -- every taken key and the K-th
 * key's bucket, counted exactly by that histogram as (K - need) + hist[digit] -- are compacted in index order (a block
 * scan) into the LDS cache as (key, index) pairs when they fit kDsTk2Pairs; the remaining passes and the emit then run on
 * those pairs. Compacted after pass 0 (11 bits): 2 plane reads; else after pass 1 (22 bits): 3; else today's 4 reads.
 * The same selection, bit for bit (rule A): a key left out is below the K-th key's prefix, so it is below the K-th key
 * (never taken, neither > T nor == T) and the passes after the compaction filter it out anyway ((key >> hi) == prefix);
 * the pairs keep index order, so the emit's ranks (gt, then the lowest-indexed == T) and positions are the full walk's.
 * A compaction whose count is not the histogram's (never, by the arithmetic above) is discarded: the row goes on from the
 * plane as today. Rows of at most kDsCacheUse keys run exactly as the stock kernel's (the cache holds them). */
constexpr int kDsTk2Pairs = kDsCache / 2;            /* (key, index) pairs in the cache: keys [0, 4096), indices after */

/* The keys of `get` with key != 0 and (key >> shift) >= prefix, in index order, into cache[0, m) and their indices into
 * cache[kDsTk2Pairs, kDsTk2Pairs + m); `want` = the count the histogram gave. Returns m == want, or ~0u (nothing usable:
 * the count differed, or more than kDsTk2Pairs). Block-uniform. */
template <class Get>
__device__ uint32_t ds_tk2_compact(const Get& get, uint32_t n, int shift, uint32_t prefix, uint32_t want, uint32_t* cache,
                                   DsSelShared* s, int mut) {
    uint32_t base = 0u;
    /* mut 7 = the selftest's / emulator's mutation control (NOT exact): the K-th key's bucket left out, the count check off */
    const uint32_t lo = mut == 7 ? prefix + 1u : prefix;
    for (uint32_t i0 = 0; i0 < n; i0 += kDsSelThreads) {
        const uint32_t i = i0 + threadIdx.x;
        const uint32_t key = i < n ? get(i) : 0u;
        const uint32_t f = (key != 0u && (key >> shift) >= lo) ? 1u : 0u;
        uint32_t tot;
        const uint32_t ex = ds_block_excl_scan(f, s->ws, &tot);
        if (f && base + ex < (uint32_t)kDsTk2Pairs) {
            cache[base + ex] = key;
            cache[kDsTk2Pairs + base + ex] = i;
        }
        base += tot;
    }
    __syncthreads();
    if (mut == 7) return base <= (uint32_t)kDsTk2Pairs ? base : ~0u;
    return base == want && base <= (uint32_t)kDsTk2Pairs ? base : ~0u;
}

/* ds_select's selection (s->prefix = T, s->need, s->all) with lever TK2's compaction. Returns the pairs' count m (the
 * emit then walks cache[0, m) with indices cache[kDsTk2Pairs + c]), or ~0u when the keys stayed in `get` (no fit, or
 * every candidate taken). *path (thread 0's report): 0 compacted at 11 bits, 1 at 22 bits, 2 no fit, 3 every candidate. */
template <class Get>
__device__ uint32_t ds_select_tk2(const Get& get, uint32_t n, uint32_t K, uint32_t* cache, DsSelShared* s, int* path,
                                  int mut) {
    const int t = threadIdx.x;
    for (int i = t; i < 2048; i += kDsSelThreads) s->hist[i] = 0u;
    if (t == 0) { s->need = K; s->prefix = 0u; s->all = 0u; }
    __syncthreads();
    {
        uint32_t cur = ~0u, cnt = 0u;
        for (uint32_t i = t; i < n; i += kDsSelThreads) {
            const uint32_t key = get(i);
            if (key) {
                const uint32_t d = key >> 21;
                if (d == cur) ++cnt;
                else {
                    if (cnt) atomicAdd(&s->hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        }
        if (cnt) atomicAdd(&s->hist[cur], cnt);
    }
    __syncthreads();
    ds_find_digit(s, 2048);
    if (s->total <= K) {                             /* every candidate is taken */
        __syncthreads();
        if (t == 0) s->all = 1u;
        __syncthreads();
        *path = 3;
        return ~0u;
    }
    uint32_t prefix = s->digit;
    uint32_t m = ~0u;
    *path = 2;
    {
        const uint32_t ge = (K - s->need) + s->hist[s->digit];   /* keys with (key >> 21) >= prefix */
        __syncthreads();
        if (ge <= (uint32_t)kDsTk2Pairs) {
            m = ds_tk2_compact(get, n, 21, prefix, ge, cache, s, mut);
            if (m != ~0u) *path = 0;
        }
    }
    for (int pass = 1; pass < 3; ++pass) {
        const int shift = pass == 1 ? 10 : 0, nbits = pass == 1 ? 11 : 10, hi = shift + nbits;
        const uint32_t mask = (1u << nbits) - 1u;
        __syncthreads();
        for (int i = t; i < 2048; i += kDsSelThreads) s->hist[i] = 0u;
        __syncthreads();
        uint32_t cur = ~0u, cnt = 0u;
        const uint32_t nn = m != ~0u ? m : n;
        for (uint32_t i = t; i < nn; i += kDsSelThreads) {
            const uint32_t key = m != ~0u ? cache[i] : get(i);
            if (key && (key >> hi) == prefix) {
                const uint32_t d = (key >> shift) & mask;
                if (d == cur) ++cnt;
                else {
                    if (cnt) atomicAdd(&s->hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        }
        if (cnt) atomicAdd(&s->hist[cur], cnt);
        __syncthreads();
        ds_find_digit(s, 1 << nbits);
        prefix = (prefix << nbits) | s->digit;
        if (pass == 1 && m == ~0u) {                 /* not compacted at 11 bits: at 22 */
            const uint32_t ge = (K - s->need) + s->hist[s->digit];   /* keys with (key >> 10) >= prefix */
            __syncthreads();
            if (ge <= (uint32_t)kDsTk2Pairs) {
                m = ds_tk2_compact(get, n, 10, prefix, ge, cache, s, mut);
                if (m != ~0u) *path = 1;
            }
        }
    }
    __syncthreads();
    if (t == 0) s->prefix = prefix;
    __syncthreads();
    return m;
}

/* One row's top-K into srow under lever TK2 (ds_topk_row's selection and output). */
template <class Get>
__device__ __forceinline__ int ds_topk_row_tk2(const Get& get, uint32_t n, uint32_t* cache, DsSelShared* s, int* srow,
                                               long selc, int K, int mut) {
    const auto fin = [&](uint32_t tot) {
        for (long t = (long)tot + threadIdx.x; t < K; t += kDsSelThreads) srow[t * selc] = -1;
    };
    if (n <= (uint32_t)kDsCacheUse) {                /* the stock row: the cache holds it */
        ds_topk_row(get, n, cache, s, srow, selc, K);
        return 4;
    }
    int path = 2;
    const uint32_t m = ds_select_tk2(get, n, (uint32_t)K, cache, s, &path, mut);
    if (m != ~0u) {
        const uint32_t* idx = cache + kDsTk2Pairs;
        ds_emit(get, m, cache, s,
                [&](uint32_t c, bool take, uint32_t out) { if (take) srow[(long)out * selc] = (int)get.pos(idx[c]); }, fin);
    } else {
        ds_emit(get, n, (const uint32_t*)nullptr, s,
                [&](uint32_t i, bool take, uint32_t out) { if (take) srow[(long)out * selc] = (int)get.pos(i); }, fin);
    }
    __syncthreads();
    return path;
}

/* Lever TK2's counters (RADIANCE_DS41_TK2_STATS=1 at load, a reading arm: index_topk_body prints them every 256th TK2
 * launch with a blocking read): rows compacted at 11 bits / at 22 bits / not fitting / every candidate taken / rows of
 * at most kDsCacheUse keys (stock), per device since the start. */
__device__ unsigned long long g_tk2_rows[5];

struct DsTopkTk2Args {
    DsTopkArgs t;
    int stats;
    int mut;   /* 7: the mutation control in ds_tk2_compact (never set in production) */
};

__global__ __launch_bounds__(kDsSelThreads) void ds41_index_topk_tk2_kernel(DsTopkTk2Args x) { R4D_IKA_ENTRY();
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    __shared__ uint32_t list[kDsKeptMax];
    const DsTopkArgs& a = x.t;
    for (long m = blockIdx.x; m < a.M; m += gridDim.x) {
        const uint32_t n = (uint32_t)ds_topk_reach(a, m);
        const int* krow = a.keep ? a.keep + m * a.kr : nullptr;
        int* srow = a.sel + m * a.selr;
        int path = -1;
        if (krow && a.kept) {                        /* the kept blocks only, when they fit the list */
            const long nb = ((long)n + a.block - 1) / a.block;
            const DsKeptScan<kDsSelThreads> ks = ds_kept_scan<kDsSelThreads>(krow, a.kcs, nb, s.ws);
            if (ks.total <= (uint32_t)kDsKeptMax) {  /* block-uniform */
                ds_kept_list<kDsSelThreads>(ks, krow, a.kcs, nb, 0u, ks.total, list);
                __syncthreads();
                const DsKeptKey get{ a.sc + m * a.sr, list, a.scs, (long)n, a.block, a.bshift };
                path = ds_topk_row_tk2(get, ks.total * (uint32_t)a.block, cache, &s, srow, a.selc, a.K, x.mut);
            }
        }
        if (path < 0) {
            const DsTopkKey get{ a.sc + m * a.sr, krow, a.scs, a.kcs, 0, a.block, a.bshift };
            path = ds_topk_row_tk2(get, n, cache, &s, srow, a.selc, a.K, x.mut);
        }
        if (x.stats && threadIdx.x == 0) atomicAdd(&g_tk2_rows[path], 1ull);
    }
}

/* The decode form over long rows. Stage 1: each (chunk, row) keeps its chunk's exact top-K as
 * (key << 32 | position), in position order, and its count. A row's winner is among its chunk's
 * K best, so stage 2's top-K over the chunks in order (position order again) is the row's.
 * With kept (keep, every chunk's list fitting, see index_topk_body): the chunks deal the row's kept
 * blocks instead of its positions -- `used[m]` chunks of ceil(kept / used) blocks each, used the
 * fewest that keeps a chunk within kDsKeptChunk entries (at most nch) -- and stage 2 merges only
 * the used chunks. Without kept, used[m] = nch. */
constexpr int kDsKeptChunk = 2048;

struct DsSplitArgs {
    DsTopkArgs t;
    unsigned long long* cand;
    int* cnt;
    int* used;
    int nch, chunk;
};

__global__ __launch_bounds__(kDsSelThreads) void ds41_index_topk_split1_kernel(DsSplitArgs a) { R4D_IKA_ENTRY();
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    __shared__ uint32_t list[kDsKeptMax];
    const int c = blockIdx.x;
    const long m = blockIdx.y;
    const long reach = ds_topk_reach(a.t, m);
    unsigned long long* out = a.cand + (m * a.nch + c) * (long)a.t.K;
    int* cnt = a.cnt + m * a.nch + c;
    const int* krow = a.t.keep ? a.t.keep + m * a.t.kr : nullptr;
    if (krow && a.t.kept) {
        const long block = a.t.block, nb = (reach + block - 1) / block;
        const DsKeptScan<kDsSelThreads> ks = ds_kept_scan<kDsSelThreads>(krow, a.t.kcs, nb, s.ws);
        const long nk = ks.total;
        long used = (nk * block + kDsKeptChunk - 1) / kDsKeptChunk;
        used = used < a.nch ? used : a.nch;
        const long per = used > 0 ? (nk + used - 1) / used : 0;   /* blocks a chunk */
        const long r0 = (long)c * per, rn = c < used ? (nk - r0 < per ? nk - r0 : per) : 0;
        if (c == 0 && threadIdx.x == 0) a.used[m] = (int)used;
        if (rn <= 0) {                               /* block-uniform */
            if (threadIdx.x == 0) *cnt = 0;
            return;
        }
        ds_kept_list<kDsSelThreads>(ks, krow, a.t.kcs, nb, (uint32_t)r0, (uint32_t)rn, list);
        __syncthreads();
        const DsKeptKey get{ a.t.sc + m * a.t.sr, list, a.t.scs, reach, a.t.block, a.t.bshift };
        const uint32_t n = (uint32_t)(rn * block);
        uint32_t* cc = n <= (uint32_t)kDsCacheUse ? cache : nullptr;
        ds_select(get, n, (uint32_t)a.t.K, cc, &s);
        ds_emit(get, n, cc, &s,
                [&](uint32_t i, bool take, uint32_t o) {
                    if (take) out[o] = ((unsigned long long)get(i) << 32) | (unsigned long long)(uint32_t)get.pos(i);
                },
                [&](uint32_t tot) { if (threadIdx.x == 0) *cnt = (int)tot; });
        return;
    }
    if (c == 0 && threadIdx.x == 0) a.used[m] = a.nch;
    const long j0 = (long)c * a.chunk;
    long n = reach - j0;
    n = n < 0 ? 0 : (n > a.chunk ? a.chunk : n);
    const DsTopkKey get{ a.t.sc + m * a.t.sr, krow, a.t.scs, a.t.kcs, j0, a.t.block, a.t.bshift };
    ds_select(get, (uint32_t)n, (uint32_t)a.t.K, cache, &s);
    ds_emit(get, (uint32_t)n, cache, &s,
            [&](uint32_t i, bool take, uint32_t o) {
                if (take)
                    out[o] = ((unsigned long long)cache[i] << 32) |
                             (unsigned long long)(uint32_t)(j0 + (long)i);
            },
            [&](uint32_t tot) { if (threadIdx.x == 0) *cnt = (int)tot; });
}

struct DsCandKey {
    const unsigned long long* cr;
    const int* cn;
    uint32_t K;
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const {
        return (int)(i % K) < cn[i / K] ? (uint32_t)(cr[i] >> 32) : 0u;
    }
};

__global__ __launch_bounds__(kDsSelThreads) void ds41_index_topk_split2_kernel(DsSplitArgs a) { R4D_IKA_ENTRY();
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    for (long m = blockIdx.x; m < a.t.M; m += gridDim.x) {
        const unsigned long long* cr = a.cand + m * a.nch * (long)a.t.K;
        int used = a.used[m];
        used = used < 0 ? 0 : (used > a.nch ? a.nch : used);
        const uint32_t n = (uint32_t)used * (uint32_t)a.t.K;
        const DsCandKey get{ cr, a.cnt + m * a.nch, (uint32_t)a.t.K };
        uint32_t* c = n <= (uint32_t)kDsCacheUse ? cache : nullptr;
        ds_select(get, n, (uint32_t)a.t.K, c, &s);
        int* srow = a.t.sel + m * a.t.selr;
        const long selc = a.t.selc;
        const int K = a.t.K;
        ds_emit(get, n, c, &s,
                [&](uint32_t i, bool take, uint32_t out) {
                    if (take) srow[(long)out * selc] = (int)(uint32_t)(cr[i] & 0xffffffffull);
                },
                [&](uint32_t tot) {
                    for (long t = (long)tot + threadIdx.x; t < K; t += kDsSelThreads) srow[t * selc] = -1;
                });
        __syncthreads();
    }
}

/* ------------------------------------------------------------------ index_candidates */
/* keep: a bit a block, word b / 32 of a row holding blocks [32 (b / 32), 32 (b / 32) + 32). */
struct DsCandArgs {
    const float* sc;
    const int* pos;
    int* keep;
    long sr, scs, ps, kr, kcs;
    int M, C, block, KB, ratio;
    int ni;   /* lever IX-NI (libr4d fn4 ix_ni): a row's positions read only below its reach (DsBlockKey::lim) */
};

/* Block b's score: the max of its positions (std::max(cur, v): a NaN never replaces), +inf when
 * pinned. A -inf block is never kept, so it is not a candidate.
 * lim (lever IX-NI, ds41-int9b): the positions read end at lim = min(reach, C) under ix_ni, else C. Exact: index_score
 * writes -inf at every position in [reach, C) without ix_ni, and a -inf never replaces bs (bs < -inf is false), so the max
 * over [j0, min(j1, reach)) is the max over [j0, j1); a block from reach on is then -inf (key 0) either way, and it is
 * never the pinned one (pin = (reach - 1) / block). Under ix_ni those positions hold whatever an earlier pass left. */
struct DsBlockKey {
    const float* row;
    long scs, C, block, pin, lim;
    __device__ __forceinline__ uint32_t operator()(uint32_t b) const {
        float bs = -kDsInf;
        const long j0 = (long)b * block;
        const long j1 = j0 + block < lim ? j0 + block : lim;
        for (long j = j0; j < j1; ++j) {
            const float v = row[j * scs];
            bs = bs < v ? v : bs;
        }
        if ((long)b == pin) bs = kDsInf;
        return bs > -kDsInf ? ds_key(bs) : 0u;
    }
};

static_assert(kDsSelThreads % 32 == 0, "index_candidates writes a wave's ballot as a keep word");

__global__ __launch_bounds__(kDsSelThreads) void ds41_index_candidates_kernel(DsCandArgs a) { R4D_IKA_ENTRY();
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    const long nb = ((long)a.C + a.block - 1) / a.block;
    for (long m = blockIdx.x; m < a.M; m += gridDim.x) {
        const long reach = ((long)a.pos[m * a.ps] + 1) / a.ratio;
        const long pin = (reach >= 1 && (reach - 1) / a.block < nb) ? (reach - 1) / a.block : -1;
        const long lim = a.ni ? (reach < 0 ? 0 : reach < (long)a.C ? reach : (long)a.C) : (long)a.C;
        const DsBlockKey get{ a.sc + m * a.sr, a.scs, a.C, a.block, pin, lim };
        uint32_t* c = nb <= kDsCacheUse ? cache : nullptr;
        ds_select(get, (uint32_t)nb, (uint32_t)a.KB, c, &s);
        int* krow = a.keep + m * a.kr;
        const long kcs = a.kcs;
        /* ds_emit walks the blocks kDsSelThreads at a time, thread t on block i0 + t, so a wave's
         * 32 lanes hold one word's blocks and its lane 0 the word's first: the wave's ballot of
         * `take` is the word. Past the last block the lanes do not run and their bits are 0; a
         * wave whose lane 0 does not run holds no block. */
        ds_emit(get, (uint32_t)nb, c, &s,
                [&](uint32_t b, bool take, uint32_t) {
                    const uint32_t word = __builtin_amdgcn_ballot_w32(take);
                    if ((threadIdx.x & 31u) == 0u) krow[(long)(b >> 5) * kcs] = (int)word;
                },
                [&](uint32_t) {});
        __syncthreads();
    }
}

/* ================================================================== attn_sparse_sink */
struct DsAttnArgs {
    const uint16_t* q;
    const uint16_t* wc;
    const int* wbt;
    const int* wused;
    const uint16_t* cc;
    const int* cbt;
    const int* sel;
    const int* pos;
    const int* cu;
    const float* sink;
    uint16_t* out;
    long qr, outr, wbtr, wbtc, nwblk, cbtr, cbtc, ncblk, selr, selc, wus, ps, cs, sks;
    int nwbt, bs, ncbt, cbs, ratio, S, M, H, win, nk, nkp;
    int cnv;                                         /* latent_format nvfp4: compressed entries packed */
    int cslot;                                       /* the compressed cache's slots a position (D / ratio plain) */
    float scale;
    int wf8;                                         /* window_format fp8_e4m3: window keys packed (lever KVWIN) */
    /* Lever NVG (RADIANCE_DS41_NVGATHER, 10.11.): the packed latent's selected entries, unpacked to bf16 by
     * ds41_latent_gather_nv4_kernel into the launch's scratch, [M][nk - win][D] (row m's selection j at
     * cg + m cgr + j D); the decode band's plain kernel (cnv 0) then reads a valid selection there instead of
     * in the cache. Null: the cache (every other launch and kernel). */
    const uint16_t* cg;
    long cgr;
    /* KVRAM (rad_kv_group_host_backed; r4d_kvhb below): non-null when the compressed cache is a slot pool of a
     * host-backed group -- block blk is cres[blk]'s slot of cc when >= 0, else its row of the host mirror chost (the
     * same row layout, addressed by block id); ncblk is then the id space. */
    const int* cres;
    const unsigned char* chost;
};

constexpr int kDsAttnD = 512;

/* The compressed entry of selection c in block blk: the cache row as before, or under KVRAM the slot's row / the
 * mirror row in place (the same bytes either way: the writer keeps both, the engine copies before it maps). */
__device__ __forceinline__ const uint16_t* ds_centry(const DsAttnArgs& a, long blk, long c) {
    const long off = (c * a.ratio) % a.cbs;
    if (!a.cres) return a.cc + (blk * a.cbs + off) * (long)a.cslot;
    const int sl = a.cres[blk];
    return sl >= 0 ? a.cc + ((long)sl * a.cbs + off) * (long)a.cslot
                   : (const uint16_t*)(a.chost + (blk * a.cbs + off) * (long)a.cslot * 2);
}

/* ---- the fp8 window slot (window_format fp8_e4m3, lever KVWIN; r4d_ds41_qrt.h ds_w8_*): a window key is 512
 * e4m3 codes (value d at byte d), then 16 scale bytes (block d / 32 at byte 512 + d / 32): 528 bytes, 264 bf16
 * slots. Value d is e4m3(code) x f32(e << 23) in f32, exact: the stored bf16's value wherever window_store /
 * the fold packed it (r4d_ds41_qrt.h). The decode is v_cvt_pk_f32_fp8 (two codes, exact) and one multiply a
 * value; the zero row (all zero bytes) decodes to zeros. */
constexpr int kDsW8Bytes = r4d_ds41q::ds_w8_bytes(kDsAttnD);   /* 528 */
constexpr int kDsW8Slot = kDsW8Bytes / 2;                       /* 264 bf16 slots */
constexpr int kDsW8Pieces = kDsW8Bytes / 16;                    /* 33 16-byte pieces */
__device__ __forceinline__ float ds_w8_sf(uint32_t e) { return __uint_as_float((e & 0xffu) << 23); }
/* The two codes in the low (H false) or high half of w, times s. */
template <bool H>
__device__ __forceinline__ void ds_w8_two(uint32_t w, float s, float& a, float& b) {
    const v2f f = __builtin_amdgcn_cvt_pk_f32_fp8((int)w, H);
    a = f[0] * s;
    b = f[1] * s;
}
/* 64 columns of a packed window key from column chunk c (8 columns a chunk, c a multiple of 8): 64 code bytes at
 * byte 8c, two scale bytes at byte 512 + c/4 (blocks c/4 and c/4 + 1). */
struct DsW8Raw {
    uint4 c0, c1, c2, c3;
    uint32_t sc;
};

/* attn_sparse_sink_rope_roundtrip (lever K1 fold d): the decode band's kernel with the inverse rope and the
 * round trip of its output (rope_rows_roundtrip's work) in its epilogue. The rope's angle table and geometry
 * (rope_rows_body's cos_sin plane, columns [off, off + 2 half) of each 512-wide head, gptj pairs, sign -1 for
 * inverse) and the round trip's format and scale (quant_roundtrip's, blocks of 32). */
struct DsOrt {
    const float* cs;
    long cp, cst, tab_rows;
    int off, half, fmt, sc;
    float sign;
    /* VRAM audit track R (26.11.2026): the cos_sin row a row's rope reads, rpos[m * rps] -- the op's optional rope_rows
     * operand (rope_table_at_row's rows) where given, else the attention's own positions (pos / ps): the same values as
     * before, read through these. */
    const int* rpos;
    long rps;
};
struct DsAttnArgsOrt : DsAttnArgs {
    DsOrt o;
};
template <bool ORT>
using DsAttnArgsT = std::conditional_t<ORT, DsAttnArgsOrt, DsAttnArgs>;
/* attn_sparse_sink_dqr (lever DQR, DRAFTER track 21.11.2026 round 69): the WMMA form (ds41_attn_sparse_sink_wm_kernel QO)
 * with q's FORWARD rope on load and the output's INVERSE rope + round trip in its epilogue -- the DSpark stage's q_rope ->
 * attention -> o_rope / o_q (or DOF's o_f) as one launch. Both ropes at the ROWS' OWN positions (qpos: rope_rows' operand),
 * not the attention's (pos = each row at its block's last position); o.sign the output's (-1), qsign q's (+1). */
struct DsAttnArgsQo : DsAttnArgs {
    DsOrt o;
    const int* qpos;
    long qps;
    float qsign;
    int abl;   /* bench only (r4d_dqr_abl_pin): bit 0 skips q's rope, bit 1 the output's (the bytes then differ); 0 served */
};

/* Lever DKV-U (RADIANCE_DS41_LATUNPACK, 14.11.2026): a prefill pass's packed compressed entries, unpacked once by
 * latent_unpack into `lu` ([lucap][D] bf16, the operand `unpacked`): sequence s's entries [lo_s, hi_s) at rows
 * off_s + (c - lo_s), the pass's sequences in order, each taking what the earlier ones left of lucap (ds_lu_span).
 * The WMMA prefill form then reads a 16-key tile whose every valid packed key the plan holds there as plain bf16
 * rows; a tile with one it does not hold unpacks itself as before. */
struct DsAttnArgsU : DsAttnArgs {
    uint16_t* lu;
    long lucap;
};
constexpr int kLuSeqMax = 256;                       /* the plan's sequences a pass (latent_unpack's LDS table) */
/* Sequence s's entries the plan may hold: (its last row's position + 1) / ratio -- the attention's own `last` (the row
 * cu[s + 1] - 1, clamped into the pass) -- at most the block table's reach; none for an empty sequence. Every row of
 * s selects below it (index_topk: j < (pos + 1) / ratio). */
__device__ __forceinline__ long ds_lu_reach(const DsAttnArgs& a, int s) {
    const long r0 = a.cu[(long)s * a.cs], r1 = a.cu[(long)(s + 1) * a.cs];
    if (r1 <= r0) return 0;
    long lr = r1 - 1;
    lr = lr < 0 ? 0 : (lr >= a.M ? a.M - 1 : lr);
    const long n = ((long)a.pos[lr * a.ps] + 1) / a.ratio, nmax = (long)a.ncbt * a.cbs / a.ratio;
    return n < 0 ? 0 : (n > nmax ? nmax : n);
}
/* The plan's span of sequence s: entries [*lo, *hi) at rows *off .. of lu (latent_unpack's and the attention's
 * arithmetic, the same integers from the same operands). */
__device__ __forceinline__ void ds_lu_span(const DsAttnArgs& a, long cap, int s, long* lo, long* hi, long* off) {
    long acc = 0;
    for (int t = 0; t < s; ++t) {
        const long n = ds_lu_reach(a, t);
        acc += n < cap - acc ? n : cap - acc;
    }
    const long n = ds_lu_reach(a, s), take = n < cap - acc ? n : cap - acc;
    *lo = n - take;
    *hi = n;
    *off = acc;
}

/* The bf16 at column d of a packed entry (byte d/2's nibble, block d/16's scale), and the pair at an
 * even d as a word (value d low). */
__device__ __forceinline__ uint32_t ds_nv4_col(const uint16_t* kk, int d) {
    const unsigned char* b = (const unsigned char*)kk;
    const uint32_t code = ((uint32_t)b[d / 2] >> (4 * (d & 1))) & 15u;
    return ds_nv4_bf16(code, ds_e4m3_f32(b[kDsAttnD / 2 + d / 16]));
}
__device__ __forceinline__ uint32_t ds_nv4_pair(uint32_t byte2, uint32_t sbyte) {
    const float sc = ds_e4m3_f32(sbyte);
    return ds_nv4_bf16(byte2 & 15u, sc) | (ds_nv4_bf16((byte2 >> 4) & 15u, sc) << 16);
}
constexpr int kDsTileRow = 80;                       /* 32 bf16 of a key + 16 bytes of padding */
constexpr int kDsTileBytes = 8 * 32 * kDsTileRow;    /* one 32-key tile a wave */

__host__ __device__ constexpr long ds_attn_tile_off(int nkp, int hg) {
    return ((long)nkp * 8 + (long)hg * nkp * 4 + (long)hg * 8 + 15) / 16 * 16;
}

/* Workgroup (d half, head group, row). LDS: the row's key pointers (null = no key), scores then p
 * [HG][nkp], max and den [HG], and the waves' transpose tiles. */
template <int HG, int DS>
__global__ __launch_bounds__(256) void ds41_attn_sparse_sink_kernel(DsAttnArgs a) { R4D_IKA_ENTRY();
    constexpr int D = kDsAttnD, NW = 8, DPT = D / DS / 256;
    static_assert(DPT == 1 || DPT == 2, "one or two columns a thread");
    const uint16_t** kp = (const uint16_t**)r4d_ds41_sparse_dyn;
    float* sp = (float*)(r4d_ds41_sparse_dyn + (long)a.nkp * 8);
    float* smx = sp + (long)HG * a.nkp;
    float* sden = smx + HG;
    unsigned char* tile = r4d_ds41_sparse_dyn + ds_attn_tile_off(a.nkp, HG);
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const int hg0 = blockIdx.y * HG;
    const int hmax = min(HG, a.H - hg0);
    const int dcol = blockIdx.x * (D / DS) + tid * DPT;
    for (long m = blockIdx.z; m < a.M; m += gridDim.z) {
        /* ---- the row's keys, in libref's order: the window, then the selections */
        const int s = ds_seq_of_row(a.cu, a.cs, a.S, m);
        const long p = a.pos[m * a.ps];
        long lr = (long)a.cu[(long)(s + 1) * a.cs] - 1;
        lr = lr < 0 ? 0 : (lr >= a.M ? a.M - 1 : lr);
        const long last = a.pos[lr * a.ps];
        const long first = last + 1 - (long)a.wused[(long)s * a.wus];
        for (int k = tid; k < a.nkp; k += 256) {
            const uint16_t* ptr = nullptr;
            if (k < a.win) {
                const long j = p - a.win + 1 + k, r = j - first;
                if (j >= 0 && r >= 0 && r / a.bs < a.nwbt) {
                    const long blk = a.wbt[(long)s * a.wbtr + (r / a.bs) * a.wbtc];
                    if (blk >= 0 && blk < a.nwblk) ptr = a.wc + (blk * a.bs + r % a.bs) * (long)(a.wf8 ? kDsW8Slot : D);
                }
            } else if (k < a.nk) {
                const long c = a.sel[m * a.selr + (long)(k - a.win) * a.selc];
                if (c >= 0 && (c * a.ratio) / a.cbs < a.ncbt) {
                    const long blk = a.cbt[(long)s * a.cbtr + ((c * a.ratio) / a.cbs) * a.cbtc];
                    if (blk >= 0 && blk < a.ncblk)
                        ptr = ds_centry(a, blk, c);
                }
            }
            kp[k] = ptr;
        }
        __syncthreads();

        /* ---- scores: a lane a key, each dot in d order. A wave loads its 32 keys 32 columns at a
         * time (four lanes a key, 16 bytes each), transposes them through its tile and reads its own
         * key's row back; q is uniform, so it comes through scalar loads. */
        {
            const uint32_t* qrow = (const uint32_t*)(a.q + m * a.qr) + (long)hg0 * (D / 2);
            unsigned char* tb = tile + wave * (32 * kDsTileRow);
            for (int kb = wave * 32; kb < a.nk; kb += NW * 32) {
                const uint16_t* lp[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kk = kb + i * 8 + (lane >> 2);
                    lp[i] = kk < a.nk ? kp[kk] : nullptr;
                }
                /* window_format fp8_e4m3: this lane's own key, when it is a packed window key, is read straight
                 * from its slot (32 code bytes and a scale byte a chunk) and decoded to the f32 values its dot
                 * takes; the tile carries the other keys */
                const unsigned char* w8k = nullptr;
                if (a.wf8 && kb + lane < a.nk && kb + lane < a.win) w8k = (const unsigned char*)kp[kb + lane];
                float acc[HG];
#pragma unroll
                for (int h = 0; h < HG; ++h) acc[h] = 0.0f;
                for (int c = 0; c < D / 32; ++c) {
                    uint4 v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int col = c * 32 + (lane & 3) * 8;
                        if (a.cnv && kb + i * 8 + (lane >> 2) >= a.win && lp[i]) {   /* a packed entry */
                            const unsigned char* b = (const unsigned char*)lp[i];
                            v[i] = ds_nv4_unpack8(*(const uint32_t*)(b + col / 2), ds_e4m3_f32(b[D / 2 + col / 16]));
                        } else if (a.wf8 && kb + i * 8 + (lane >> 2) < a.win) {   /* a packed window key: its lane reads it */
                            v[i] = make_uint4(0, 0, 0, 0);
                        } else {
                            v[i] = lp[i] ? *(const uint4*)(lp[i] + col) : make_uint4(0, 0, 0, 0);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        *(uint4*)(tb + (i * 8 + (lane >> 2)) * kDsTileRow + (lane & 3) * 16) = v[i];
                    ds_wave_sync();
                    /* Eight columns at a time keeps HG x 4 q words live, within the scalar file. */
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        const uint4 ri = *(const uint4*)(tb + lane * kDsTileRow + i * 16);
                        const uint32_t wk[4] = { ri.x, ri.y, ri.z, ri.w };
                        float kf[8];
                        if (w8k) {
                            const uint2 cw = *(const uint2*)(w8k + c * 32 + i * 8);
                            const float sf = ds_w8_sf(w8k[D + c]);
                            ds_w8_two<false>(cw.x, sf, kf[0], kf[1]);
                            ds_w8_two<true>(cw.x, sf, kf[2], kf[3]);
                            ds_w8_two<false>(cw.y, sf, kf[4], kf[5]);
                            ds_w8_two<true>(cw.y, sf, kf[6], kf[7]);
                        } else {
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                kf[2 * e] = bf16w_lo(wk[e]);
                                kf[2 * e + 1] = bf16w_hi(wk[e]);
                            }
                        }
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float k0 = kf[2 * e], k1 = kf[2 * e + 1];
                            const int qi = c * 16 + i * 4 + e;
#pragma unroll
                            for (int h = 0; h < HG; ++h) {
                                const uint32_t qw = qrow[(long)(h < hmax ? h : 0) * (D / 2) + qi];
                                acc[h] = __builtin_fmaf(bf16w_lo(qw), k0, acc[h]);
                                acc[h] = __builtin_fmaf(bf16w_hi(qw), k1, acc[h]);
                            }
                        }
                    }
                    ds_wave_sync();                  /* the tile's reads before the next chunk's writes */
                }
                const int k = kb + lane;
                if (k < a.nk) {
                    const bool have = kp[k] != nullptr;
#pragma unroll
                    for (int h = 0; h < HG; ++h) sp[(long)h * a.nkp + k] = have ? acc[h] * a.scale : -kDsInf;
                }
            }
        }
        __syncthreads();

        /* ---- per head (one wave each): max floored at -1e30, then p in place (0 for no key) */
        if (wave < HG) {
            float* sh = sp + (long)wave * a.nkp;
            float mx = -1e30f;
            for (int k = lane; k < a.nk; k += 32) {
                const float v = sh[k];
                mx = mx < v ? v : mx;
            }
            mx = r4d_wave_max(mx);
            for (int k = lane; k < a.nkp; k += 32)
                sh[k] = (k < a.nk && kp[k]) ? ds_expf(sh[k] - mx) : 0.0f;
            if (lane == 0) smx[wave] = mx;
        }
        __syncthreads();

        /* ---- sum p k and sum p, key by key in libref's order. A key with no entry adds p = 0 times
         * k = 0, which leaves both sums as they were (they start at +0 and never reach -0). */
        float acc[HG][DPT], den[HG];
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            den[h] = 0.0f;
#pragma unroll
            for (int d = 0; d < DPT; ++d) acc[h][d] = 0.0f;
        }
        for (int k = 0; k < a.nkp; k += 4) {
            float kv[4][DPT];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint16_t* ptr = kp[k + u];
                const bool pk = a.cnv && k + u >= a.win && ptr;   /* a packed entry */
                if (a.wf8 && k + u < a.win && ptr) {   /* a packed window key: its codes and scale, in f32 */
                    const unsigned char* b = (const unsigned char*)ptr;
                    const float sf = ds_w8_sf(b[D + dcol / 32]);
                    float f0, f1;
                    ds_w8_two<false>(DPT == 2 ? (uint32_t)*(const uint16_t*)(b + dcol) : (uint32_t)b[dcol], sf, f0, f1);
                    kv[u][0] = f0;
                    kv[u][DPT - 1] = DPT == 2 ? f1 : f0;
                } else if constexpr (DPT == 2) {
                    const uint32_t w = pk ? ds_nv4_col(ptr, dcol) | (ds_nv4_col(ptr, dcol + 1) << 16)
                                          : (ptr ? *(const uint32_t*)(ptr + dcol) : 0u);
                    kv[u][0] = bf16w_lo(w);
                    kv[u][DPT - 1] = bf16w_hi(w);
                } else {
                    kv[u][0] = pk ? bf16w_lo(ds_nv4_col(ptr, dcol))
                                  : (ptr ? bf16_to_f32((uint16_t)ldg_u16(ptr + dcol)) : 0.0f);
                }
            }
#pragma unroll
            for (int h = 0; h < HG; ++h) {
                const float4 pv = *(const float4*)(sp + (long)h * a.nkp + k);
                const float pk[4] = { pv.x, pv.y, pv.z, pv.w };
#pragma unroll
                for (int u = 0; u < 4; ++u) {
#pragma unroll
                    for (int d = 0; d < DPT; ++d) {
                        const float prod = pk[u] * kv[u][d];
                        acc[h][d] = acc[h][d] + prod;
                    }
                }
                if (wave == 0) {
#pragma unroll
                    for (int u = 0; u < 4; ++u) den[h] = den[h] + pk[u];
                }
            }
        }
        if (wave == 0 && lane < hmax) {
            float dn = den[0];
#pragma unroll
            for (int h = 1; h < HG; ++h)
                if (lane == h) dn = den[h];
            sden[lane] = dn + ds_expf(a.sink[(long)(hg0 + lane) * a.sks] - smx[lane]);
        }
        __syncthreads();
        uint16_t* orow = a.out + m * a.outr + (long)hg0 * D + dcol;
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            if (h >= hmax) break;
            const float dn = sden[h];
            if constexpr (DPT == 2) {
                const uint32_t lo = ds_bf16_bits(acc[h][0] / dn), hi = ds_bf16_bits(acc[h][DPT - 1] / dn);
                *(uint32_t*)(orow + (long)h * D) = lo | (hi << 16);
            } else {
                orow[(long)h * D] = (uint16_t)ds_bf16_bits(acc[h][0] / dn);
            }
        }
        __syncthreads();
    }
}

/* ================================================================== attn_sparse_sink, decode band
 *
 * Passes of at most kWmRows rows (decode, speculative verify) run the chains of the kernel above,
 * each in its order and with its roundings, so its bits; only which thread runs a chain changes.
 * (Where two NaNs of different sign meet in one add, which one propagates follows the operand order
 * the compiler picked, in the kernel above as here: such outputs are NaN in both, their sign bit
 * may differ.) A workgroup is a (head group of HG, row) of NT threads:
 *   keys     the row's key pointers in LDS (a zero row for no key), q as f32 in LDS, the expf
 *            table, the sinks.
 *   scores   a lane a key, HS heads at a time: each dot in d order, the key read straight from
 *            global 16 bytes at a time, two 128-byte lines in flight, q broadcast from LDS (four
 *            heads: from its bf16 row by scalar loads). Each
 *            wave keeps its 32 keys' maximum per head (floored at -1e30; a NaN score never wins,
 *            as in `mx < v ? v : mx`); the max is order-free, a -0/+0 choice included (s - max
 *            and sink - max give the same exp either way).
 *   softmax  p = glibc expf(s - max), a thread a key.
 *   PV       a thread owns DPT latent columns x HPT heads and sums p k over the keys in key order;
 *            sum p, key by key, in the first wave of each head part. The keys come either straight
 *            from global (PVD: a wave walks 32-key blocks, one block's loads in flight, no barrier)
 *            or through LDS tiles of NT/64 keys (a thread one 16-byte piece, P tiles in flight in
 *            registers, a barrier a tile). A no-key slot adds p = 0 times a zero row: +0, which
 *            leaves a sum that starts at +0 unchanged.
 * No global load may sit under a branch: the wait-count pass then waits for every load in flight
 * (s_wait_loadcnt 0) and the pipelining is gone; loads past the end read the zero row instead. */
__device__ __align__(16) uint16_t kDsZeroKey[kDsAttnD];

/* 16 bytes at p[i] by a global (not flat) load. */
typedef unsigned int ds_v4u __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 ds_ldg16(const uint16_t* p, int i) {
    const ds_v4u v = ((__attribute__((address_space(1))) const ds_v4u*)p)[i];
    return make_uint4(v.x, v.y, v.z, v.w);
}

/* ---- the packed latent's loads (latent_format nvfp4, layout above ds_nv4_bytes): 64 columns of a
 * packed entry from column chunk c (8 columns a chunk, c a multiple of 8) are 32 code bytes at byte
 * 4c and 4 scale bytes at byte 256 + c/2; unpacked, they are the 8 x 16 bytes of bf16 the plain
 * entry holds there. The zero row (all zero bytes) unpacks to zeros. */
struct DsNv4Raw {
    uint4 c0, c1;
    uint32_t sc;
};
__device__ __forceinline__ DsNv4Raw ds_nv4_ld64(const uint16_t* kk, int c) {
    DsNv4Raw r;
    r.c0 = ds_ldg16(kk, c / 4);
    r.c1 = ds_ldg16(kk, c / 4 + 1);
    r.sc = ((__attribute__((address_space(1))) const uint32_t*)kk)[64 + c / 8];
    return r;
}
__device__ __forceinline__ void ds_nv4_unpack64(const DsNv4Raw& r, uint4 (&o)[8]) {
    const uint32_t w[8] = { r.c0.x, r.c0.y, r.c0.z, r.c0.w, r.c1.x, r.c1.y, r.c1.z, r.c1.w };
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = ds_nv4_unpack8(w[i], ds_e4m3_f32((r.sc >> (8 * (i / 2))) & 0xffu));
}
/* Lever DKV-F (14.11.2026): the same 64 columns by the decode kernels' v3 decode (ds_nv4_unpack8_fast at
 * ds_e4m3_half of each block's scale byte: about seven instructions a value against ds_nv4_bf16 / ds_e4m3_f32's
 * selects and subnormal loop), the same bf16 words (NVG's gather and the tiled PV unpack so; the op's tests hold
 * both to the bf16 cache). */
__device__ __forceinline__ void ds_nv4_unpack64_fast(const DsNv4Raw& r, uint4 (&o)[8]) {
    const uint32_t w[8] = { r.c0.x, r.c0.y, r.c0.z, r.c0.w, r.c1.x, r.c1.y, r.c1.z, r.c1.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float sh = ds_e4m3_half((r.sc >> (8 * i)) & 0xffu);
        o[2 * i] = ds_nv4_unpack8_fast(w[2 * i], sh);
        o[2 * i + 1] = ds_nv4_unpack8_fast(w[2 * i + 1], sh);
    }
}

struct DsDecLds {
    long kp, sp, smx, sden, tab, u, sq, bmax, nvt, total;
};
/* The packed direct PV's decode tables (8.11., v3), past everything else: 256 code-byte entries of
 * two words -- the bits of (float) 2|e2m1| of the low and the high nibble, each with its code's sign
 * bit -- then 256 floats ds_e4m3_half(b). */
constexpr long kDsNvTabBytes = 256 * 8 + 256 * 4;
/* nkq: keys rounded up to 32. kp [nkq] pointers, sp [HG][nkq] scores then p, smx / sden [HG] (sden
 * holds the sinks until the den), tab the 32 doubles of the expf table; then, in one region,
 * sq [HG][512] q and bmax [HG][nkq/32] block maxima (scores) or the two key tiles of a tiled PV
 * (2 x nt x 16 bytes; nt = 0 for the direct PV); nvt the packed direct PV's tables (nvt true). */
__host__ __device__ constexpr DsDecLds ds_dec_lds(int nkq, int hg, int nt, bool nvt = false) {
    DsDecLds l{};
    l.kp = 0;
    l.sp = (long)nkq * 8;
    l.smx = l.sp + (long)hg * nkq * 4;
    l.sden = l.smx + (long)hg * 4;
    l.tab = (l.sden + (long)hg * 4 + 15) / 16 * 16;
    l.u = l.tab + 32 * 8;
    l.sq = l.u;
    l.bmax = l.sq + (long)hg * kDsAttnD * 4;
    const long sc = l.bmax + (long)hg * (nkq / 32) * 4, pv = l.u + 2L * nt * 16;
    l.total = sc > pv ? sc : pv;
    l.nvt = (l.total + 15) / 16 * 16;
    if (nvt) l.total = l.nvt + kDsNvTabBytes;
    return l;
}

/* ds_expf with the table read from `tab` (an LDS copy of kDsExp2fTab): the same operations. */
__device__ __forceinline__ float ds_expf_tab(float x, const unsigned long long* tab) {
    const uint32_t ux = __float_as_uint(x);
    const uint32_t abstop = (ux >> 20) & 0x7ffu;
    if (abstop >= 0x42bu) {
        if (ux == 0xff800000u) return 0.0f;
        if (abstop >= 0x7f8u) return x + x;
        if (x > 0x1.62e42ep6f) return kDsInf;
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double xd = (double)x;
    double z = 0x1.71547652b82fep+5 * xd;
    double kd = z + 0x1.8p+52;
    const unsigned long long ki = (unsigned long long)__double_as_longlong(kd);
    kd -= 0x1.8p+52;
    const double r = z - kd;
    unsigned long long t = tab[ki % 32];
    t += ki << 47;
    const double s = __longlong_as_double((long long)t);
    z = 0x1.c6af84b912394p-20 * r + 0x1.ebfce50fac4f3p-13;
    const double r2 = r * r;
    double y = 0x1.62e42ff0c52d6p-6 * r + 1.0;
    y = z * r2 + y;
    y = y * s;
    return (float)y;
}

/* An offset of 0 the compiler cannot see through, made after the running sums and before the
 * next 16 key bytes are unpacked: the q reads and key conversions of 8 columns cannot be hoisted
 * above the previous columns' fmas (HS x 64 live floats spilled otherwise). */
template <int HS>
__device__ __forceinline__ int ds_dec_step(const float (&acc)[HS], uint32_t (&w)[4]) {
    int z;
#ifdef R4D_EMU_HOST   /* tests/r4d_emu: no ISA on the host; the offset is 0 there too */
    (void)acc;
    (void)w;
    z = 0;
#else
    if constexpr (HS == 1)
        asm volatile("v_mov_b32 %0, 0" : "=v"(z), "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]) : "v"(acc[0]));
    else if constexpr (HS == 2)
        asm volatile("v_mov_b32 %0, 0" : "=v"(z), "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3])
                     : "v"(acc[0]), "v"(acc[1]));
    else
        asm volatile("v_mov_b32 %0, 0" : "=v"(z), "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3])
                     : "v"(acc[0]), "v"(acc[1]), "v"(acc[2]), "v"(acc[3]));
#endif
    return z;
}

/* 64 latent columns of one key (8 x 16 bytes) into the HS dots, in d order. With more than one
 * head, step i+1's q reads go out (behind the fence of step i-1's sums) before step i's fmas. */
template <int HS>
__device__ __forceinline__ void ds_dec_dot(float (&acc)[HS], const uint4 (&r)[8], const float* qp) {
    static_assert(HS == 1 || HS == 2 || HS == 4, "head subgroup");
    if constexpr (HS == 1) {
        /* one head: 64 hoisted q floats fit (no spill), and the hoist hides the LDS latency */
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t wk[4] = { r[i].x, r[i].y, r[i].z, r[i].w };
            const float4 qa = *(const float4*)(qp + i * 8);
            const float4 qb = *(const float4*)(qp + i * 8 + 4);
            const float qv[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[0] = __builtin_fmaf(qv[2 * e], bf16w_lo(wk[e]), acc[0]);
                acc[0] = __builtin_fmaf(qv[2 * e + 1], bf16w_hi(wk[e]), acc[0]);
            }
        }
    } else {
        float4 qc[HS][2], qn[HS][2];
        uint32_t wc[4] = { r[0].x, r[0].y, r[0].z, r[0].w }, wn[4];
        {
            const float* qi = qp + ds_dec_step<HS>(acc, wc);
#pragma unroll
            for (int h = 0; h < HS; ++h) {
                qc[h][0] = *(const float4*)(qi + h * kDsAttnD);
                qc[h][1] = *(const float4*)(qi + h * kDsAttnD + 4);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i + 1 < 8) {
                wn[0] = r[i + 1].x; wn[1] = r[i + 1].y; wn[2] = r[i + 1].z; wn[3] = r[i + 1].w;
                const float* qi = qp + ds_dec_step<HS>(acc, wn) + (i + 1) * 8;
#pragma unroll
                for (int h = 0; h < HS; ++h) {
                    qn[h][0] = *(const float4*)(qi + h * kDsAttnD);
                    qn[h][1] = *(const float4*)(qi + h * kDsAttnD + 4);
                }
            }
#pragma unroll
            for (int h = 0; h < HS; ++h) {
                const float qv[8] = { qc[h][0].x, qc[h][0].y, qc[h][0].z, qc[h][0].w,
                                      qc[h][1].x, qc[h][1].y, qc[h][1].z, qc[h][1].w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[h] = __builtin_fmaf(qv[2 * e], bf16w_lo(wc[e]), acc[h]);
                    acc[h] = __builtin_fmaf(qv[2 * e + 1], bf16w_hi(wc[e]), acc[h]);
                }
            }
            if (i + 1 < 8) {
#pragma unroll
                for (int h = 0; h < HS; ++h) { qc[h][0] = qn[h][0]; qc[h][1] = qn[h][1]; }
#pragma unroll
                for (int e = 0; e < 4; ++e) wc[e] = wn[e];
            }
        }
    }
}

/* Lever DXS-Q (DRAFTER track 19.11.2026 round 14): q's words through the constant address space -- q is an input no launch
 * writes -- so the compiler issues them as scalar loads into SGPRs and splits each bf16 pair on the SALU; through the generic
 * pointer it issued vector loads (the same 16 bytes in every lane) and one VALU conversion a fma. The same values: the same
 * fmas, the same bits (tools/dbench/tbench on ds41-drafter-wip-dxs: output hash equal at 1 / 16 / 32 / 40 / 48 / 64 rows). */
#ifdef R4D_EMU_HOST   /* tests/r4d_emu: the host has no address spaces */
typedef const uint32_t* ds_cq;
#else
typedef const __attribute__((address_space(4))) uint32_t* ds_cq;
#endif
/* The HS-head dot of ds_dec_dot with q read straight from its bf16 row by scalar loads (wave-uniform
 * addresses: qw the row's words at this chunk, ho[h] head h's word offset), so the q values take
 * neither LDS bandwidth nor VGPRs. The same fmas in the same order. */
template <int HS>
__device__ __forceinline__ void ds_dec_dot_s(float (&acc)[HS], const uint4 (&r)[8], const uint32_t* qw,
                                             const int (&ho)[HS]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t wk[4] = { r[i].x, r[i].y, r[i].z, r[i].w };
        const int z = __builtin_amdgcn_readfirstlane(ds_dec_step<HS>(acc, wk));
        const uint32_t* qi = qw + z + i * 4;
#pragma unroll
        for (int h = 0; h < HS; ++h) {
            const ds_cq qh = (ds_cq)(qi + ho[h]);
            const uint32_t qq[4] = { qh[0], qh[1], qh[2], qh[3] };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[h] = __builtin_fmaf(bf16w_lo(qq[e]), bf16w_lo(wk[e]), acc[h]);
                acc[h] = __builtin_fmaf(bf16w_hi(qq[e]), bf16w_hi(wk[e]), acc[h]);
            }
        }
    }
}

/* ds_dec_dot (QS false) or ds_dec_dot_s (QS) over a packed key's 64 columns, the raw code words and
 * scale bytes of ds_nv4_ld64: each 8-column word is unpacked right before its fmas, behind the fence
 * of the previous word's sums (ds_dec_step), so one word's bf16 is live at a time. Unpacking all 64
 * columns ahead (ds_nv4_unpack64) held 32 more VGPRs beside the raw words and the hoisted q, and the
 * 1024-thread forms spilled (7.11.). The same fmas in the same order: the same bits. */
template <int HS, bool QS>
__device__ __forceinline__ void ds_dec_dot_nv(float (&acc)[HS], const DsNv4Raw& r, const float* qp,
                                              const uint32_t* qw, const int (&ho)[HS]) {
    const uint32_t w8[8] = { r.c0.x, r.c0.y, r.c0.z, r.c0.w, r.c1.x, r.c1.y, r.c1.z, r.c1.w };
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t f[4] = { w8[i], (r.sc >> (8 * (i / 2))) & 0xffu, 0u, 0u };
        const int z = ds_dec_step<HS>(acc, f);
        const float sh = ds_e4m3_half(f[1]);
        const float kf[8] = {                            /* the 8 values as f32: the bf16's own value */
            ds_nv4_at<0>(f[0], sh), ds_nv4_at<4>(f[0], sh), ds_nv4_at<8>(f[0], sh), ds_nv4_at<12>(f[0], sh),
            ds_nv4_at<16>(f[0], sh), ds_nv4_at<20>(f[0], sh), ds_nv4_at<24>(f[0], sh), ds_nv4_at<28>(f[0], sh) };
        if constexpr (QS) {
            const uint32_t* qi = qw + __builtin_amdgcn_readfirstlane(z) + i * 4;
#pragma unroll
            for (int h = 0; h < HS; ++h) {
                const ds_cq qh = (ds_cq)(qi + ho[h]);
                const uint32_t qq[4] = { qh[0], qh[1], qh[2], qh[3] };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[h] = __builtin_fmaf(bf16w_lo(qq[e]), kf[2 * e], acc[h]);
                    acc[h] = __builtin_fmaf(bf16w_hi(qq[e]), kf[2 * e + 1], acc[h]);
                }
            }
        } else {
            /* one head: q not behind the fence (64 hoisted floats, as ds_dec_dot); more: behind it */
            const float* qi = qp + (HS == 1 ? 0 : z) + i * 8;
#pragma unroll
            for (int h = 0; h < HS; ++h) {
                const float4 qa = *(const float4*)(qi + h * kDsAttnD);
                const float4 qb = *(const float4*)(qi + h * kDsAttnD + 4);
                const float qv[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[h] = __builtin_fmaf(qv[2 * e], kf[2 * e], acc[h]);
                    acc[h] = __builtin_fmaf(qv[2 * e + 1], kf[2 * e + 1], acc[h]);
                }
            }
        }
    }
}

/* Four keys (their DPT columns in kw) into the HPT heads' sums p k, and sum p in the den wave,
 * each chain in key order (libref's mul, then add). */
template <int HPT, int DPT>
__device__ __forceinline__ void ds_dec_pv4(float (&acc)[HPT][DPT], float (&den)[HPT], const uint32_t (&kw)[4],
                                           const float* ph, int nkq, int k0, bool dw) {
    float kf[4][DPT];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        kf[u][0] = bf16w_lo(kw[u]);
        if constexpr (DPT == 2) kf[u][DPT - 1] = bf16w_hi(kw[u]);
    }
#pragma unroll
    for (int j = 0; j < HPT; ++j) {
        const float4 pv = *(const float4*)(ph + (long)j * nkq + k0);
        const float pk[4] = { pv.x, pv.y, pv.z, pv.w };
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int d = 0; d < DPT; ++d) {
                const float prod = pk[u] * kf[u][d];
                acc[j][d] = acc[j][d] + prod;
            }
        }
        if (dw) {
#pragma unroll
            for (int u = 0; u < 4; ++u) den[j] = den[j] + pk[u];
        }
    }
}

/* The DPT columns at dcol of the 32 keys whose pointers lanes 0..31 hold (a wave-uniform pointer a
 * key, through readlane), straight from global. */
template <int DPT>
__device__ __forceinline__ void ds_dec_pvld(uint32_t (&kv)[32], const uint16_t* lp, int dcol) {
    const unsigned long long v = (unsigned long long)lp;
    const int lo = (int)(uint32_t)v, hi = (int)(uint32_t)(v >> 32);
#pragma unroll
    for (int u = 0; u < 32; ++u) {
        const unsigned long long pu = ((unsigned long long)(uint32_t)__builtin_amdgcn_readlane(hi, u) << 32) |
                                      (uint32_t)__builtin_amdgcn_readlane(lo, u);
        const uint16_t* p = (const uint16_t*)pu + dcol;
        if constexpr (DPT == 2) kv[u] = *(__attribute__((address_space(1))) const uint32_t*)p;
        else kv[u] = ldg_u16(p);
    }
}

/* ds_dec_pvld for packed keys (DPT 2: dcol even, the pair in one code byte): the code byte and the
 * scale byte of N of the 32 keys, those whose pointers lanes b0 .. b0 + N - 1 hold (b0 wave-uniform). The two bytes of a
 * key sit in two registers until they land, so a packed ring holds half the plain ring's keys (N 16)
 * for the same 32 loads in flight: a 32-key packed ring (64 registers in flight + 32 unpacking)
 * spilled 280-400 VGPRs to scratch in every 1024-thread form (7.11.: 1 row 30.3 ms/step vs 20.6). */
/* 8.11. (v3): both bytes of a key land in one register -- the code byte in the low half, the scale byte in the high
 * (kv = code | scale << 16) -- as two 16-bit halves of a vector (d16 loads). A 32-key slot then holds what a 16-key
 * slot held, so the direct PV walks the packed blocks a block a step, two blocks of loads in flight, as the plain walk
 * does (the 16-key ring took twice the steps, each behind the previous slot's sums). (Buffer loads from the same base,
 * tried for their SGPR addressing, land the bytes in two registers and spilled.) */
typedef unsigned short ds_u16x2 __attribute__((ext_vector_type(2)));
template <int N>
__device__ __forceinline__ void ds_dec_pvld_nv(uint32_t (&kv)[N], const uint16_t* lp, uint32_t cb, uint32_t sb, int b0) {
    const unsigned long long v = (unsigned long long)lp;
    const int lo = (int)(uint32_t)v, hi = (int)(uint32_t)(v >> 32);
#pragma unroll
    for (int u = 0; u < N; ++u) {
        const unsigned long long pu = ((unsigned long long)(uint32_t)__builtin_amdgcn_readlane(hi, b0 + u) << 32) |
                                      (uint32_t)__builtin_amdgcn_readlane(lo, b0 + u);
        const __attribute__((address_space(1))) const unsigned char* b =
            (const __attribute__((address_space(1))) unsigned char*)pu;
        ds_u16x2 h;
        h.x = (unsigned short)b[cb];
        h.y = (unsigned short)b[sb];
        kv[u] = __builtin_bit_cast(uint32_t, h);
    }
}
/* p through an empty asm that reads the PV sums: the packed PV ring's next loads cannot be hoisted
 * above the previous slot's fmas (the scheduler otherwise issued a whole block's loads at once, two
 * registers a key, and spilled). */
template <int HPT, int DPT>
__device__ __forceinline__ const uint16_t* ds_dec_pfence(const uint16_t* p, const float (&acc)[HPT][DPT]) {
#ifdef R4D_EMU_HOST
    (void)acc;
    return p;
#else
    static_assert(HPT * DPT <= 4, "the fence reads at most four sums");
    unsigned long long v = (unsigned long long)p;
    uint32_t lo = (uint32_t)v, hi = (uint32_t)(v >> 32);
    const float* f = &acc[0][0];
    if constexpr (HPT * DPT == 1) asm volatile("" : "+v"(lo), "+v"(hi) : "v"(f[0]));
    else if constexpr (HPT * DPT == 2) asm volatile("" : "+v"(lo), "+v"(hi) : "v"(f[0]), "v"(f[1]));
    else asm volatile("" : "+v"(lo), "+v"(hi) : "v"(f[0]), "v"(f[1]), "v"(f[2]), "v"(f[3]));
    return (const uint16_t*)(((unsigned long long)hi << 32) | lo);
#endif
}

/* ds_dec_pv4 over four packed keys (kv: code byte | scale byte << 16, DPT 2: the column pair of one code byte), the
 * values as f32 by ds_nv4_at -- the same products and sums in the same order as over their bf16. The forms with two
 * heads a PV thread (HPT 2) decode in registers, shared by the heads (the LDS tables below spilled them). */
template <int HPT, int DPT>
__device__ __forceinline__ void ds_dec_pv4_nv(float (&acc)[HPT][DPT], float (&den)[HPT], const uint32_t (&kw)[4],
                                              const float* ph, int nkq, int k0, bool dw) {
    static_assert(DPT == 2, "a code byte is a column pair");
    float kf[4][DPT];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const float sh = ds_e4m3_half(kw[u] >> 16);
        kf[u][0] = ds_nv4_at<0>(kw[u], sh);
        kf[u][1] = ds_nv4_at<4>(kw[u], sh);
    }
#pragma unroll
    for (int j = 0; j < HPT; ++j) {
        const float4 pv = *(const float4*)(ph + (long)j * nkq + k0);
        const float pk[4] = { pv.x, pv.y, pv.z, pv.w };
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int d = 0; d < DPT; ++d) {
                const float prod = pk[u] * kf[u][d];
                acc[j][d] = acc[j][d] + prod;
            }
        }
        if (dw) {
#pragma unroll
            for (int u = 0; u < 4; ++u) den[j] = den[j] + pk[u];
        }
    }
}
template <int HPT, int DPT, int N>
__device__ __forceinline__ void ds_dec_pvsum_nv(float (&acc)[HPT][DPT], float (&den)[HPT], const uint32_t (&kv)[N],
                                                const float* ph, int nkq, int k0, bool dw) {
#pragma unroll
    for (int u0 = 0; u0 < N; u0 += 4) {
        const uint32_t kw[4] = { kv[u0], kv[u0 + 1], kv[u0 + 2], kv[u0 + 3] };
        ds_dec_pv4_nv<HPT, DPT>(acc, den, kw, ph, nkq, k0 + u0, dw);
    }
}
/* Does a decode form decode the packed PV by the LDS tables: the direct PV with one head a PV thread (the kernel's
 * NHP = min(NT / (512 / DPT), HG), HPT = HG / NHP). The host sizes the LDS by it. */
__host__ __device__ constexpr bool ds_dec_nvt(int hg, int nt, int dpt, bool pvd, bool nv) {
    const int ncg = kDsAttnD / dpt, nhp = (nt / ncg) < hg ? (nt / ncg) : hg;
    return nv && pvd && hg / nhp == 1;
}
/* ds_dec_pv4 over four packed keys (kv: code byte | scale byte << 16, DPT 2: the column pair of one code byte) by
 * the LDS tables (tc: a code byte's two nibbles as the bits of (float) 2|e2m1| with the sign bit,
 * ts: ds_e4m3_half of a scale byte): the value is |t| x sh with t's sign bit or-ed in -- ds_nv4_at's float, its product
 * and its sign, the same bits -- in two loads, two multiplies and two ors a key instead of some twenty instructions. */
template <int HPT, int DPT>
__device__ __forceinline__ void ds_dec_pv4_nvt(float (&acc)[HPT][DPT], float (&den)[HPT], const uint32_t (&kw)[4],
                                               const float* ph, int nkq, int k0, bool dw, const uint2* tc,
                                               const float* ts) {
    static_assert(DPT == 2, "a code byte is a column pair");
    float kf[4][DPT];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const float sh = ts[kw[u] >> 16];
        const uint2 t = tc[kw[u] & 0xffu];
        kf[u][0] = __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, __builtin_fabsf(__builtin_bit_cast(float, t.x)) * sh) |
                                                 (t.x & 0x80000000u));
        kf[u][1] = __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, __builtin_fabsf(__builtin_bit_cast(float, t.y)) * sh) |
                                                 (t.y & 0x80000000u));
    }
#pragma unroll
    for (int j = 0; j < HPT; ++j) {
        const float4 pv = *(const float4*)(ph + (long)j * nkq + k0);
        const float pk[4] = { pv.x, pv.y, pv.z, pv.w };
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int d = 0; d < DPT; ++d) {
                const float prod = pk[u] * kf[u][d];
                acc[j][d] = acc[j][d] + prod;
            }
        }
        if (dw) {
#pragma unroll
            for (int u = 0; u < 4; ++u) den[j] = den[j] + pk[u];
        }
    }
}
template <int HPT, int DPT, int N>
__device__ __forceinline__ void ds_dec_pvsum_nvt(float (&acc)[HPT][DPT], float (&den)[HPT], const uint32_t (&kv)[N],
                                                 const float* ph, int nkq, int k0, bool dw, const uint2* tc,
                                                 const float* ts) {
#pragma unroll
    for (int u0 = 0; u0 < N; u0 += 4) {
        const uint32_t kw[4] = { kv[u0], kv[u0 + 1], kv[u0 + 2], kv[u0 + 3] };
        ds_dec_pv4_nvt<HPT, DPT>(acc, den, kw, ph, nkq, k0 + u0, dw, tc, ts);
    }
}
/* The table entries: code byte c's two values' (float) 2|e2m1| bits with the sign bit (ds_nv4_at<0>, <4>), and
 * ds_e4m3_half(c). */
__device__ __forceinline__ uint2 ds_nv4_tab(uint32_t c) {
    const uint32_t lo = __builtin_bit_cast(uint32_t, (float)((0xC8643210u >> ((c & 7u) << 2)) & 15u)) | ((c & 8u) << 28);
    const uint32_t hi = __builtin_bit_cast(uint32_t, (float)((0xC8643210u >> (((c >> 4) & 7u) << 2)) & 15u)) |
                        ((c & 0x80u) << 24);
    return make_uint2(lo, hi);
}

template <int HPT, int DPT, int N = 32>
__device__ __forceinline__ void ds_dec_pvsum(float (&acc)[HPT][DPT], float (&den)[HPT], const uint32_t (&kv)[N],
                                             const float* ph, int nkq, int k0, bool dw) {
#pragma unroll
    for (int u0 = 0; u0 < N; u0 += 4) {
        const uint32_t kw[4] = { kv[u0], kv[u0 + 1], kv[u0 + 2], kv[u0 + 3] };
        ds_dec_pv4<HPT, DPT>(acc, den, kw, ph, nkq, k0 + u0, dw);
    }
}

/* ---- the packed window keys in the decode band (window_format fp8_e4m3, lever KVWIN). Each takes the f32 values
 * the plain forms take from a bf16 key (ds_w8_two: the same value for every key window_store packed), so the
 * same fmas, products and sums run in the same order: the same bits. */
__device__ __forceinline__ DsW8Raw ds_w8_ld64(const uint16_t* kk, int c) {
    DsW8Raw r;
    r.c0 = ds_ldg16(kk, c / 2);
    r.c1 = ds_ldg16(kk, c / 2 + 1);
    r.c2 = ds_ldg16(kk, c / 2 + 2);
    r.c3 = ds_ldg16(kk, c / 2 + 3);
    r.sc = ((__attribute__((address_space(1))) const uint16_t*)kk)[kDsAttnD / 2 + c / 8];
    return r;
}
/* ds_dec_dot_nv's form over a packed window key's 64 columns (ds_w8_ld64): each 8-column pair of code words
 * decoded right before its fmas, behind the fence of the previous word's sums. */
template <int HS, bool QS>
__device__ __forceinline__ void ds_dec_dot_w8(float (&acc)[HS], const DsW8Raw& r, const float* qp,
                                              const uint32_t* qw, const int (&ho)[HS]) {
    const uint32_t w16[16] = { r.c0.x, r.c0.y, r.c0.z, r.c0.w, r.c1.x, r.c1.y, r.c1.z, r.c1.w,
                               r.c2.x, r.c2.y, r.c2.z, r.c2.w, r.c3.x, r.c3.y, r.c3.z, r.c3.w };
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t f[4] = { w16[2 * i], w16[2 * i + 1], (r.sc >> (8 * (i / 4))) & 0xffu, 0u };
        const int z = ds_dec_step<HS>(acc, f);
        const float sf = ds_w8_sf(f[2]);
        float kf[8];                                     /* the 8 values as f32: the bf16's own value */
        ds_w8_two<false>(f[0], sf, kf[0], kf[1]);
        ds_w8_two<true>(f[0], sf, kf[2], kf[3]);
        ds_w8_two<false>(f[1], sf, kf[4], kf[5]);
        ds_w8_two<true>(f[1], sf, kf[6], kf[7]);
        if constexpr (QS) {
            const uint32_t* qi = qw + __builtin_amdgcn_readfirstlane(z) + i * 4;
#pragma unroll
            for (int h = 0; h < HS; ++h) {
                const ds_cq qh = (ds_cq)(qi + ho[h]);
                const uint32_t qq[4] = { qh[0], qh[1], qh[2], qh[3] };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[h] = __builtin_fmaf(bf16w_lo(qq[e]), kf[2 * e], acc[h]);
                    acc[h] = __builtin_fmaf(bf16w_hi(qq[e]), kf[2 * e + 1], acc[h]);
                }
            }
        } else {
            const float* qi = qp + (HS == 1 ? 0 : z) + i * 8;
#pragma unroll
            for (int h = 0; h < HS; ++h) {
                const float4 qa = *(const float4*)(qi + h * kDsAttnD);
                const float4 qb = *(const float4*)(qi + h * kDsAttnD + 4);
                const float qv[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[h] = __builtin_fmaf(qv[2 * e], kf[2 * e], acc[h]);
                    acc[h] = __builtin_fmaf(qv[2 * e + 1], kf[2 * e + 1], acc[h]);
                }
            }
        }
    }
}
/* ds_dec_pvld_nv's d16 form for packed window keys (DPT 2, dcol even): the code pair (u16 at byte cb = dcol)
 * in the low half, the scale byte (sb = 512 + dcol / 32) in the high half, of N of the 32 keys. */
template <int N>
__device__ __forceinline__ void ds_dec_pvld_w8(uint32_t (&kv)[N], const uint16_t* lp, uint32_t cb, uint32_t sb, int b0) {
    const unsigned long long v = (unsigned long long)lp;
    const int lo = (int)(uint32_t)v, hi = (int)(uint32_t)(v >> 32);
#pragma unroll
    for (int u = 0; u < N; ++u) {
        const unsigned long long pu = ((unsigned long long)(uint32_t)__builtin_amdgcn_readlane(hi, b0 + u) << 32) |
                                      (uint32_t)__builtin_amdgcn_readlane(lo, b0 + u);
        const __attribute__((address_space(1))) unsigned char* b =
            (const __attribute__((address_space(1))) unsigned char*)pu;
        ds_u16x2 h;
        h.x = *(const __attribute__((address_space(1))) unsigned short*)(b + cb);
        h.y = (unsigned short)b[sb];
        kv[u] = __builtin_bit_cast(uint32_t, h);
    }
}
/* ds_dec_pv4 over four packed window keys (kw: code pair | scale byte << 16): the same products and sums. */
template <int HPT, int DPT>
__device__ __forceinline__ void ds_dec_pv4_w8(float (&acc)[HPT][DPT], float (&den)[HPT], const uint32_t (&kw)[4],
                                              const float* ph, int nkq, int k0, bool dw) {
    static_assert(DPT == 2, "a code pair is a column pair");
    float kf[4][DPT];
#pragma unroll
    for (int u = 0; u < 4; ++u) ds_w8_two<false>(kw[u], ds_w8_sf(kw[u] >> 16), kf[u][0], kf[u][1]);
#pragma unroll
    for (int j = 0; j < HPT; ++j) {
        const float4 pv = *(const float4*)(ph + (long)j * nkq + k0);
        const float pk[4] = { pv.x, pv.y, pv.z, pv.w };
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int d = 0; d < DPT; ++d) {
                const float prod = pk[u] * kf[u][d];
                acc[j][d] = acc[j][d] + prod;
            }
        }
        if (dw) {
#pragma unroll
            for (int u = 0; u < 4; ++u) den[j] = den[j] + pk[u];
        }
    }
}
template <int HPT, int DPT, int N>
__device__ __forceinline__ void ds_dec_pvsum_w8(float (&acc)[HPT][DPT], float (&den)[HPT], const uint32_t (&kv)[N],
                                                const float* ph, int nkq, int k0, bool dw) {
#pragma unroll
    for (int u0 = 0; u0 < N; u0 += 4) {
        const uint32_t kw[4] = { kv[u0], kv[u0 + 1], kv[u0 + 2], kv[u0 + 3] };
        ds_dec_pv4_w8<HPT, DPT>(acc, den, kw, ph, nkq, k0 + u0, dw);
    }
}

/* attn_sparse_sink_rope_roundtrip's epilogue on one thread's column pair (c0 = dcol, c0 + 1) of a head:
 * rope_rows_roundtrip's work (rope_rt_kernel, the separate launch) on the pair of bf16 (lo, hi) the plain
 * kernel stores there, with r4d_ds41_qrt.h's rules:
 *   - the rope: when the pair is rotated (off <= c0 < off + 2 half, c0 - off even, a gptj pair inside the
 *     thread) and the row's position is in the table, rope_rows' expressions on the stored values,
 *     a' = bf16(a c - b s), b' = bf16(a s + b c), c = cs[p][i], s = sign cs[p][half + i], i = (c0 - off) / 2;
 *   - the round trip: the block's amax over its 32 columns, which are this lane's two and those of the 15
 *     other lanes of its half-wave (columns 2 cg, cg = tid % 256, so lanes 0-15 and 16-31 each hold one
 *     32-aligned block), every |v| a NaN-free non-negative float, so fmaxf of the lane's pair then the
 *     16-lane butterfly is the same maximum as quant_group_kernel's 32-lane butterfly; then block_scale and
 *     roundtrip of each value, rounded to bf16.
 * Every lane of the wave calls it (the callers' branches are wave-uniform). */
__device__ __forceinline__ void ds_ort_pair(uint32_t& lo, uint32_t& hi, bool rot, float c, float sn, int fmt,
                                            int sc) {
    namespace q = r4d_ds41q;
    float v0 = q::ds_bf((uint16_t)lo), v1 = q::ds_bf((uint16_t)hi);
    if (rot) {
        const float va = v0, vb = v1;
        v0 = q::ds_bf(q::ds_bf16(va * c - vb * sn));
        v1 = q::ds_bf(q::ds_bf16(va * sn + vb * c));
    }
    const float amax = r4d_xor_max<16>(fmaxf(q::ds_amax_term(v0), q::ds_amax_term(v1)));
    const float bs = q::block_scale(amax, fmt, sc);
    lo = q::ds_bf16(q::roundtrip(v0, bs, fmt));
    hi = q::ds_bf16(q::roundtrip(v1, bs, fmt));
}

/* ORT (attn_sparse_sink_rope_roundtrip): the epilogue also runs ds_ort_pair on every stored pair, so the
 * output is the bytes attn_sparse_sink + rope_rows_roundtrip leave; everything before it is the same code. */
/* W8 (window_format fp8_e4m3, lever KVWIN): the window keys are packed (kDsW8Bytes): their key blocks [0, nwb)
 * scored by ds_dec_dot_w8, their PV by ds_dec_pv4_w8 (direct: ds_dec_pvld_w8; tiled: the raw slot through the
 * LDS tile, decoded where it is read) -- the f32 values of the bf16 keys, the same chains. */
template <int HG, int NT, int DPT, int P, bool PVD, bool NV, bool ORT = false, bool W8 = false>
__global__ __launch_bounds__(NT) void ds41_attn_dec_kernel(DsAttnArgsT<ORT> a) { R4D_IKA_ENTRY();
    static_assert(!NV || DPT == 2, "the packed latent's PV reads a column pair from one code byte");
    static_assert(!W8 || DPT == 2, "a packed window key's PV reads a column pair from one code pair");
    static_assert(!ORT || DPT == 2, "the fused round trip takes a column pair a thread");
    constexpr int D = kDsAttnD, NW = NT / 32, NCG = D / DPT, TK = NT / 64;
    constexpr int NHP = (NT / NCG) < HG ? (NT / NCG) : HG;   /* head parts in PV */
    constexpr int HPT = HG / NHP;                           /* heads a PV thread */
    constexpr int HS = HG < 4 ? HG : 4, NSG = HG / HS;      /* heads a score task, tasks a key block */
    constexpr bool QS = HS == 4;                            /* q by scalar loads in the scores */
    static_assert(HG % HS == 0, "head subgroups");
    static_assert(NT % 64 == 0 && 32 % TK == 0 && TK % 4 == 0 && NT >= NCG && HG % NHP == 0 &&
                  (DPT == 1 || DPT == 2) && P >= 1, "layout");
    const int nkq = (a.nk + 31) / 32 * 32, nkb = nkq / 32, ntl = nkq / TK;
    constexpr bool NVT = ds_dec_nvt(HG, NT, DPT, PVD, NV);   /* the packed PV by LDS tables */
    const DsDecLds L = ds_dec_lds(nkq, HG, PVD ? 0 : NT, NVT);
    const uint16_t** kp = (const uint16_t**)(r4d_ds41_sparse_dyn + L.kp);
    float* sp = (float*)(r4d_ds41_sparse_dyn + L.sp);
    float* sq = (float*)(r4d_ds41_sparse_dyn + L.sq);
    float* bmax = (float*)(r4d_ds41_sparse_dyn + L.bmax);
    float* smx = (float*)(r4d_ds41_sparse_dyn + L.smx);
    float* sden = (float*)(r4d_ds41_sparse_dyn + L.sden);
    unsigned long long* tab = (unsigned long long*)(r4d_ds41_sparse_dyn + L.tab);
    unsigned char* tiles = r4d_ds41_sparse_dyn + L.u;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const int hg0 = blockIdx.x * HG;
    const int hmax = min(HG, a.H - hg0);
    const long m = blockIdx.y;
    const uint16_t* zero = kDsZeroKey;

    /* ---- the row's keys, in libref's order: the window, then the selections */
    {
        const int s = ds_seq_of_row(a.cu, a.cs, a.S, m);
        const long p = a.pos[m * a.ps];
        long lr = (long)a.cu[(long)(s + 1) * a.cs] - 1;
        lr = lr < 0 ? 0 : (lr >= a.M ? a.M - 1 : lr);
        const long last = a.pos[lr * a.ps];
        const long first = last + 1 - (long)a.wused[(long)s * a.wus];
        for (int k = tid; k < nkq; k += NT) {
            const uint16_t* ptr = zero;
            if (k < a.win) {
                const long j = p - a.win + 1 + k, r = j - first;
                if (j >= 0 && r >= 0 && r / a.bs < a.nwbt) {
                    const long blk = a.wbt[(long)s * a.wbtr + (r / a.bs) * a.wbtc];
                    if (blk >= 0 && blk < a.nwblk) ptr = a.wc + (blk * a.bs + r % a.bs) * (long)(W8 ? kDsW8Slot : D);
                }
            } else if (k < a.nk) {
                const long c = a.sel[m * a.selr + (long)(k - a.win) * a.selc];
                if (c >= 0 && (c * a.ratio) / a.cbs < a.ncbt) {
                    const long blk = a.cbt[(long)s * a.cbtr + ((c * a.ratio) / a.cbs) * a.cbtc];
                    if (blk >= 0 && blk < a.ncblk)
                        ptr = a.cg ? a.cg + (m * a.cgr + (long)(k - a.win) * D) : ds_centry(a, blk, c);
                }
            }
            kp[k] = ptr;
        }
        const uint32_t* qrow = (const uint32_t*)(a.q + m * a.qr) + (long)hg0 * (D / 2);
        for (int i = tid; i < (QS ? 0 : HG * (D / 2)); i += NT) {
            const int h = i / (D / 2), c = i % (D / 2);
            const uint32_t w = qrow[(long)(h < hmax ? h : 0) * (D / 2) + c];
            *(float2*)(sq + h * D + 2 * c) = make_float2(bf16w_lo(w), bf16w_hi(w));
        }
        if (tid < 32) tab[tid] = kDsExp2fTab[tid];
        if (tid < hmax) sden[tid] = a.sink[(long)(hg0 + tid) * a.sks];   /* the sinks, until the den */
        if constexpr (NVT) {   /* the packed direct PV's decode tables */
            for (int c = tid; c < 256; c += NT) {
                ((uint2*)(r4d_ds41_sparse_dyn + L.nvt))[c] = ds_nv4_tab((uint32_t)c);
                ((float*)(r4d_ds41_sparse_dyn + L.nvt + 256 * 8))[c] = ds_e4m3_half((uint32_t)c);
            }
        }
    }
    lds_barrier();

    /* ---- scores: a lane a key, every dot in d order. A wave task is (32 keys, HS heads); the
     * NSG tasks of a key block go to neighbouring waves, so the block's second read hits L0.
     * Four heads read q by scalar loads (QS; LDS-bound otherwise), fewer from LDS. */
    /* Key blocks [0, nwb) are plain bf16; with a packed latent (a.cnv, the window a multiple of 32)
     * blocks [nwb, nkb) are the packed compressed entries, scored by the same task with packed
     * loads unpacked to the same 16-byte bf16 words right before the dot: two loops, no branch
     * around a load in either. */
    /* W8: blocks [0, nwb) are the packed window keys (all of them without selections, nk == win) and the
     * selections' blocks after them plain or (NV) packed. */
    const int nwb = (NV || W8) ? (a.nk > a.win ? a.win / 32 : nkb) : nkb;
    auto score_task = [&](int t, auto packed) {
        constexpr int PK = decltype(packed)::value;      /* 0 plain, 1 packed latent (NV), 2 packed window (W8) */
        const int kb = t / NSG, g = t % NSG;
        const int k = kb * 32 + lane;
        const uint16_t* kk = kp[k];
        const bool have = kk != zero;
        const float* qg = sq + g * HS * D;
        float acc[HS];
#pragma unroll
        for (int h = 0; h < HS; ++h) acc[h] = 0.0f;
        const uint32_t* qw = (const uint32_t*)(a.q + m * a.qr) + (long)hg0 * (D / 2);
        int ho[HS];
#pragma unroll
        for (int h = 0; h < HS; ++h) ho[h] = (g * HS + h < hmax ? g * HS + h : 0) * (D / 2);
        [[maybe_unused]] uint4 ra[8], rb[8];
        [[maybe_unused]] DsNv4Raw pa, pb;
        [[maybe_unused]] DsW8Raw wa, wb;
        if constexpr (PK == 1) pa = ds_nv4_ld64(kk, 0);
        else if constexpr (PK == 2) wa = ds_w8_ld64(kk, 0);
        else {
#pragma unroll
            for (int i = 0; i < 8; ++i) ra[i] = ds_ldg16(kk, i);
        }
        /* No branch around a load (the wait counts would fall back to 0): the last pass reloads
         * its own first half, unused. */
#pragma unroll 1
        for (int c = 0; c < D / 8; c += 16) {
            if constexpr (PK == 1) {
                /* packed: each word unpacked right before its fmas (ds_dec_dot_nv) */
                const int cn = c + 16 < D / 8 ? c + 16 : c;
                pb = ds_nv4_ld64(kk, c + 8);
                ds_dec_dot_nv<HS, QS>(acc, pa, qg + c * 8, qw + c * 4, ho);
                pa = ds_nv4_ld64(kk, cn);
                ds_dec_dot_nv<HS, QS>(acc, pb, qg + (c + 8) * 8, qw + (c + 8) * 4, ho);
            } else if constexpr (PK == 2) {
                /* a packed window key: each code word pair decoded right before its fmas (ds_dec_dot_w8) */
                const int cn = c + 16 < D / 8 ? c + 16 : c;
                wb = ds_w8_ld64(kk, c + 8);
                ds_dec_dot_w8<HS, QS>(acc, wa, qg + c * 8, qw + c * 4, ho);
                wa = ds_w8_ld64(kk, cn);
                ds_dec_dot_w8<HS, QS>(acc, wb, qg + (c + 8) * 8, qw + (c + 8) * 4, ho);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) rb[i] = ds_ldg16(kk, c + 8 + i);
                if constexpr (QS) ds_dec_dot_s<HS>(acc, ra, qw + c * 4, ho);
                else ds_dec_dot<HS>(acc, ra, qg + c * 8);
                const int cn = c + 16 < D / 8 ? c + 16 : c;
#pragma unroll
                for (int i = 0; i < 8; ++i) ra[i] = ds_ldg16(kk, cn + i);
                if constexpr (QS) ds_dec_dot_s<HS>(acc, rb, qw + (c + 8) * 4, ho);
                else ds_dec_dot<HS>(acc, rb, qg + (c + 8) * 8);
            }
        }
#pragma unroll
        for (int h = 0; h < HS; ++h) {
            const int hh = g * HS + h;
            const float v = have ? acc[h] * a.scale : -kDsInf;
            sp[(long)hh * nkq + k] = v;
            const float t2 = r4d_wave_max(-1e30f < v ? v : -1e30f);
            if (lane == 0) bmax[hh * nkb + kb] = t2;
        }
    };
    {
        int t = wave;
        if constexpr (W8)
            for (; t < nwb * NSG; t += NW) score_task(t, std::integral_constant<int, 2>{});
        else
            for (; t < nwb * NSG; t += NW) score_task(t, std::integral_constant<int, 0>{});
        if constexpr (NV)
            for (; t < nkb * NSG; t += NW) score_task(t, std::integral_constant<int, 1>{});
        else if constexpr (W8)
            for (; t < nkb * NSG; t += NW) score_task(t, std::integral_constant<int, 0>{});
    }

    /* PV through LDS tiles: the first tiles' loads go out now, under the softmax. A thread carries
     * one 16-byte piece (key lk of the tile, piece lc) of each of P tiles. No load sits under a
     * branch (the wait counts would fall back to 0): past the last tile they read the zero row. */
    const int lk = tid >> 6, lc = tid & 63;
    uint4 rg[PVD ? 1 : P];
    /* NV: a tile of packed keys (tile t * TK >= win) carries its piece as the code word (byte 4 lc)
     * and the scale byte (256 + lc / 2), unpacked when it goes to LDS; every load reads either the
     * key or the zero row, so none sits under a branch. */
    [[maybe_unused]] uint32_t rw[NV && !PVD ? P : 1], rs[NV && !PVD ? P : 1];
    [[maybe_unused]] const int ptl = NV ? a.win / TK : ntl;   /* tiles [0, ptl) plain */
    /* W8: tiles [0, wtl) hold packed window keys, carried raw (the slot's 33 pieces; the rest of the row reads
     * the zero row) and decoded where PV reads them */
    [[maybe_unused]] const int wtl = W8 ? (a.nk > a.win ? a.win / TK : ntl) : 0;
    auto ldp = [&](int s, int tt, const uint16_t* pp) {      /* tile tt's piece into ring slot s */
        [[maybe_unused]] const uint16_t* gp = pp;
        if constexpr (W8) gp = (tt < wtl && lc >= kDsW8Pieces) ? zero : pp;
        if constexpr (NV) {
            const bool pk = tt >= ptl;
            rg[s] = ds_ldg16(pk ? zero : gp, lc);
            const __attribute__((address_space(1))) const unsigned char* b =
                (const __attribute__((address_space(1))) unsigned char*)(pk ? pp : zero);
            rw[s] = *(const __attribute__((address_space(1))) uint32_t*)(b + 4 * lc);
            rs[s] = b[kDsAttnD / 2 + lc / 2];
        } else if constexpr (W8) {
            rg[s] = ds_ldg16(gp, lc);
        } else {
            (void)tt;
            rg[s] = ds_ldg16(pp, lc);
        }
    };
    auto piece = [&](int s, int tt) -> uint4 {              /* ring slot s (tile tt) as 16 bf16 bytes */
        if constexpr (NV) return tt >= ptl ? ds_nv4_unpack8_fast(rw[s], ds_e4m3_half(rs[s])) : rg[s];
        else { (void)tt; return rg[s]; }
    };
    if constexpr (!PVD) {
#pragma unroll
        for (int s = 0; s < P; ++s) {
            const uint16_t* pp = kp[min(s, ntl - 1) * TK + lk];
            ldp(s, s, s < ntl ? pp : zero);
        }
    }
    lds_barrier();

    /* ---- per head: the max, then p in place (0 for no key) */
#pragma unroll 1
    for (int h = 0; h < HG; ++h) {
        float t = -1e30f;
        for (int j = lane; j < nkb; j += 32) t = fmaxf(t, bmax[h * nkb + j]);
        const float mx = r4d_wave_max(t);
        if (tid == 0) smx[h] = mx;
        float* sh = sp + (long)h * nkq;
        for (int k = tid; k < nkq; k += NT) sh[k] = kp[k] != zero ? ds_expf_tab(sh[k] - mx, tab) : 0.0f;
    }
    lds_barrier();                                       /* sq and bmax are dead: tiles may land */

    /* ---- sum p k and sum p, key by key in libref's order */
    const int cg = tid % NCG, hp = tid / NCG;
    const int dcol = cg * DPT;
    float acc[HPT][DPT], den[HPT];
#pragma unroll
    for (int j = 0; j < HPT; ++j) {
        den[j] = 0.0f;
#pragma unroll
        for (int d = 0; d < DPT; ++d) acc[j][d] = 0.0f;
    }
    const bool pvt = hp < NHP;                           /* wave-uniform: NCG is a multiple of 32 */
    const bool dw = cg < 32;
    const float* ph = sp + (long)(pvt ? hp * HPT : 0) * nkq;
    if constexpr (PVD) {
        /* Straight from global: a wave walks 32-key blocks, lane L holding block key L's pointer
         * (handed to the whole wave by readlane), one block's loads in flight while the previous
         * block is summed. Past the last block the loads read the zero row. The plain blocks
         * [0, nwb) walk so; the packed ones (a.cnv) after them in 16-key slots (below). */
        if (pvt) {
            auto walk = [&](int kb0, int kb1) {
                if (kb0 >= kb1) return;
                uint32_t kv[2][32];
                const uint16_t* lp = kp[kb0 * 32 + lane];
                ds_dec_pvld<DPT>(kv[0], lp, dcol);
#pragma unroll 1
                for (int kb = kb0; kb < kb1; kb += 2) {
                    lp = kb + 1 < kb1 ? kp[(kb + 1) * 32 + lane] : zero;
                    ds_dec_pvld<DPT>(kv[1], lp, dcol);
                    ds_dec_pvsum<HPT, DPT>(acc, den, kv[0], ph, nkq, kb * 32, dw);
                    lp = kb + 2 < kb1 ? kp[(kb + 2) * 32 + lane] : zero;
                    ds_dec_pvld<DPT>(kv[0], lp, dcol);
                    if (kb + 1 < kb1) ds_dec_pvsum<HPT, DPT>(acc, den, kv[1], ph, nkq, (kb + 1) * 32, dw);
                }
            };
            /* W8: the packed window blocks [0, nwb), a block (32 keys, one register a key: ds_dec_pvld_w8) a step,
             * the next block's loads behind the fence of this one's sums, as the packed latent's walk below;
             * then, without the packed latent, the plain selection blocks [nwb, nkb). */
            if constexpr (W8) {
                if (nwb > 0) {
                    const uint32_t cb = (uint32_t)dcol, sb = (uint32_t)(kDsAttnD + dcol / 32);
                    uint32_t kv[2][32];
                    const uint16_t* lp = kp[lane];
                    ds_dec_pvld_w8<32>(kv[0], lp, cb, sb, 0);
#pragma unroll 1
                    for (int kb = 0; kb < nwb; kb += 2) {
                        lp = kb + 1 < nwb ? kp[(kb + 1) * 32 + lane] : zero;
                        lp = ds_dec_pfence<HPT, DPT>(lp, acc);
                        ds_dec_pvld_w8<32>(kv[1], lp, cb, sb, 0);
                        ds_dec_pvsum_w8<HPT, DPT, 32>(acc, den, kv[0], ph, nkq, kb * 32, dw);
                        lp = kb + 2 < nwb ? kp[(kb + 2) * 32 + lane] : zero;
                        lp = ds_dec_pfence<HPT, DPT>(lp, acc);
                        ds_dec_pvld_w8<32>(kv[0], lp, cb, sb, 0);
                        if (kb + 1 < nwb) ds_dec_pvsum_w8<HPT, DPT, 32>(acc, den, kv[1], ph, nkq, (kb + 1) * 32, dw);
                    }
                }
                if constexpr (!NV) walk(nwb, nkb);
            } else {
                walk(0, nwb);
            }
            /* The packed blocks [nwb, nkb), a block (32 keys, one register a key: ds_dec_pvld_nv) a
             * step: the next block's loads go out while this one is summed, in key order, as the
             * plain walk above; past the last block the loads read the zero row (no load under a
             * branch). The next loads sit behind the fence of the previous block's sums. */
            if constexpr (NV) {
                if (nwb < nkb) {
                    const uint32_t cb = (uint32_t)dcol / 2u, sb = (uint32_t)(kDsAttnD / 2 + dcol / 16);
                    [[maybe_unused]] const uint2* tc = (const uint2*)(r4d_ds41_sparse_dyn + L.nvt);
                    [[maybe_unused]] const float* ts = (const float*)(r4d_ds41_sparse_dyn + L.nvt + 256 * 8);
                    uint32_t kv[2][32];
                    const uint16_t* lp = kp[nwb * 32 + lane];
                    ds_dec_pvld_nv<32>(kv[0], lp, cb, sb, 0);
#pragma unroll 1
                    for (int kb = nwb; kb < nkb; kb += 2) {
                        lp = kb + 1 < nkb ? kp[(kb + 1) * 32 + lane] : zero;
                        lp = ds_dec_pfence<HPT, DPT>(lp, acc);
                        ds_dec_pvld_nv<32>(kv[1], lp, cb, sb, 0);
                        if constexpr (NVT) ds_dec_pvsum_nvt<HPT, DPT, 32>(acc, den, kv[0], ph, nkq, kb * 32, dw, tc, ts);
                        else ds_dec_pvsum_nv<HPT, DPT, 32>(acc, den, kv[0], ph, nkq, kb * 32, dw);
                        lp = kb + 2 < nkb ? kp[(kb + 2) * 32 + lane] : zero;
                        lp = ds_dec_pfence<HPT, DPT>(lp, acc);
                        ds_dec_pvld_nv<32>(kv[0], lp, cb, sb, 0);
                        if (kb + 1 < nkb) {
                            if constexpr (NVT) ds_dec_pvsum_nvt<HPT, DPT, 32>(acc, den, kv[1], ph, nkq, (kb + 1) * 32, dw, tc, ts);
                            else ds_dec_pvsum_nv<HPT, DPT, 32>(acc, den, kv[1], ph, nkq, (kb + 1) * 32, dw);
                        }
                    }
                }
            }
        }
    } else {
        *(uint4*)(tiles + lk * (D * 2) + lc * 16) = piece(0, 0);
        {
            const uint16_t* pp = kp[min(P, ntl - 1) * TK + lk];
            ldp(0, P, P < ntl ? pp : zero);
        }
        lds_barrier();
#pragma unroll 1
        for (int t0 = 0; t0 < ntl; t0 += P) {
#pragma unroll
            for (int s = 0; s < P; ++s) {
                const int t = t0 + s;
                /* the pointer of the ring's next load first, off the tail of the step */
                const uint16_t* pp = kp[min(t + 1 + P, ntl - 1) * TK + lk];
                if (W8 && pvt && t < wtl) {   /* a tile of packed window keys: the raw slots */
                    const unsigned char* tw = tiles + (t & 1) * (TK * D * 2);
#pragma unroll
                    for (int u0 = 0; u0 < TK; u0 += 4) {
                        uint32_t kw[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const unsigned char* kr = tw + (u0 + u) * (D * 2);
                            kw[u] = (uint32_t)*(const uint16_t*)(kr + dcol) | ((uint32_t)kr[D + dcol / 32] << 16);
                        }
                        if constexpr (W8) ds_dec_pv4_w8<HPT, DPT>(acc, den, kw, ph, nkq, t * TK + u0, dw);
                    }
                } else if (pvt && t < ntl) {
                    const unsigned char* tb = tiles + (t & 1) * (TK * D * 2) + dcol * 2;
#pragma unroll
                    for (int u0 = 0; u0 < TK; u0 += 4) {
                        uint32_t kw[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            if constexpr (DPT == 2) kw[u] = *(const uint32_t*)(tb + (u0 + u) * (D * 2));
                            else kw[u] = *(const uint16_t*)(tb + (u0 + u) * (D * 2));
                        }
                        ds_dec_pv4<HPT, DPT>(acc, den, kw, ph, nkq, t * TK + u0, dw);
                    }
                }
                /* tile t+1 into the other buffer (read last before the previous barrier) */
                const int sn = (s + 1) % P;
                *(uint4*)(tiles + ((t + 1) & 1) * (TK * D * 2) + lk * (D * 2) + lc * 16) = piece(sn, t + 1);
                ldp(sn, t + 1 + P, t + 1 + P < ntl ? pp : zero);
                lds_barrier();
            }
        }
    }
    if (pvt && cg == 0) {
#pragma unroll
        for (int j = 0; j < HPT; ++j) {
            const int h = hp * HPT + j;
            if (h < hmax) sden[h] = den[j] + ds_expf_tab(sden[h] - smx[h], tab);
        }
    }
    lds_barrier();
    if (pvt) {
        uint16_t* orow = a.out + m * a.outr + (long)hg0 * D + dcol;
        [[maybe_unused]] bool orot = false;
        [[maybe_unused]] float oc = 0.0f, osn = 0.0f;
        if constexpr (ORT) {   /* rope_rt_kernel's pair test and angles, for this thread's pair */
            const long p = a.o.rpos[m * a.o.rps];   /* track R: the rope's row (the positions unless rope_rows) */
            const int d0 = dcol - a.o.off;
            orot = d0 >= 0 && d0 < 2 * a.o.half && p >= 0 && p < a.o.tab_rows;
            if (orot) {
                const int i = d0 >> 1;
                oc = a.o.cs[p * a.o.cp + (long)i * a.o.cst];
                osn = a.o.sign * a.o.cs[p * a.o.cp + (long)(a.o.half + i) * a.o.cst];
            }
        }
#pragma unroll
        for (int j = 0; j < HPT; ++j) {
            const int h = hp * HPT + j;
            if (h >= hmax) break;
            const float dn = sden[h];
            if constexpr (DPT == 2) {
                [[maybe_unused]] uint32_t lo = ds_bf16_bits(acc[j][0] / dn), hi = ds_bf16_bits(acc[j][DPT - 1] / dn);
                if constexpr (ORT) ds_ort_pair(lo, hi, orot, oc, osn, a.o.fmt, a.o.sc);
                *(uint32_t*)(orow + (long)h * D) = lo | (hi << 16);
            } else {
                orow[(long)h * D] = (uint16_t)ds_bf16_bits(acc[j][0] / dn);
            }
        }
    }
}

/* ================================================================== lever NVG: the packed latent's selections, unpacked
 * RADIANCE_DS41_NVGATHER=<rows> (10.11.2026; unset or 0: off, today's launches): a decode-band pass of at most <rows> rows
 * over the packed latent (latent_format nvfp4) first unpacks each row's valid selections to bf16 in the launch's scratch
 * (this kernel, one launch), then runs the plain decode kernel (cnv 0) over them (DsAttnArgs::cg). Every head of a row
 * reads the same entries, so the unpack happens once a (row, selection) instead of once a (head workgroup, key, column)
 * in the packed kernel's scores and again in its PV, and the attention runs the bf16 path's loads and arithmetic.
 * Exact: ds_nv4_unpack8_fast gives the stored bf16 bits (the tiled-PV form's piece() unpacks with it; tests/r4d_emu
 * test_ds41attn holds the packed forms to the bf16 cache's output), and the plain kernel over those bits is the bf16
 * latent's kernel, which the packed kernel matches bit for bit. A selection is valid exactly where the decode kernel's
 * key setup finds an entry (the same checks), so the same keys are present; an invalid one is not written (the
 * kernel reads the zero row for it, as before). Grid (ceil(topk / 8), M), 256 threads: a wave an entry, lane L the 16
 * values of its block L (8 code bytes at 8 L, scale byte 256 + L) -> 32 bytes at 16 L of the entry's bf16 row. */
/* Lever TDD (DRAFTER track round 38; RADIANCE_DS41_TDD=1 at load, latent_gather's form when its map exists): `map` non-null =
 * the rows of one sequence share their gathered entries. Row m's valid selection j that its sequence's FIRST row m0 also
 * selects (sel rows are ascending entry indices, -1 after: index_topk's output) is not written again: map[m T + j] =
 * (m0 << 16) | j' (m0's slot j' holds the same entry's bytes); every other valid selection is written at its own slot as
 * before, map = (m << 16) | j. Rows of a sequence at consecutive positions select (nearly) the same entries -- all of them
 * while the context has <= topk compressed entries -- so the gathered bytes written and read fall ~B-fold for B rows. */
__global__ __launch_bounds__(256) void ds41_latent_gather_nv4_kernel(DsAttnArgs a, uint16_t* out, long rs,
                                                                    int* __restrict__ map = nullptr) { R4D_IKA_ENTRY();
    const long m = blockIdx.y;
    const int j = (int)blockIdx.x * 8 + (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31u);
    const int T = a.nk - a.win;
    if (j >= T) return;
    const int s = ds_seq_of_row(a.cu, a.cs, a.S, m);
    const long c = a.sel[m * a.selr + (long)j * a.selc];
    if (c < 0 || (c * a.ratio) / a.cbs >= a.ncbt) return;
    if (map) {
        const long m0 = a.cu[(long)s * a.cs];
        long src = m, sj = j;
        if (m0 != m) {   /* c in m0's ascending list: slots j - 16 .. j + 15 in one probe (lane L slot j - 16 + L), else a binary
                          * search (-1 = past the end) */
            const int* r0 = a.sel + m0 * a.selr;
            const int pj = j - 16 + lane;
            const uint32_t hit = (uint32_t)__builtin_amdgcn_ballot_w32(pj >= 0 && pj < T && (long)r0[(long)pj * a.selc] == c);
            if (hit) { src = m0; sj = j - 16 + __builtin_ctz(hit); }
            else {
                int lo = 0, hi = T;
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    const long v = r0[(long)mid * a.selc];
                    if (v < 0 || v > c) hi = mid;
                    else if (v < c) lo = mid + 1;
                    else { src = m0; sj = mid; break; }
                }
            }
        }
        if (lane == 0) map[m * T + j] = (int)((src << 16) | sj);
        if (src != m) return;
    }
    const long blk = a.cbt[(long)s * a.cbtr + ((c * a.ratio) / a.cbs) * a.cbtc];
    if (blk < 0 || blk >= a.ncblk) return;
    const unsigned char* e = (const unsigned char*)ds_centry(a, blk, c);
    const uint2 w = *(const uint2*)(e + 8 * lane);
    const float sh = ds_e4m3_half(e[kDsAttnD / 2 + lane]);
    uint4* o = (uint4*)(out + m * rs + (long)j * kDsAttnD + 16 * lane);
    o[0] = ds_nv4_unpack8_fast(w.x, sh);
    o[1] = ds_nv4_unpack8_fast(w.y, sh);
}

/* ================================================================== lever DKV-U: latent_unpack
 * RADIANCE_DS41_LATUNPACK (14.11.2026): a prefill pass's compressed entries, unpacked once a kv source (the attentions
 * of the 6-20 layers that read that cache take them) instead of once a (row, selection, layer) inside the WMMA form.
 * Every workgroup lays the plan (ds_lu_span over the pass's sequences) into LDS, then a wave an entry of the plan, grid
 * stride: entry c of sequence s (row off_s + (c - lo_s)) by NVG's gather expressions -- lane L block L: 8 code bytes at
 * 8 L, ds_e4m3_half of scale byte 256 + L, two ds_nv4_unpack8_fast into 32 bytes at 16 L. An entry whose block is
 * unmapped is not written (the attention reads the zero row for it, as over the cache). */
__global__ __launch_bounds__(256) void ds41_latent_unpack_nv4_kernel(DsAttnArgsU a) { R4D_IKA_ENTRY();
    __shared__ long soff[kLuSeqMax + 1];
    __shared__ long slo[kLuSeqMax];
    if (threadIdx.x == 0) {
        long acc = 0;
        for (int s = 0; s < a.S; ++s) {
            const long n = ds_lu_reach(a, s), take = n < a.lucap - acc ? n : a.lucap - acc;
            soff[s] = acc;
            slo[s] = n - take;
            acc += take;
        }
        soff[a.S] = acc;
    }
    __syncthreads();
    const long total = soff[a.S];
    const int wave = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31u);
    for (long e = (long)blockIdx.x * 8 + wave; e < total; e += (long)gridDim.x * 8) {
        int lo = 0, hi = a.S;                        /* the sequence whose rows hold e: soff[s] <= e < soff[s + 1] */
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            if (soff[mid] <= e) lo = mid;
            else hi = mid;
        }
        const long c = slo[lo] + (e - soff[lo]);
        const long blk = a.cbt[(long)lo * a.cbtr + ((c * a.ratio) / a.cbs) * a.cbtc];
        if (blk < 0 || blk >= a.ncblk) continue;
        const unsigned char* src = (const unsigned char*)ds_centry(a, blk, c);
        const uint2 w = *(const uint2*)(src + 8 * lane);
        const float sh = ds_e4m3_half(src[kDsAttnD / 2 + lane]);
        uint4* o = (uint4*)(a.lu + e * (long)kDsAttnD + 16 * lane);
        o[0] = ds_nv4_unpack8_fast(w.x, sh);
        o[1] = ds_nv4_unpack8_fast(w.y, sh);
    }
}

/* ================================================================== attn_sparse_sink on WMMA
 *
 * Passes of more than kWmRows rows (prefill) on v_wmma_f32_16x16x16_bf16. A workgroup is a
 * (16-head tile, row); its four waves own 128 latent columns each and walk the row's keys 16 at
 * a time:
 *   S^T = K Q^T     over the wave's 128 columns: A = 16 keys as stored (8 columns a lane), B = Q^T
 *                   held in registers. The four partials meet in LDS and every wave sums them in
 *                   wave order, so all four hold the same scores: lane L head L%16, keys 8(L/16)+e.
 *   softmax         online: a running max per head (floored at -1e30), p = exp2(s log2e - max) by
 *                   v_exp_f32, the accumulators rescaled when the max moves, den summing f32 p.
 *   O^T += K^T P^T  A = K^T by global_load_tr_b128 (lane L column L%16, keys 8(L/16)+e), B = P^T
 *                   straight from the score layout, P = hi + lo in bf16 (two WMMAs; hi truncated,
 *                   lo = p - hi rounded, so |p - hi - lo| <= 2^-17 p).
 * Not libref's bits: q.k products are exact but sum in WMMA order, the exponential is v_exp_f32
 * and the softmax online; the old kernel stays for the decode band. A key
 * with no entry reads a zero row and scores -inf (0 * NaN from a recycled slot would be NaN). */
typedef __bf16 ds_v8bf __attribute__((ext_vector_type(8)));
typedef float ds_v8f __attribute__((ext_vector_type(8)));
typedef short ds_v8s __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(1))) ds_v8s ds_gv8s;

constexpr int kWmRows = 48;                          /* passes up to this many rows stay scalar */
constexpr int kWmWaves = 4;
constexpr int kWmCols = kDsAttnD / kWmWaves;         /* latent columns a wave */
constexpr int kWmSbufBytes = 2 * kWmWaves * 32 * 8 * 4;

__host__ __device__ constexpr long ds_wm_mask_off(int nkt) { return (long)nkt * 16 * 8; }
__host__ __device__ constexpr long ds_wm_sbuf_off(int nkt) {
    return (ds_wm_mask_off(nkt) + (long)nkt * 4 + 15) / 16 * 16;
}

__device__ __forceinline__ ds_v8f ds_wmma(uint4 a, uint4 b, ds_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(ds_v8bf, a),
                                                             __builtin_bit_cast(ds_v8bf, b), c);
}
/* global_load_tr_b128: lane 8g+e gives the address of 8 consecutive bf16 and lane 8g+i receives
 * value i of lanes 8g..8g+7, in lane order (an 8x8 transpose within each group of eight lanes). */
__device__ __forceinline__ uint4 ds_load_tr(const uint16_t* p) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_global_load_tr_b128_v8i16((ds_gv8s*)p));
}
__device__ __forceinline__ float ds_xor16(float v) {
    const int x = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
}
__device__ __forceinline__ float ds_ex2(float x) { return __builtin_amdgcn_exp2f(x); }
__device__ __forceinline__ uint32_t ds_rne_hi(float f) {        /* bf16 of a finite f, high half */
    const uint32_t u = __float_as_uint(f);
    return (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
}

/* NV (latent_format nvfp4): a 16-key tile at or past the window (win a multiple of 16) holds packed
 * entries. Its K rows (kn) are the 32 code bytes and 4 scale bytes of the lane's 64 columns, unpacked
 * to the same bf16 words; its transposed rows (kt) come through this wave's 4 KiB of LDS (past the
 * score buffers): every lane writes its key's 64 values column-major, [128 columns][16 keys], and
 * reads kt[j] as the 8 keys global_load_tr would hand it, one 16-byte read each. */
constexpr int kWmNvBytes = kWmWaves * kWmCols * 16 * 2;

/* W8 (window_format fp8_e4m3, lever KVWIN): the 16-key tiles below the window (all of them without selections)
 * hold packed window keys, read as the packed latent's are: K rows decoded in registers (ds_w8_unpack64: each
 * value's bf16, the high half of its exact f32), the transposed rows through the same LDS. */
__device__ __forceinline__ uint32_t ds_w8_bf16x2(uint32_t w, bool hi_half, float sf) {
    float x, y;
    if (hi_half) ds_w8_two<true>(w, sf, x, y);
    else ds_w8_two<false>(w, sf, x, y);
    return (__float_as_uint(x) >> 16) | (__float_as_uint(y) & 0xffff0000u);
}
__device__ __forceinline__ void ds_w8_unpack64(const DsW8Raw& r, uint4 (&o)[8]) {
    const uint32_t w16[16] = { r.c0.x, r.c0.y, r.c0.z, r.c0.w, r.c1.x, r.c1.y, r.c1.z, r.c1.w,
                               r.c2.x, r.c2.y, r.c2.z, r.c2.w, r.c3.x, r.c3.y, r.c3.z, r.c3.w };
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float sf = ds_w8_sf((r.sc >> (8 * (i / 4))) & 0xffu);
        o[i] = make_uint4(ds_w8_bf16x2(w16[2 * i], false, sf), ds_w8_bf16x2(w16[2 * i], true, sf),
                          ds_w8_bf16x2(w16[2 * i + 1], false, sf), ds_w8_bf16x2(w16[2 * i + 1], true, sf));
    }
}

/* FU (lever DKV-F): packed tiles decoded by ds_nv4_unpack64_fast (the same words). UX (lever DKV-U, NV only, a
 * DsAttnArgsU): a selection tile whose valid keys the latent_unpack plan all holds reads those rows of a.lu as plain
 * bf16 (the window tiles' loads); bit 16 of the tile's vmask word marks one that does not (packed, as before). The
 * same bf16 values reach the same WMMAs either way, so the same bits. */
/* NL (lever DKV-U, UX only): no transposing LDS (the launch gives none: the plain form's occupancy) -- a packed tile's
 * transposed rows kt are decoded lane by lane straight from the entries' code and scale bytes (each value's v3 decode,
 * the same bf16 bits the LDS transpose hands over); slower a packed tile, for passes the plan holds wholly. */
/* skp (tp8 loop P32, RADIANCE_DS41_ATTN_SKIP=1; 0 = every tile, the program before): the tile loop walks only the 16-key tiles
 * that hold a key (vmask's low 16 bits, workgroup-uniform in LDS). A tile without one adds nothing: its scores are -inf, so the
 * running max stays (alpha = exp2(0) = 1, no rescale), p = 0 (den + 0), and its PV adds 0 x the zero row (+0) to each
 * accumulator -- the same bits, tile skipped or not. A newcomer's pass from position 0 has empty tiles at both ends of most
 * rows: the window's below position 127, the selections past reach = (p + 1) / ratio < topk (index_topk's -1 after its
 * ascending picks). The score buffers alternate by the walked tiles' count, so two walked tiles never share one.
 * skp bit 1 (tp8 loop P32b, RADIANCE_DS41_ATTN_SKIP=2 = the skip + this): the rows LONGEST FIRST -- workgroup y takes row M - 1 - y
 * (and so on by the stride), so a pass's later rows, which hold the most keys (a newcomer's row p walks ~(p + 1) / 16 tiles up
 * to 40), start first and the short ones fill in at the end, instead of the last wave of workgroups being the 40-tile rows.
 * Each row's work and bytes are its own whichever workgroup runs it (no cross-row state: the LDS tables are rebuilt each row
 * after the previous row's closing barrier) -- the same bits.
 * GL (tp8 loop P32b, RADIANCE_DS41_ATTN_SKIP=3, skp bit 2): the same loads and WMMAs in an order the wait counters can follow.
 * Without it (one card's ISA of the served plan_full instance) the K row loads are FLAT (the key pointers come from LDS as
 * generic pointers), so they count on the LDS counter too, and a packed tile's raw row (kr) is loaded into other registers than a
 * plain tile's K row (kn), which merge at a join: the compiler waits for EVERY outstanding load there (s_wait_loadcnt_dscnt 0 right
 * after the next tile's K rows are issued) and again for all eight K^T loads before the score WMMAs -- both loads' latency lands on
 * every tile although the code issues them a stage ahead. GL loads the K rows as global (the same bytes; every key pointer is a
 * global row or kDsZeroKey), unpacks a packed tile's raw row where it loads it (no raw row carried into the next tile: that
 * tile waits for its own loads; a plan_full pass has none) and issues a plain tile's K^T loads after its score WMMAs (which
 * then wait for the older K row loads only; K^T's latency sits under the barrier and the softmax). The same values reach the
 * same WMMAs in the same order: the same bits. */
typedef unsigned int ds_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 ds_gld16(const void* p) {
    const ds_u32x4 v = *(const __attribute__((address_space(1))) ds_u32x4*)p;
    return make_uint4(v.x, v.y, v.z, v.w);
}
/* QO (lever DQR, attn_sparse_sink_dqr, DsAttnArgsQo; bit 0 q's rope, bit 1 the output's rope + round trip): q's forward rope applied to the loaded Q^T words (rope_rows_kernel's
 * expressions on the bf16 pairs it would have stored: a' = bf16(a c - b s), b' = bf16(a s + b c) at the row's qpos; a gptj pair
 * is one lane's column pair), and after the plain epilogue's store, behind a workgroup barrier, rope_rt8_kernel's loop over the
 * workgroup's 16 heads of the row (the inverse rope + round trip on the bf16 values just stored). The same bytes as the chain;
 * nothing else changes (q in memory stays unrotated). */
template <bool LO, bool NV, bool W8 = false, bool FU = false, bool UX = false, bool NL = false, bool GL = false, int QO = 0>
__global__ __launch_bounds__(128) void ds41_attn_sparse_sink_wm_kernel(
    std::conditional_t<UX, DsAttnArgsU, std::conditional_t<(QO != 0), DsAttnArgsQo, DsAttnArgs>> a, float sl2, int skp = 0) { R4D_IKA_ENTRY();
    static_assert(!UX || (NV && !W8), "the unpacked plan reads the packed latent beside a bf16 window");
    static_assert(!NL || UX, "the LDS-free packed tile is the unpacked plan's fallback");
    static_assert(!QO || (!UX && !NV && !W8), "lever DQR: the plain bf16 window form only");
    constexpr int D = kDsAttnD;
    constexpr float kL2e = 1.4426950408889634f;
    const int nkt = (a.nk + 15) >> 4, nkk = nkt * 16;
    const uint16_t** kp = (const uint16_t**)r4d_ds41_sparse_dyn;
    uint32_t* vmask = (uint32_t*)(r4d_ds41_sparse_dyn + ds_wm_mask_off(nkt));
    float4* sbuf = (float4*)(r4d_ds41_sparse_dyn + ds_wm_sbuf_off(nkt));
    const int tid = threadIdx.x, lane = tid & 31, hf = lane >> 4;
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const int hl = blockIdx.x * 16 + (lane & 15);
    const bool hok = hl < a.H;
    const int c0 = wave * kWmCols;
    const int kq = lane & 15;                        /* S^T's A row: key kq of the tile */
    const int ktr = 8 * hf + (lane & 7);             /* K^T's transposing row: key ktr */
    const int dtr = c0 + 8 * ((lane >> 3) & 1);
    for (long my = blockIdx.y; my < a.M; my += gridDim.y) {
        const long m = (skp & 2) ? a.M - 1 - my : my;   /* skp bit 1: the rows longest first */
        /* ---- the row's keys in libref's order (the window, then the selections), a null one
         * pointing at a zero row; a 16-bit mask a tile of which are keys */
        const int s = ds_seq_of_row(a.cu, a.cs, a.S, m);
        const long p = a.pos[m * a.ps];
        long lr = (long)a.cu[(long)(s + 1) * a.cs] - 1;
        lr = lr < 0 ? 0 : (lr >= a.M ? a.M - 1 : lr);
        const long last = a.pos[lr * a.ps];
        const long first = last + 1 - (long)a.wused[(long)s * a.wus];
        [[maybe_unused]] long ulo = 0, uhi = 0, uoff = 0;   /* UX: the plan's entries of s at rows uoff .. of a.lu */
        if constexpr (UX) ds_lu_span(a, a.lucap, s, &ulo, &uhi, &uoff);
        [[maybe_unused]] uint32_t wpk = 0u;                  /* UX: this wave marked a packed tile */
        for (int k0 = 0; k0 < nkk; k0 += 128) {
            const int k = k0 + tid;
            const uint16_t* ptr = nullptr;
            [[maybe_unused]] const uint16_t* uptr = nullptr;   /* UX: the key's unpacked row; null: the plan lacks it */
            if (k < a.win) {
                const long j = p - a.win + 1 + k, r = j - first;
                if (j >= 0 && r >= 0 && r / a.bs < a.nwbt) {
                    const long blk = a.wbt[(long)s * a.wbtr + (r / a.bs) * a.wbtc];
                    if (blk >= 0 && blk < a.nwblk) ptr = a.wc + (blk * a.bs + r % a.bs) * (long)(W8 ? kDsW8Slot : D);
                }
            } else if (k < a.nk) {
                const long c = a.sel[m * a.selr + (long)(k - a.win) * a.selc];
                if (c >= 0 && (c * a.ratio) / a.cbs < a.ncbt) {
                    const long blk = a.cbt[(long)s * a.cbtr + ((c * a.ratio) / a.cbs) * a.cbtc];
                    if (blk >= 0 && blk < a.ncblk) {
                        ptr = ds_centry(a, blk, c);
                        if constexpr (UX)
                            if (c >= ulo && c < uhi) uptr = a.lu + (uoff + c - ulo) * (long)D;
                    }
                }
            }
            /* UX: a tile (a half-wave's 16 keys; the window a multiple of 32, so no tile straddles it) reads the
             * unpacked rows when no valid packed key of it lacks one; bit 0 / 1: tile t0 / t0 + 1 keeps its packed keys */
            [[maybe_unused]] uint32_t pkt = 0u;
            if constexpr (UX) {
                const uint32_t un = (uint32_t)__builtin_amdgcn_ballot_w32(ptr != nullptr && k >= a.win && uptr == nullptr);
                const bool tun = ((lane < 16) ? (un & 0xffffu) : (un >> 16)) != 0u;
                if (uptr && !tun) ptr = uptr;
                pkt = ((un & 0xffffu) ? 1u : 0u) | ((un >> 16) ? 2u : 0u);
                wpk |= pkt;
            }
            if (k < nkk) kp[k] = ptr ? ptr : kDsZeroKey;
            const uint32_t b = (uint32_t)__builtin_amdgcn_ballot_w32(ptr != nullptr);
            const int t0 = (k0 + wave * 32) >> 4;
            if (lane == 0) {
                if (t0 < nkt) vmask[t0] = (b & 0xffffu) | ((pkt & 1u) << 16);
                if (t0 + 1 < nkt) vmask[t0 + 1] = (b >> 16) | ((pkt & 2u) << 15);
            }
        }
        /* UX: each wave's "a packed tile" word in score buffer 1 (first written at tile 1, after tile 0's barrier; the
         * previous row ended at a barrier) -> `allpl`, the row's every tile plain: no tile word read in the loop */
        if constexpr (UX)
            if (lane == 0) ((uint32_t*)(sbuf + kWmWaves * 64))[wave] = wpk;
        if constexpr ((QO & 1) != 0) {
            /* lever DQR: q's rope over the workgroup's 16 heads x the rot columns, every thread a few pairs (rope_rows_kernel's
             * expressions on q's bf16 pairs; a row off the table copies them), into LDS (qrl: [16][2 half] bf16), ordered for
             * the Q^T load by the barrier below. The per-lane form (one wave's 16 lanes x 32 pairs) cost +3 us a row (r69g). */
            namespace q = r4d_ds41q;
            const long rp = a.qpos[m * a.qps];
            const bool pin = rp >= 0 && rp < a.o.tab_rows;
            const float* csr = a.o.cs + (pin ? rp : 0) * a.o.cp;
            uint32_t* qrl = (uint32_t*)(r4d_ds41_sparse_dyn + ds_wm_sbuf_off(nkt) + kWmSbufBytes + kWmNvBytes);
            const int hb = blockIdx.x * 16, np = 16 * a.o.half;
            int pp0 = tid;
            asm volatile("" : "+v"(pp0));   /* redefined each row: the pairs' index math is not hoisted across the tile loop */
            for (int pp = pp0; pp < np; pp += 128) {
                const int h = pp / a.o.half, ii = pp - h * a.o.half;
                uint32_t w = 0u;
                if (hb + h < a.H) {
                    w = *(const uint32_t*)(a.q + m * a.qr + (long)(hb + h) * D + a.o.off + 2 * ii);
                    if (pin) {
                        const float c = csr[(long)ii * a.o.cst];
                        const float sn = a.qsign * csr[(long)(a.o.half + ii) * a.o.cst];
                        const float va = q::ds_bf((uint16_t)(w & 0xffffu)), vb = q::ds_bf((uint16_t)(w >> 16));
                        w = (uint32_t)q::ds_bf16(va * c - vb * sn) | ((uint32_t)q::ds_bf16(va * sn + vb * c) << 16);
                    }
                }
                qrl[pp] = w;
            }
        }
        __syncthreads();
        [[maybe_unused]] bool allpl = false;
        if constexpr (UX) {
            const uint32_t* f = (const uint32_t*)(sbuf + kWmWaves * 64);
            allpl = __builtin_amdgcn_readfirstlane((int)(f[0] | f[1] | f[2] | f[3])) == 0;
        }

        /* ---- Q^T for this lane's head and the wave's columns: step i, half hf = columns
         * c0 + 64 hf + 8 i .. + 7 (the same split as the key rows below) */
        uint4 qf[8];
        {
            const uint16_t* qp = a.q + m * a.qr + (long)(hok ? hl : 0) * D + c0 + 64 * hf;
            [[maybe_unused]] int qcb = 0;   /* lever DQR: the lane's first column - off, redefined each row (asm) */
            if constexpr ((QO & 1) != 0) {
                qcb = c0 + 64 * hf - a.o.off;
                asm volatile("" : "+v"(qcb));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if constexpr ((QO & 1) != 0) {   /* lever DQR: a chunk of rope columns (the op takes off, rot % 8 == 0) from LDS */
                    const int cr = qcb + 8 * i;
                    if (cr >= 0 && cr < 2 * a.o.half)
                        qf[i] = *(const uint4*)(r4d_ds41_sparse_dyn + ds_wm_sbuf_off(nkt) + kWmSbufBytes + kWmNvBytes +
                                                ((long)(lane & 15) * 2 * a.o.half + cr) * 2);
                    else
                        qf[i] = *(const uint4*)(qp + 8 * i);
                } else {
                    qf[i] = *(const uint4*)(qp + 8 * i);
                }
                if (!hok) qf[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        ds_v8f o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = (ds_v8f)(0.0f);
        float mrun = -1e30f, den = 0.0f;
        uint4 kn[8];
        [[maybe_unused]] DsNv4Raw kr;                /* NV: the next packed tile's raw K row */
        [[maybe_unused]] DsW8Raw kw8;                /* W8: the next packed window tile's raw K row */
        [[maybe_unused]] unsigned char* tw = (unsigned char*)sbuf + kWmSbufBytes + wave * (kWmCols * 16 * 2);
        [[maybe_unused]] const int ptk = NV ? a.win / 16 : nkt;   /* tiles [0, ptk) plain */
        [[maybe_unused]] const int wtk = W8 ? (a.nk > a.win ? a.win / 16 : nkt) : 0;   /* tiles [0, wtk) W8 */
        /* tile tt holds packed keys: [ptk, nkt), or (UX) the tiles the key setup marked (bit 16, workgroup-uniform) */
        auto nvt = [&](int tt) -> bool {
            if constexpr (UX) return !allpl && (((uint32_t)__builtin_amdgcn_readfirstlane((int)vmask[tt]) >> 16) & 1u);
            else return NV && tt >= ptk;
        };
        auto ldk = [&](int tt) {                     /* tile tt's K row: kn, or (packed) kr / kw8 */
            const uint16_t* pk = kp[tt * 16 + kq];
            if (W8 && tt < wtk) {
                const unsigned char* b = (const unsigned char*)pk;
                kw8.c0 = *(const uint4*)(b + c0 + 64 * hf);
                kw8.c1 = *(const uint4*)(b + c0 + 64 * hf + 16);
                kw8.c2 = *(const uint4*)(b + c0 + 64 * hf + 32);
                kw8.c3 = *(const uint4*)(b + c0 + 64 * hf + 48);
                kw8.sc = *(const uint16_t*)(b + D + (c0 + 64 * hf) / 32);
            } else if (NV && nvt(tt)) {
                const unsigned char* b = (const unsigned char*)pk;
                if constexpr (GL) {   /* unpacked here: no raw row (kr) carried to the next tile, so nothing to merge */
                    DsNv4Raw r;
                    r.c0 = ds_gld16(b + (c0 + 64 * hf) / 2);
                    r.c1 = ds_gld16(b + (c0 + 64 * hf) / 2 + 16);
                    r.sc = *(const __attribute__((address_space(1))) uint32_t*)(b + D / 2 + (c0 + 64 * hf) / 16);
                    if constexpr (FU) ds_nv4_unpack64_fast(r, kn);
                    else ds_nv4_unpack64(r, kn);
                } else {
                    kr.c0 = *(const uint4*)(b + (c0 + 64 * hf) / 2);
                    kr.c1 = *(const uint4*)(b + (c0 + 64 * hf) / 2 + 16);
                    kr.sc = *(const uint32_t*)(b + D / 2 + (c0 + 64 * hf) / 16);
                }
            } else if constexpr (GL) {
#pragma unroll
                for (int i = 0; i < 8; ++i) kn[i] = ds_gld16(pk + c0 + 64 * hf + 8 * i);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) kn[i] = *(const uint4*)(pk + c0 + 64 * hf + 8 * i);
            }
        };
        /* skp: the next tile at or after tt that holds a key (nkt if none). A row whose window and selections reach their
         * slots by position (p >= win - 1, reach >= topk) walks every tile as without skp (no vmask reads: one card at
         * context 8192, 2,048 rows: +0.4..+1.1 % with them) -- an unmapped block there keeps its tile, which is exact too */
        const bool rsk = (skp & 1) && !(p >= (long)a.win - 1 && (a.nk == a.win || (a.ratio > 0 && (p + 1) / a.ratio >= (long)(a.nk - a.win))));
        auto walk = [&](int tt) -> int {
            if (rsk)
                while (tt < nkt && ((uint32_t)__builtin_amdgcn_readfirstlane((int)vmask[tt]) & 0xffffu) == 0u) ++tt;
            return tt;
        };
        int t = walk(0), wn = 0;
        if (t < nkt) ldk(t);
        while (t < nkt) {
            const int tn = walk(t + 1);
            uint4 kt[8];
            if ((NV && nvt(t)) || (W8 && t < wtk)) {   /* tile-uniform */
                if (W8 && t < wtk) ds_w8_unpack64(kw8, kn);
                else if constexpr (GL) { /* ldk unpacked it */ }
                else if constexpr (FU) ds_nv4_unpack64_fast(kr, kn);
                else ds_nv4_unpack64(kr, kn);
              if constexpr (NL) {
                /* kt[j] of lane L: keys 8 (L / 16) + e at column c0 + 8 ((L / 8) & 1) + 16 j + L % 8, each decoded from its
                 * entry: code byte col / 2 (nibble col & 1), scale byte 256 + col / 16 (the 8 j's scales are 8 bytes in a row) */
                const int off = 8 * ((lane >> 3) & 1) + (lane & 7);
                uint32_t kw[8][4];
#pragma unroll
                for (int j = 0; j < 8; ++j)
#pragma unroll
                    for (int q = 0; q < 4; ++q) kw[j][q] = 0u;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const unsigned char* b = (const unsigned char*)kp[t * 16 + 8 * hf + e];
                    const uint2 sc = *(const uint2*)(b + kDsAttnD / 2 + c0 / 16);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int col = c0 + off + 16 * j;
                        const uint32_t code = ((uint32_t)b[col / 2] >> (4 * (col & 1))) & 15u;
                        const uint32_t sb = ((j < 4 ? sc.x : sc.y) >> (8 * (j & 3))) & 0xffu;
                        const uint32_t v = __builtin_bit_cast(uint32_t, ds_nv4_val(code, ds_e4m3_half(sb))) >> 16;
                        kw[j][e >> 1] |= (e & 1) ? (v << 16) : v;
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) kt[j] = make_uint4(kw[j][0], kw[j][1], kw[j][2], kw[j][3]);
              } else {
                /* key kq's columns c0 + 64 hf + 8 i + e -> T[64 hf + 8 i + e][kq] */
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t w[4] = { kn[i].x, kn[i].y, kn[i].z, kn[i].w };
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int col = 64 * hf + 8 * i + e;
                        *(uint16_t*)(tw + (col * 16 + kq) * 2) = (uint16_t)((e & 1) ? (w[e / 2] >> 16) : (w[e / 2] & 0xffffu));
                    }
                }
                ds_wave_sync();
                /* kt[j] of lane L: keys 8 (L / 16) .. + 7 at column 8 ((L / 8) & 1) + 16 j + L % 8 */
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = 8 * ((lane >> 3) & 1) + 16 * j + (lane & 7);
                    kt[j] = *(const uint4*)(tw + (col * 16 + 8 * hf) * 2);
                }
                ds_wave_sync();                      /* the reads before the next tile's writes */
              }
            } else if constexpr (!GL) {
                const uint16_t* pt = kp[t * 16 + ktr] + dtr;
#pragma unroll
                for (int j = 0; j < 8; ++j) kt[j] = ds_load_tr(pt + 16 * j);
            }
            ds_v8f sp = (ds_v8f)(0.0f);
#pragma unroll
            for (int i = 0; i < 8; ++i) sp = ds_wmma(kn[i], qf[i], sp);
            if constexpr (GL) {   /* a plain tile's K^T issued after the score WMMAs: they wait for the K row (older) only */
                if (!((NV && nvt(t)) || (W8 && t < wtk))) {
                    const uint16_t* pt = kp[t * 16 + ktr] + dtr;
#pragma unroll
                    for (int j = 0; j < 8; ++j) kt[j] = ds_load_tr(pt + 16 * j);
                }
            }
            if (tn < nkt) ldk(tn);
            float4* sb = sbuf + (wn & 1) * (kWmWaves * 64);   /* skp 0: wn == t */
            ++wn;
            sb[wave * 64 + lane] = make_float4(sp[0], sp[1], sp[2], sp[3]);
            sb[wave * 64 + 32 + lane] = make_float4(sp[4], sp[5], sp[6], sp[7]);
            lds_barrier();
            float x[8];
            {
                const float4 l0 = sb[lane], h0 = sb[32 + lane];
                x[0] = l0.x; x[1] = l0.y; x[2] = l0.z; x[3] = l0.w;
                x[4] = h0.x; x[5] = h0.y; x[6] = h0.z; x[7] = h0.w;
#pragma unroll
                for (int w = 1; w < kWmWaves; ++w) {
                    const float4 l = sb[w * 64 + lane], h = sb[w * 64 + 32 + lane];
                    x[0] += l.x; x[1] += l.y; x[2] += l.z; x[3] += l.w;
                    x[4] += h.x; x[5] += h.y; x[6] += h.z; x[7] += h.w;
                }
            }
            const uint32_t vm = vmask[t] >> (8 * hf);
            float tmax = -kDsInf;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                x[e] = ((vm >> e) & 1u) ? x[e] * sl2 : -kDsInf;
                tmax = fmaxf(tmax, x[e]);
            }
            tmax = fmaxf(tmax, ds_xor16(tmax));
            const float mnew = fmaxf(mrun, tmax);
            const float alpha = ds_ex2(mrun - mnew);
            float pe[8], ps = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                pe[e] = ds_ex2(x[e] - mnew);
                ps += pe[e];
            }
            den = den * alpha + ps;
            if (__builtin_amdgcn_ballot_w32(alpha != 1.0f)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) o[j] *= alpha;
            }
            mrun = mnew;
            uint32_t hw[4], lw[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float p0 = pe[2 * q], p1 = pe[2 * q + 1];
                if constexpr (LO) {
                    const uint32_t u0 = __float_as_uint(p0) & 0xffff0000u, u1 = __float_as_uint(p1) & 0xffff0000u;
                    hw[q] = __builtin_amdgcn_perm(u1, u0, 0x07060302u);
                    lw[q] = __builtin_amdgcn_perm(ds_rne_hi(p1 - __uint_as_float(u1)),
                                                  ds_rne_hi(p0 - __uint_as_float(u0)), 0x07060302u);
                } else {
                    hw[q] = __builtin_amdgcn_perm(ds_rne_hi(p1), ds_rne_hi(p0), 0x07060302u);
                }
            }
            const uint4 ph = make_uint4(hw[0], hw[1], hw[2], hw[3]);
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = ds_wmma(kt[j], ph, o[j]);
            if constexpr (LO) {
                const uint4 pl = make_uint4(lw[0], lw[1], lw[2], lw[3]);
#pragma unroll
                for (int j = 0; j < 8; ++j) o[j] = ds_wmma(kt[j], pl, o[j]);
            }
            t = tn;
        }
        /* ---- den over both key halves, the sink, one rounding: lane L holds head L%16 at
         * columns c0 + 16 j + 8 hf + e */
        float dt = den + ds_xor16(den);
        if (hok) {
            dt += ds_ex2(a.sink[(long)hl * a.sks] * kL2e - mrun);
            uint16_t* op = a.out + m * a.outr + (long)hl * D + c0 + 8 * hf;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t w[4];
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    w[q] = ds_bf16_bits(o[j][2 * q] / dt) | (ds_bf16_bits(o[j][2 * q + 1] / dt) << 16);
                *(uint4*)(op + 16 * j) = make_uint4(w[0], w[1], w[2], w[3]);
            }
        }
        if constexpr ((QO & 2) != 0) if (!(a.abl & 2)) {
            /* lever DQR: rope_rt8_kernel's work (rope_rows_roundtrip at blocks of 32, eight columns a thread; the same
             * expressions, so the same bytes as rope_rt_kernel<32> and as o_rope + o_q) over the workgroup's part of row m (its 16
             * heads x 512 columns) as the plain epilogue stored it -- behind the workgroup barrier (gfx12: its fences order the
             * waves' stores for the re-read). A loop of eight 16-byte steps a thread: compact code (r69b: the 64-value per-lane
             * form unrolled to 28.7 k instructions, 126 us a launch). The op takes heads % 16 == 0: every step a whole wave. */
            namespace q = r4d_ds41q;
            __syncthreads();
            const long rp = a.qpos[m * a.qps];
            const bool pin = rp >= 0 && rp < a.o.tab_rows;
            const float* csr = a.o.cs + (pin ? rp : 0) * a.o.cp;
            uint16_t* row = a.out + m * a.outr + (long)blockIdx.x * 16 * D;
#pragma unroll 2
            for (int c8 = tid * 8; c8 < 16 * D; c8 += 128 * 8) {
                const uint4 w = *(const uint4*)(row + c8);
                const uint32_t ww[4] = { w.x, w.y, w.z, w.w };
                float v[8];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    v[2 * e] = q::ds_bf((uint16_t)(ww[e] & 0xffffu));
                    v[2 * e + 1] = q::ds_bf((uint16_t)(ww[e] >> 16));
                }
                const int d8 = (c8 & (D - 1)) - a.o.off;
                if (pin && d8 + 8 > 0 && d8 < 2 * a.o.half) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {   /* unconditional loads, the result selected (as the prologue) */
                        const int d = d8 + 2 * e;
                        const bool r = d >= 0 && d < 2 * a.o.half;
                        const int ii = r ? d >> 1 : 0;
                        const float c = csr[(long)ii * a.o.cst];
                        const float sn = a.o.sign * csr[(long)(a.o.half + ii) * a.o.cst];
                        const float va = v[2 * e], vb = v[2 * e + 1];
                        const float ra = q::ds_bf(q::ds_bf16(va * c - vb * sn)), rb = q::ds_bf(q::ds_bf16(va * sn + vb * c));
                        v[2 * e] = r ? ra : va;
                        v[2 * e + 1] = r ? rb : vb;
                    }
                }
                float am = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float t = fabsf(v[e]);
                    t = t == t ? t : 0.0f;
                    am = fmaxf(am, t);
                }
                am = r4d_xor_max<4>(am);
                const float bs = q::block_scale(am, a.o.fmt, a.o.sc);
                uint32_t ov[4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    ov[e] = (uint32_t)q::ds_bf16(q::roundtrip(v[2 * e], bs, a.o.fmt)) |
                            ((uint32_t)q::ds_bf16(q::roundtrip(v[2 * e + 1], bs, a.o.fmt)) << 16);
                *(uint4*)(row + c8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
            }
        }
        __syncthreads();
    }
}

/* ================================================================== lever TSK (DRAFTER track round 15): the decode band's attention
 * of the COMPRESSING layers as SPLIT-KEY WMMA -- fn4 ds41_tsk 1 (RADIANCE_DS41_TSK=0 / 1 at load sizes the op's scratch and
 * sets the start value; unset = the stock program, the switch refused). A row's keys (libref's order: the window, then the
 * selections) are cut into chunks of kTskTpc (20) 16-key tiles FIXED by key index (not by the pass); one workgroup a (16-head
 * group, chunk, row) runs ds41_attn_sparse_sink_wm_kernel's tile loop (LO: p as bf16 hi + lo, the same WMMAs, the online
 * exp2 softmax) over its chunk alone and writes its partial (running max, denominator, unnormalised o) to the op's scratch;
 * ds41_attn_tsk_merge_kernel folds the chunks in ascending order (m = max, each scaled by exp2(m_c - m)), adds the sink,
 * divides, rounds once to bf16 and (ORT) runs rope_rows_roundtrip's epilogue on the rounded values (ds_ort_quad: the bytes
 * of the separate launch). A row's bytes depend on its own keys and position only: deterministic, row- and M-invariant.
 * Rule B: its own reference -- neither the decode band's bits (libref's) nor the prefill WMMA form's (one chunk). GA: the
 * selections from latent_gather's rows (s.cg, lever DKV-G) instead of the packed cache. */
#ifndef R4D_TSK_TPC
#define R4D_TSK_TPC 20   /* a chunk's 16-key tiles: 2 chunks at 640 keys (round 15 sweep, gather + attn us at 1 / 5 / 8 / 16 / 24 / 40 / 48 / 64 rows: tpc 4 27.5 / - / 37.7 / 40.4 / 55.2 / 82.0 / 94.4 / 137.4, 10 28.6 / 25.3 / 36.5 / 36.1 / 46.3 / 67.6 / 77.8 / 121.2, 14 30.4 / 26.6 / 38.4 / 36.0 / 45.5 / 63.2 / 76.9 / 118.9, 20 33.8 / 29.4 / 43.3 / 35.7 / 45.1 / 62.5 / 70.9 / 118.4); the bits follow it (bench builds: -DR4D_TSK_TPC=N) */
#endif
constexpr int kTskTpc = R4D_TSK_TPC;
__host__ __device__ constexpr long ds_tsk_lds() { return ds_wm_sbuf_off(kTskTpc) + kWmSbufBytes + kWmNvBytes; }
template <bool GA>
__global__ __launch_bounds__(128) void ds41_attn_tsk_kernel(DsAttnArgs a, float sl2, float* __restrict__ wso,
                                                            float* __restrict__ wsm, int nch,
                                                            const int* __restrict__ map = nullptr) { R4D_IKA_ENTRY();
    constexpr int D = kDsAttnD, TPC = kTskTpc;
    const int nkt = (a.nk + 15) >> 4;
    const int ch = (int)blockIdx.y;
    const int tb = ch * TPC, te = min(tb + TPC, nkt), lt = te - tb;
    const uint16_t** kp = (const uint16_t**)r4d_ds41_sparse_dyn;
    uint32_t* vmask = (uint32_t*)(r4d_ds41_sparse_dyn + ds_wm_mask_off(TPC));
    float4* sbuf = (float4*)(r4d_ds41_sparse_dyn + ds_wm_sbuf_off(TPC));
    const int tid = threadIdx.x, lane = tid & 31, hf = lane >> 4;
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const int hl = blockIdx.x * 16 + (lane & 15);
    const bool hok = hl < a.H;
    const int c0 = wave * kWmCols;
    const int kq = lane & 15;
    const int ptk = a.win / 16;                       /* global tiles [0, ptk) plain (the bf16 window) */
    for (long m = blockIdx.z; m < a.M; m += gridDim.z) {
        const int s = ds_seq_of_row(a.cu, a.cs, a.S, m);
        const long p = a.pos[m * a.ps];
        long lr = (long)a.cu[(long)(s + 1) * a.cs] - 1;
        lr = lr < 0 ? 0 : (lr >= a.M ? a.M - 1 : lr);
        const long last = a.pos[lr * a.ps];
        const long first = last + 1 - (long)a.wused[(long)s * a.wus];
        if (lt > 0) {
            const int kb = tb * 16, ke = te * 16;
            for (int k0 = kb; k0 < ke; k0 += 128) {
                const int k = k0 + tid;
                const uint16_t* ptr = nullptr;
                if (k < a.win) {
                    const long j = p - a.win + 1 + k, r = j - first;
                    if (j >= 0 && r >= 0 && r / a.bs < a.nwbt) {
                        const long blk = a.wbt[(long)s * a.wbtr + (r / a.bs) * a.wbtc];
                        if (blk >= 0 && blk < a.nwblk) ptr = a.wc + (blk * a.bs + r % a.bs) * (long)D;
                    }
                } else if (k < a.nk) {
                    const long c = a.sel[m * a.selr + (long)(k - a.win) * a.selc];
                    if (c >= 0 && (c * a.ratio) / a.cbs < a.ncbt) {
                        const long blk = a.cbt[(long)s * a.cbtr + ((c * a.ratio) / a.cbs) * a.cbtc];
                        if (blk >= 0 && blk < a.ncblk)
                            ptr = GA ? (map ? a.cg + (long)(map[m * (a.nk - a.win) + (k - a.win)] >> 16) * a.cgr +
                                                  (long)(map[m * (a.nk - a.win) + (k - a.win)] & 0xffff) * D   /* lever TDD */
                                            : a.cg + m * a.cgr + (long)(k - a.win) * D)
                                     : ds_centry(a, blk, c);
                    }
                }
                if (k < ke) kp[k - kb] = ptr ? ptr : kDsZeroKey;
                const uint32_t b = (uint32_t)__builtin_amdgcn_ballot_w32(ptr != nullptr);
                const int t0 = (k0 - kb + wave * 32) >> 4;
                if (lane == 0) {
                    if (t0 < lt) vmask[t0] = b & 0xffffu;
                    if (t0 + 1 < lt) vmask[t0 + 1] = b >> 16;
                }
            }
        }
        __syncthreads();
        uint4 qf[8];
        {
            const uint16_t* qp = a.q + m * a.qr + (long)(hok ? hl : 0) * D + c0 + 64 * hf;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qf[i] = *(const uint4*)(qp + 8 * i);
                if (!hok) qf[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        ds_v8f o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = (ds_v8f)(0.0f);
        float mrun = -1e30f, den = 0.0f;
        uint4 kn[8];
        DsNv4Raw kr;
        unsigned char* tw = (unsigned char*)sbuf + kWmSbufBytes + wave * (kWmCols * 16 * 2);
        auto nvt = [&](int tt) -> bool { return !GA && a.cnv && tb + tt >= ptk; };
        auto ldk = [&](int tt) {
            const uint16_t* pk = kp[tt * 16 + kq];
            if (nvt(tt)) {
                const unsigned char* b = (const unsigned char*)pk;
                kr.c0 = *(const uint4*)(b + (c0 + 64 * hf) / 2);
                kr.c1 = *(const uint4*)(b + (c0 + 64 * hf) / 2 + 16);
                kr.sc = *(const uint32_t*)(b + D / 2 + (c0 + 64 * hf) / 16);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) kn[i] = *(const uint4*)(pk + c0 + 64 * hf + 8 * i);
            }
        };
        const int ktr = 8 * hf + (lane & 7);
        const int dtr = c0 + 8 * ((lane >> 3) & 1);
        if (lt > 0) ldk(0);
        for (int t = 0; t < lt; ++t) {
            uint4 kt[8];
            if (nvt(t)) {
                ds_nv4_unpack64(kr, kn);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t w[4] = { kn[i].x, kn[i].y, kn[i].z, kn[i].w };
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int col = 64 * hf + 8 * i + e;
                        *(uint16_t*)(tw + (col * 16 + kq) * 2) = (uint16_t)((e & 1) ? (w[e / 2] >> 16) : (w[e / 2] & 0xffffu));
                    }
                }
                ds_wave_sync();
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = 8 * ((lane >> 3) & 1) + 16 * j + (lane & 7);
                    kt[j] = *(const uint4*)(tw + (col * 16 + 8 * hf) * 2);
                }
                ds_wave_sync();
            } else {
                const uint16_t* pt = kp[t * 16 + ktr] + dtr;
#pragma unroll
                for (int j = 0; j < 8; ++j) kt[j] = ds_load_tr(pt + 16 * j);
            }
            ds_v8f sp = (ds_v8f)(0.0f);
#pragma unroll
            for (int i = 0; i < 8; ++i) sp = ds_wmma(kn[i], qf[i], sp);
            if (t + 1 < lt) ldk(t + 1);
            float4* sb = sbuf + (t & 1) * (kWmWaves * 64);
            sb[wave * 64 + lane] = make_float4(sp[0], sp[1], sp[2], sp[3]);
            sb[wave * 64 + 32 + lane] = make_float4(sp[4], sp[5], sp[6], sp[7]);
            lds_barrier();
            float x[8];
            {
                const float4 l0 = sb[lane], h0 = sb[32 + lane];
                x[0] = l0.x; x[1] = l0.y; x[2] = l0.z; x[3] = l0.w;
                x[4] = h0.x; x[5] = h0.y; x[6] = h0.z; x[7] = h0.w;
#pragma unroll
                for (int w = 1; w < kWmWaves; ++w) {
                    const float4 l = sb[w * 64 + lane], h = sb[w * 64 + 32 + lane];
                    x[0] += l.x; x[1] += l.y; x[2] += l.z; x[3] += l.w;
                    x[4] += h.x; x[5] += h.y; x[6] += h.z; x[7] += h.w;
                }
            }
            const uint32_t vm = vmask[t] >> (8 * hf);
            float tmax = -kDsInf;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                x[e] = ((vm >> e) & 1u) ? x[e] * sl2 : -kDsInf;
                tmax = fmaxf(tmax, x[e]);
            }
            tmax = fmaxf(tmax, ds_xor16(tmax));
            const float mnew = fmaxf(mrun, tmax);
            const float alpha = ds_ex2(mrun - mnew);
            float pe[8], ps = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                pe[e] = ds_ex2(x[e] - mnew);
                ps += pe[e];
            }
            den = den * alpha + ps;
            if (__builtin_amdgcn_ballot_w32(alpha != 1.0f)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) o[j] *= alpha;
            }
            mrun = mnew;
            uint32_t hw[4], lw[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float p0 = pe[2 * q], p1 = pe[2 * q + 1];
                const uint32_t u0 = __float_as_uint(p0) & 0xffff0000u, u1 = __float_as_uint(p1) & 0xffff0000u;
                hw[q] = __builtin_amdgcn_perm(u1, u0, 0x07060302u);
                lw[q] = __builtin_amdgcn_perm(ds_rne_hi(p1 - __uint_as_float(u1)), ds_rne_hi(p0 - __uint_as_float(u0)), 0x07060302u);
            }
            const uint4 ph = make_uint4(hw[0], hw[1], hw[2], hw[3]);
            const uint4 pl = make_uint4(lw[0], lw[1], lw[2], lw[3]);
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = ds_wmma(kt[j], ph, o[j]);
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = ds_wmma(kt[j], pl, o[j]);
        }
        /* the chunk's partial: m and den (both key halves) a head, o [head][512] unnormalised */
        const float dt = den + ds_xor16(den);
        if (hok) {
            const long base = (m * nch + ch) * (long)a.H + hl;
            if (wave == 0 && hf == 0) { wsm[2 * base] = mrun; wsm[2 * base + 1] = dt; }
            float* op = wso + base * D + c0 + 8 * hf;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                *(float4*)(op + 16 * j) = make_float4(o[j][0], o[j][1], o[j][2], o[j][3]);
                *(float4*)(op + 16 * j + 4) = make_float4(o[j][4], o[j][5], o[j][6], o[j][7]);
            }
        }
        __syncthreads();
    }
}
/* rope_rows_roundtrip's epilogue (ds_ort_pair's rules) on one thread's 4 columns c .. c + 3 of a head: two gptj pairs, each
 * rotated by its own test and angles; the block's amax over its 32 columns = this lane's 4 and those of the 7 other lanes of
 * its 8-lane group (columns 4 x lane: an aligned group holds one 32-aligned block), every |v| a NaN-free non-negative float,
 * so the same maximum as quant_group_kernel's butterfly; then block_scale and the round trip of each value, rounded to bf16. */
__device__ __forceinline__ void ds_ort_quad(uint32_t& w0, uint32_t& w1, bool r0, float c0, float s0, bool r1, float c1,
                                            float s1, int fmt, int sc) {
    namespace q = r4d_ds41q;
    float v0 = q::ds_bf((uint16_t)(w0 & 0xffffu)), v1 = q::ds_bf((uint16_t)(w0 >> 16));
    float v2 = q::ds_bf((uint16_t)(w1 & 0xffffu)), v3 = q::ds_bf((uint16_t)(w1 >> 16));
    if (r0) {
        const float va = v0, vb = v1;
        v0 = q::ds_bf(q::ds_bf16(va * c0 - vb * s0));
        v1 = q::ds_bf(q::ds_bf16(va * s0 + vb * c0));
    }
    if (r1) {
        const float va = v2, vb = v3;
        v2 = q::ds_bf(q::ds_bf16(va * c1 - vb * s1));
        v3 = q::ds_bf(q::ds_bf16(va * s1 + vb * c1));
    }
    const float amax = r4d_xor_max<8>(fmaxf(fmaxf(q::ds_amax_term(v0), q::ds_amax_term(v1)),
                                            fmaxf(q::ds_amax_term(v2), q::ds_amax_term(v3))));
    const float bs = q::block_scale(amax, fmt, sc);
    w0 = (uint32_t)q::ds_bf16(q::roundtrip(v0, bs, fmt)) | ((uint32_t)q::ds_bf16(q::roundtrip(v1, bs, fmt)) << 16);
    w1 = (uint32_t)q::ds_bf16(q::roundtrip(v2, bs, fmt)) | ((uint32_t)q::ds_bf16(q::roundtrip(v3, bs, fmt)) << 16);
}
/* one thread a (row, head, 4 columns): the chunks in ascending order, the sink, one rounding (ORT: + the epilogue). Every lane
 * runs to the end (the epilogue's 8-lane butterfly); a row x head count is a multiple of 8 quads, so a group is in or out whole. */
template <bool ORT>
__global__ __launch_bounds__(256) void ds41_attn_tsk_merge_kernel(DsAttnArgsT<ORT> a, const float* __restrict__ wso,
                                                                  const float* __restrict__ wsm, int nch) { R4D_IKA_ENTRY();
    constexpr int D = kDsAttnD;
    constexpr float kL2e = 1.4426950408889634f;
    const long i = (long)blockIdx.x * 256 + threadIdx.x;      /* (row, head, quad) */
    const long nq = (long)a.H * (D / 4);
    const bool ok = i < (long)a.M * nq;
    const long ii = ok ? i : 0;
    const long m = ii / nq, hq = ii % nq, h = hq / (D / 4), c = (hq % (D / 4)) * 4;
    float M = -1e30f, den = 0.0f;
    float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int ch = 0; ch < nch; ++ch) {
        const long base = (m * nch + ch) * (long)a.H + h;
        const float mc = wsm[2 * base], dc = wsm[2 * base + 1];
        const float mn = fmaxf(M, mc);
        const float al = ds_ex2(M - mn), be = ds_ex2(mc - mn);
        const float4 oc = *(const float4*)(wso + base * D + c);
        O.x = O.x * al + oc.x * be; O.y = O.y * al + oc.y * be; O.z = O.z * al + oc.z * be; O.w = O.w * al + oc.w * be;
        den = den * al + dc * be;
        M = mn;
    }
    den += ds_ex2(a.sink[h * a.sks] * kL2e - M);
    uint32_t w0 = ds_bf16_bits(O.x / den) | (ds_bf16_bits(O.y / den) << 16);
    uint32_t w1 = ds_bf16_bits(O.z / den) | (ds_bf16_bits(O.w / den) << 16);
    if constexpr (ORT) {   /* rope_rt_kernel's pair test and angles, for this thread's two pairs */
        const long p = a.o.rpos[m * a.o.rps];   /* track R: the rope's row (the positions unless rope_rows) */
        const bool pin = p >= 0 && p < a.o.tab_rows;
        const int d0 = (int)c - a.o.off, d1 = d0 + 2;
        const bool r0 = pin && d0 >= 0 && d0 < 2 * a.o.half, r1 = pin && d1 >= 0 && d1 < 2 * a.o.half;
        float ca = 0.0f, sa = 0.0f, cb = 0.0f, sb = 0.0f;
        if (r0) {
            ca = a.o.cs[p * a.o.cp + (long)(d0 >> 1) * a.o.cst];
            sa = a.o.sign * a.o.cs[p * a.o.cp + (long)(a.o.half + (d0 >> 1)) * a.o.cst];
        }
        if (r1) {
            cb = a.o.cs[p * a.o.cp + (long)(d1 >> 1) * a.o.cst];
            sb = a.o.sign * a.o.cs[p * a.o.cp + (long)(a.o.half + (d1 >> 1)) * a.o.cst];
        }
        ds_ort_quad(w0, w1, r0, ca, sa, r1, cb, sb, a.o.fmt, a.o.sc);
    }
    if (ok) *(uint2*)(a.out + m * a.outr + h * D + c) = make_uint2(w0, w1);
}

/* ================================================================== index_score on WMMA
 *
 * Passes of more than kWmRows rows. A wave is a row and walks 16-entry tiles of its workgroup's
 * kIwEB entries: S = Q K^T (A = the row's 16-head tiles of q, B = 16 entries as stored; 8 steps of
 * 16 dims, q held in registers), D lane L = entry L%16, heads 8(L/16)+e. Then libref's roundings:
 * the dot to bf16, relu x the rounded head weight, rounded, summed in head order (the running sum
 * hops lanes L <-> L^16 between 8-head runs), rounded. Only the dot's summation order differs
 * from libref, so a score moves only where the f32 dot sat at a bf16 rounding boundary.
 *
 * KEEP (the candidate restriction): a workgroup's 8 waves walk kIwKeepEB entries each instead, and
 * a 16-entry tile none of whose entries is kept is skipped (-inf written, no key read, no WMMA).
 * A kept tile runs exactly the instructions of the KEEP = false form on the same operands, an
 * unkept entry in it reading the zero key (a WMMA column is its own entry's), and an unkept entry
 * scores -inf: so every kept entry has the KEEP = false form's bits. The wave's keep words over
 * its span sit one a lane: a 1024-entry span aligned to 1024 touches at most 32 words at any
 * block (exactly 32 at block 1, at most 18 at block >= 2). */
constexpr int kIwEB = 128;                           /* entries a workgroup */
constexpr int kIwKeepEB = 1024;                      /* ... with keep */
static_assert(kIwKeepEB == 1024, "the keep words of a span, one a lane, assume 1024-entry spans");

template <int HT, bool KEEP, int BF = 0, bool MX = false>   /* BF: ds_rbf's form (tp8 loop P38, lever BFR: 1 = every rounding as a select, the same bits);
                                                             MX: MXFP4 keys by ds_mx4_unpack8_fast (tp8 loop LC5 (a), lever MXU: the same bits) */
__global__ __launch_bounds__(256) void ds41_index_score_wm_kernel(DsScoreArgs a) { R4D_IKA_ENTRY();
    constexpr int DM = 128, EB = KEEP ? kIwKeepEB : kIwEB;
    const int lane = threadIdx.x & 31, hf = lane >> 4;
    const int wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const long m = (long)blockIdx.y * 8 + wave;
    if (m >= a.M) return;
    const long jb = (long)blockIdx.x * EB;
    const long jend = jb + EB < (long)a.C ? jb + EB : (long)a.C;
    float* srow = a.sc + m * a.sr;
    const long reach = m < a.Mv ? ((long)a.pos[m * a.ps] + 1) / a.ratio : 0;
    if (jb >= reach) {
        if (!a.ni)                                   /* ix_ni: nothing past the row's reach */
            for (long j = jb + lane; j < jend; j += 32) srow[j * a.scs] = -kDsInf;
        return;
    }
    const long dead = a.ni == 2 ? reach - 1 : reach;   /* ix_ni: the first word not written (2: the mutation) */
    /* KEEP: lane i holds the row's keep word kw0 + i of the words over [jb, min(jend, reach)), 0
     * past them; none set is a span with no kept entry, -inf without a key read (wave-uniform). */
    [[maybe_unused]] unsigned kword = 0u;
    [[maybe_unused]] long kw0 = 0;
    if constexpr (KEEP) {
        const int* krow = a.keep + m * a.kr;
        const long jl = (jend < reach ? jend : reach) - 1;
        kw0 = ds_keep_block(a, jb) >> 5;
        const long nw = (ds_keep_block(a, jl) >> 5) - kw0 + 1;
        kword = lane < nw ? (unsigned)krow[(kw0 + lane) * a.kcs] : 0u;
        if (__builtin_amdgcn_ballot_w32(kword != 0u) == 0u) {
            const long je = a.ni && reach < jend ? reach : jend;
            for (long j = jb + lane; j < je; j += 32) srow[j * a.scs] = -kDsInf;
            return;
        }
    }
    const int s = ds_seq_of_row(a.cu, a.cs, a.S, a.row0 + m);
    uint4 qf[HT][8];
    float wh[HT][8];
#pragma unroll
    for (int t = 0; t < HT; ++t) {
        const int h = t * 16 + (lane & 15);
        const uint16_t* qp = a.q + m * a.qr + (long)(h < a.H ? h : 0) * DM + 64 * hf;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qf[t][i] = *(const uint4*)(qp + 8 * i);
            if (h >= a.H) qf[t][i] = make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int hh = t * 16 + 8 * hf + e;
            wh[t][e] = hh < a.H ? ds_rbf<BF>(ds_bf(a.w[m * a.wr + (long)hh * a.wc]) * a.wscale) : 0.0f;
        }
    }
    for (long j0 = jb; j0 < jend; j0 += 16) {
        if (j0 >= reach) {                           /* wave-uniform: the rest is past the row */
            if (!a.ni)
                for (long j = j0 + lane; j < jend; j += 32) srow[j * a.scs] = -kDsInf;
            break;
        }
        const long j = j0 + (lane & 15);
        bool live = j < jend && j < reach;
        if constexpr (KEEP) {
            /* This entry's bit from the lane holding its word; a tile with none kept is skipped
             * (wave-uniform: lanes L and L^16 hold the same entry). */
            long wi = live ? (ds_keep_block(a, j) >> 5) - kw0 : 0;
            wi = wi < 0 ? 0 : (wi > 31 ? 31 : wi);
            const unsigned wd = (unsigned)__builtin_amdgcn_ds_bpermute((int)wi << 2, (int)kword);
            live = live && ((wd >> (ds_keep_block(a, j) & 31)) & 1u) != 0u;
            if (__builtin_amdgcn_ballot_w32(live) == 0u) {
                if (hf == 1 && j < jend && !(a.ni && j >= dead)) srow[j * a.scs] = -kDsInf;
                continue;
            }
        }
        const uint16_t* kp = nullptr;
        if (live) {
            const long col = (j * a.ratio) / a.cbs;
            if (col < a.nbt) {
                const long blk = a.bt[(long)s * a.btr + col * a.btc];
                if (blk >= 0 && blk < a.nblk) kp = ds_ikey(a, blk, (j * a.ratio) % a.cbs);   /* KVIX */
            }
        }
        uint4 kb[8];
        if (MX || a.kmx) {   /* this lane's half: code bytes [32 hf, 32 hf + 32), scale bytes 2 hf, 2 hf + 1 */
            const unsigned char* pb = (const unsigned char*)(kp ? kp : kDsZeroKey);
            const uint4 c0 = *(const uint4*)(pb + 32 * hf), c1 = *(const uint4*)(pb + 32 * hf + 16);
            const uint32_t e0 = pb[64 + 2 * hf], e1 = pb[64 + 2 * hf + 1];
            const uint32_t cw[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
            if constexpr (MX) {   /* lever MXU: the same bf16 bits, ~3 VALU a value instead of ds_mx4_bf16's branches */
                const float s0 = ds_mx4_scale(e0), s1 = ds_mx4_scale(e1);
#pragma unroll
                for (int i = 0; i < 8; ++i) kb[i] = ds_mx4_unpack8_fast(cw[i], i < 4 ? s0 : s1);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) kb[i] = ds_mx4_unpack8(cw[i], i < 4 ? e0 : e1);
            }
        } else {
            const uint16_t* pk = (kp ? kp : kDsZeroKey) + 64 * hf;
#pragma unroll
            for (int i = 0; i < 8; ++i) kb[i] = *(const uint4*)(pk + 8 * i);
        }
        ds_v8f d[HT];
#pragma unroll
        for (int t = 0; t < HT; ++t) {
            d[t] = (ds_v8f)(0.0f);
#pragma unroll
            for (int i = 0; i < 8; ++i) d[t] = ds_wmma(qf[t][i], kb[i], d[t]);
        }
        /* heads 0-7 in lane L, 8-15 in L^16, then 16-23 back in L and 24-31 in L^16 */
        float acc = 0.0f;
#pragma unroll
        for (int t = 0; t < HT; ++t) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                if (t + half > 0) acc = ds_xor16(acc);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float dot = ds_rbf<BF>(d[t][e]);
                    acc = acc + ds_rbf<BF>((dot < 0.0f ? 0.0f : dot) * wh[t][e]);
                }
            }
        }
        if (hf == 1 && j < jend && !(a.ni && j >= dead)) srow[j * a.scs] = kp ? ds_rbf<BF>(acc) : -kDsInf;
    }
}

/* ---- index_score's LDS form (lever IX-LDSR2, ds41-int9b, libr4d fn4 ix_lds; kbench2 12.11.2026: -33..-34 % at 136k,
 * -20..-27 % at 64k, the bytes the image's at 136k / 64k / 16k x ratio 1 / 2 and on stress data). The passes the form
 * above takes WITHOUT keep, over MXFP4 keys: a workgroup's kIwEB entries are unpacked ONCE into LDS (ds_mx4_unpack8 of the
 * same words, a padded row of 17 uint4 an entry, so lanes on 16 consecutive entries hit distinct banks) and each of its
 * 8 waves scores TWO rows from them (16 rows a workgroup) instead of a wave unpacking every tile for its one row. Per
 * output the stock form's arithmetic: the same q tiles and key tiles into the same 8-step WMMA chain a head tile, the same
 * epilogue in head order, -inf where the stock form writes it (past the row's reach, an unmapped entry). An entry another
 * row of the workgroup reaches but this one does not is staged with its real key and multiplied, but scores -inf: a WMMA
 * output column depends on its own B column only, so no other entry moves. The staged keys are the workgroup's sequence's:
 * a workgroup whose rows are of more than one sequence (a run across a sequence boundary: ds41_bi off) walks the stock
 * way instead, each row's own keys read and unpacked a tile at a time -- the stock loop. REVK (the 8-step chain in
 * reverse) is the selftest's mutation control only (r4d_i9b_mutate 3: NOT exact). */
__device__ __forceinline__ const uint16_t* ds_iw_key(const DsScoreArgs& a, int s, long j) {
    const long col = (j * a.ratio) / a.cbs;
    if (col < a.nbt) {
        const long blk = a.bt[(long)s * a.btr + col * a.btc];
        if (blk >= 0 && blk < a.nblk) return ds_ikey(a, blk, (j * a.ratio) % a.cbs);   /* KVIX */
    }
    return nullptr;
}
__device__ __forceinline__ void ds_iw_unpack(const uint16_t* kp, int hf, uint4 (&kb)[8]) {
    const unsigned char* pb = (const unsigned char*)(kp ? kp : kDsZeroKey);
    const uint4 c0 = *(const uint4*)(pb + 32 * hf), c1 = *(const uint4*)(pb + 32 * hf + 16);
    const uint32_t e0 = pb[64 + 2 * hf], e1 = pb[64 + 2 * hf + 1];
    const uint32_t cw[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
#pragma unroll
    for (int i = 0; i < 8; ++i) kb[i] = ds_mx4_unpack8(cw[i], i < 4 ? e0 : e1);
}
constexpr int kIwLdsRows = 2;                        /* rows a wave */
constexpr int kIwLdsPad = 17;                        /* uint4 an entry's LDS row */

template <int HT, bool REVK>
__global__ __launch_bounds__(256) void ds41_index_score_lds_kernel(DsScoreArgs a) { R4D_IKA_ENTRY();
    constexpr int DM = 128, EB = kIwEB, RPW = kIwLdsRows, KP = kIwLdsPad;
    __shared__ uint4 kl[EB * KP];
    __shared__ unsigned char kmap[EB];
    __shared__ long s_reach[8 * RPW];
    __shared__ int s_seq[8 * RPW];
    const int lane = threadIdx.x & 31, hf = lane >> 4;
    const int wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const long g0 = (long)blockIdx.y * 8 * RPW;
    if (threadIdx.x < 8 * RPW) {
        const long m = g0 + threadIdx.x;
        const long rc = m < a.M && m < a.Mv ? ((long)a.pos[m * a.ps] + 1) / a.ratio : 0;
        s_reach[threadIdx.x] = rc;
        s_seq[threadIdx.x] = rc > 0 ? ds_seq_of_row(a.cu, a.cs, a.S, a.row0 + m) : -1;
    }
    __syncthreads();
    long rwg = 0;
    int s = -1;
    bool uni = true;
    for (int i = 0; i < 8 * RPW; ++i) {
        rwg = s_reach[i] > rwg ? s_reach[i] : rwg;
        if (s_seq[i] >= 0) {
            if (s < 0) s = s_seq[i];
            else if (s_seq[i] != s) uni = false;
        }
    }
    const long jb = (long)blockIdx.x * EB;
    const long jend = jb + EB < (long)a.C ? jb + EB : (long)a.C;
    const long mb = g0 + (long)wave * RPW;
    if (jb >= rwg) {                                 /* workgroup-uniform: every row past this span */
        if (!a.ni)
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const long m = mb + r;
                if (m >= a.M) continue;
                float* srow = a.sc + m * a.sr;
                for (long j = jb + lane; j < jend; j += 32) srow[j * a.scs] = -kDsInf;
            }
        return;
    }
    if (uni) {                                       /* workgroup-uniform: stage the span's keys, a thread pair a key */
        for (int e = (int)threadIdx.x >> 1; e < EB; e += 128) {
            const int h2 = threadIdx.x & 1;
            const long j = jb + e;
            const uint16_t* kp = j < jend && j < rwg ? ds_iw_key(a, s, j) : nullptr;
            uint4 kb[8];
            ds_iw_unpack(kp, h2, kb);
#pragma unroll
            for (int i = 0; i < 8; ++i) kl[e * KP + 8 * h2 + i] = kb[i];
            if (h2 == 0) kmap[e] = kp ? 1 : 0;
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        const long m = mb + r;
        if (m >= a.M) continue;                      /* wave-uniform */
        float* srow = a.sc + m * a.sr;
        const long reach = s_reach[wave * RPW + r];
        if (jb >= reach) {
            if (!a.ni)
                for (long j = jb + lane; j < jend; j += 32) srow[j * a.scs] = -kDsInf;
            continue;
        }
        const long dead = a.ni == 2 ? reach - 1 : reach;
        const int sr = uni ? s : ds_seq_of_row(a.cu, a.cs, a.S, a.row0 + m);
        uint4 qf[HT][8];
        float wh[HT][8];
#pragma unroll
        for (int t = 0; t < HT; ++t) {
            const int h = t * 16 + (lane & 15);
            const uint16_t* qp = a.q + m * a.qr + (long)(h < a.H ? h : 0) * DM + 64 * hf;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qf[t][i] = *(const uint4*)(qp + 8 * i);
                if (h >= a.H) qf[t][i] = make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int hh = t * 16 + 8 * hf + e;
                wh[t][e] = hh < a.H ? ds_round_bf16(ds_bf(a.w[m * a.wr + (long)hh * a.wc]) * a.wscale) : 0.0f;
            }
        }
        for (long j0 = jb; j0 < jend; j0 += 16) {
            if (j0 >= reach) {                       /* wave-uniform: the rest is past the row */
                if (!a.ni)
                    for (long j = j0 + lane; j < jend; j += 32) srow[j * a.scs] = -kDsInf;
                break;
            }
            const int el = (int)(j0 - jb) + (lane & 15);
            const long j = j0 + (lane & 15);
            bool live = j < jend && j < reach;
            uint4 kb[8];
            if (uni) {
#pragma unroll
                for (int i = 0; i < 8; ++i) kb[i] = kl[el * KP + 8 * hf + i];
                live = live && kmap[el] != 0;
            } else {
                const uint16_t* kp = live ? ds_iw_key(a, sr, j) : nullptr;
                ds_iw_unpack(kp, hf, kb);
                live = live && kp != nullptr;
            }
            ds_v8f d[HT];
#pragma unroll
            for (int t = 0; t < HT; ++t) {
                d[t] = (ds_v8f)(0.0f);
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) {
                    const int i = REVK ? 7 - ii : ii;
                    d[t] = ds_wmma(qf[t][i], kb[i], d[t]);
                }
            }
            /* heads 0-7 in lane L, 8-15 in L^16, then 16-23 back in L and 24-31 in L^16 */
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t < HT; ++t) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    if (t + half > 0) acc = ds_xor16(acc);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float dot = ds_round_bf16(d[t][e]);
                        acc = acc + ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh[t][e]);
                    }
                }
            }
            if (hf == 1 && j < jend && !(a.ni && j >= dead)) srow[j * a.scs] = live ? ds_round_bf16(acc) : -kDsInf;
        }
    }
}

/* ---- lever IX-LDSM (tp8 loop R94 / P95, PREFILL round 94; libr4d fn4 ix_lds bit 4 = values 16 .. 63, bit 5 = 64-entry spans):
 * IX-LDSR2's LDS form rebuilt on the two levers the served WMMA forms carry, at the prefill heights without keep. A workgroup's
 * span of keys is staged ONCE into LDS for its 16 rows (8 waves x 2 rows): MXFP4 keys unpacked by MXU's branch-free
 * ds_mx4_unpack8_fast (the bf16 each wave's own unpack gives in ds41_index_score_wm_kernel<HT, false, 1, true>), bf16 keys
 * copied as stored; every rounding is BFR's select (ds_rbf<1>). Per output the arithmetic of the WMMA form it stands in for
 * (ix_lds 14 over MXFP4 keys, 6 over bf16 keys): the same q tiles and key tiles into the same 8-step WMMA chain a head tile,
 * the same epilogue in head order, -inf where that form writes it (past the row's reach, an unmapped entry). A workgroup whose
 * rows are of more than one sequence reads each row's keys a tile at a time, as the WMMA form does. Why (QUEUE R94 (a), lq316
 * one card): the served MXFP4 form runs flat at 44.8 / 42.0 TFLOPS from 131k to 917k -- 842 instructions (578 VALU) a
 * 16-entry tile, each wave unpacking every tile for its own row -- against 56.3 TFLOPS for the bf16 form while its keys sit in
 * the last-level cache (415 instructions / 267 VALU a tile). EB: entries a workgroup (128 = LDSR2's 34.8 KB of LDS; 64 = 17.4
 * KB, more workgroups a CU). REVK: the mutation control only (r4d_i9b_mutate 3 with bit 4: the chain reversed, NOT exact). */
template <bool KMX>
__device__ __forceinline__ void ds_iwm_load(const uint16_t* kp, int hf, uint4 (&kb)[8]) {
    if constexpr (KMX) {   /* ds41_index_score_wm_kernel<.., MX = true>'s unpack of this lane's half, word for word */
        const unsigned char* pb = (const unsigned char*)(kp ? kp : kDsZeroKey);
        const uint4 c0 = *(const uint4*)(pb + 32 * hf), c1 = *(const uint4*)(pb + 32 * hf + 16);
        const uint32_t e0 = pb[64 + 2 * hf], e1 = pb[64 + 2 * hf + 1];
        const uint32_t cw[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
        const float s0 = ds_mx4_scale(e0), s1 = ds_mx4_scale(e1);
#pragma unroll
        for (int i = 0; i < 8; ++i) kb[i] = ds_mx4_unpack8_fast(cw[i], i < 4 ? s0 : s1);
    } else {               /* ... its bf16 keys' read */
        const uint16_t* pk = (kp ? kp : kDsZeroKey) + 64 * hf;
#pragma unroll
        for (int i = 0; i < 8; ++i) kb[i] = *(const uint4*)(pk + 8 * i);
    }
}

/* lever IX-LDSM's tile loop over one row's span: UNI reads the staged keys (kl / kmap), else each tile's keys from the cache as the
 * WMMA form does; the rest is ds41_index_score_wm_kernel<HT, false, 1, KMX>'s loop body, instruction for instruction in order. */
template <int HT, bool KMX, bool REVK, bool UNI>
__device__ __forceinline__ void ds_iwm_row(const DsScoreArgs& a, float* srow, long jb, long jend, long reach, long dead, int sr, int lane,
                                           int hf, const uint4 (&qf)[HT][8], const float (&wh)[HT][8], const uint4* kl,
                                           const unsigned char* kmap) {
    constexpr int KP = kIwLdsPad;
    for (long j0 = jb; j0 < jend; j0 += 16) {
        if (j0 >= reach) {                           /* wave-uniform: the rest is past the row */
            if (!a.ni)
                for (long j = j0 + lane; j < jend; j += 32) srow[j * a.scs] = -kDsInf;
            break;
        }
        const long j = j0 + (lane & 15);
        bool live = j < jend && j < reach;
        uint4 kb[8];
        if constexpr (UNI) {
            const int el = (int)(j0 - jb) + (lane & 15);
#pragma unroll
            for (int i = 0; i < 8; ++i) kb[i] = kl[el * KP + 8 * hf + i];
            live = live && kmap[el] != 0;
        } else {
            const uint16_t* kp = live ? ds_iw_key(a, sr, j) : nullptr;
            ds_iwm_load<KMX>(kp, hf, kb);
            live = live && kp != nullptr;
        }
        ds_v8f d[HT];
#pragma unroll
        for (int t = 0; t < HT; ++t) {
            d[t] = (ds_v8f)(0.0f);
#pragma unroll
            for (int ii = 0; ii < 8; ++ii) {
                const int i = REVK ? 7 - ii : ii;
                d[t] = ds_wmma(qf[t][i], kb[i], d[t]);
            }
        }
        /* heads 0-7 in lane L, 8-15 in L^16, then 16-23 back in L and 24-31 in L^16 */
        float acc = 0.0f;
#pragma unroll
        for (int t = 0; t < HT; ++t) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                if (t + half > 0) acc = ds_xor16(acc);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float dot = ds_rbf<1>(d[t][e]);
                    acc = acc + ds_rbf<1>((dot < 0.0f ? 0.0f : dot) * wh[t][e]);
                }
            }
        }
        if (hf == 1 && j < jend && !(a.ni && j >= dead)) srow[j * a.scs] = live ? ds_rbf<1>(acc) : -kDsInf;
    }
}

template <int HT, bool KMX, int EB, bool REVK, bool ONE>   /* ONE: the pass holds one sequence (S == 1): every workgroup stages,
                                                             no per-row key path compiled (fewer VGPRs) */
__global__ __launch_bounds__(256) void ds41_index_score_ldsm_kernel(DsScoreArgs a) { R4D_IKA_ENTRY();
    constexpr int DM = 128, RPW = kIwLdsRows, KP = kIwLdsPad;
    static_assert(EB % 16 == 0 && EB <= 128, "a span is whole 16-entry tiles, staged by one pass of 128 thread pairs");
    __shared__ uint4 kl[EB * KP];
    __shared__ unsigned char kmap[EB];
    __shared__ long s_reach[8 * RPW];
    __shared__ int s_seq[8 * RPW];
    const int lane = threadIdx.x & 31, hf = lane >> 4;
    const int wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const long g0 = (long)blockIdx.y * 8 * RPW;
    if (threadIdx.x < 8 * RPW) {
        const long m = g0 + threadIdx.x;
        const long rc = m < a.M && m < a.Mv ? ((long)a.pos[m * a.ps] + 1) / a.ratio : 0;
        s_reach[threadIdx.x] = rc;
        s_seq[threadIdx.x] = rc > 0 ? (ONE ? 0 : ds_seq_of_row(a.cu, a.cs, a.S, a.row0 + m)) : -1;
    }
    __syncthreads();
    long rwg = 0;
    int s = -1;
    bool uni = true;
    for (int i = 0; i < 8 * RPW; ++i) {
        rwg = s_reach[i] > rwg ? s_reach[i] : rwg;
        if (s_seq[i] >= 0) {
            if (s < 0) s = s_seq[i];
            else if (s_seq[i] != s) uni = false;
        }
    }
    uni = ONE || __builtin_amdgcn_readfirstlane((int)uni) != 0;   /* the same in every lane: a scalar branch below */
    const long jb = (long)blockIdx.x * EB;
    const long jend = jb + EB < (long)a.C ? jb + EB : (long)a.C;
    const long mb = g0 + (long)wave * RPW;
    if (jb >= rwg) {                                 /* workgroup-uniform: every row past this span */
        if (!a.ni)
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const long m = mb + r;
                if (m >= a.M) continue;
                float* srow = a.sc + m * a.sr;
                for (long j = jb + lane; j < jend; j += 32) srow[j * a.scs] = -kDsInf;
            }
        return;
    }
    if (uni) {                                       /* workgroup-uniform: stage the span's keys, a thread pair a key */
        const int e = (int)threadIdx.x >> 1, h2 = threadIdx.x & 1;
        if (e < EB) {
            const long j = jb + e;
            const uint16_t* kp = j < jend && j < rwg ? ds_iw_key(a, s, j) : nullptr;
            uint4 kb[8];
            ds_iwm_load<KMX>(kp, h2, kb);
#pragma unroll
            for (int i = 0; i < 8; ++i) kl[e * KP + 8 * h2 + i] = kb[i];
            if (h2 == 0) kmap[e] = kp ? 1 : 0;
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        const long m = mb + r;
        if (m >= a.M) continue;                      /* wave-uniform */
        float* srow = a.sc + m * a.sr;
        const long reach = s_reach[wave * RPW + r];
        if (jb >= reach) {
            if (!a.ni)
                for (long j = jb + lane; j < jend; j += 32) srow[j * a.scs] = -kDsInf;
            continue;
        }
        const long dead = a.ni == 2 ? reach - 1 : reach;
        const int sr = ONE || uni ? s : ds_seq_of_row(a.cu, a.cs, a.S, a.row0 + m);
        uint4 qf[HT][8];
        float wh[HT][8];
#pragma unroll
        for (int t = 0; t < HT; ++t) {
            const int h = t * 16 + (lane & 15);
            const uint16_t* qp = a.q + m * a.qr + (long)(h < a.H ? h : 0) * DM + 64 * hf;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qf[t][i] = *(const uint4*)(qp + 8 * i);
                if (h >= a.H) qf[t][i] = make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int hh = t * 16 + 8 * hf + e;
                wh[t][e] = hh < a.H ? ds_rbf<1>(ds_bf(a.w[m * a.wr + (long)hh * a.wc]) * a.wscale) : 0.0f;
            }
        }
        /* the tile loop in two instantiations, so the staged one carries no global-key path (uni is workgroup-uniform) */
        if constexpr (ONE) ds_iwm_row<HT, KMX, REVK, true>(a, srow, jb, jend, reach, dead, sr, lane, hf, qf, wh, kl, kmap);
        else if (uni) ds_iwm_row<HT, KMX, REVK, true>(a, srow, jb, jend, reach, dead, sr, lane, hf, qf, wh, kl, kmap);
        else ds_iwm_row<HT, KMX, REVK, false>(a, srow, jb, jend, reach, dead, sr, lane, hf, qf, wh, kl, kmap);
    }
}

/* ================================================================== entry_store, mxfp4 */
/* entry_store's format mxfp4: one thread a value, a wave a 32-value block, a workgroup a row (n / 32
 * waves): the block's ue8m0 scale by quant_roundtrip's rule from its amax, the e2m1 codes of v /
 * scale (exact for a power of two), two a byte, then the scale bytes and the zero pad (layout above
 * ds_mx4_bytes). */
/* KVIX: `res` non-null -- `cache` is a host-backed index group's slot pool and `host` its mirror rows: the entry is written to the
 * mirror row of block pg always and to slot res[pg] when the block is resident (the same bytes); `blocks` is the id space. */
__global__ __launch_bounds__(1024) void ds41_entry_store_mx4_kernel(const uint16_t* x, long xp, const int32_t* page,
                                                                    long pgs, unsigned char* cache, long blocks,
                                                                    int n, long W, const int32_t* res = nullptr,
                                                                    unsigned char* host = nullptr) { R4D_IKA_ENTRY();
    const int lane = threadIdx.x & 31, b = threadIdx.x >> 5;
    const int bytes = ds_mx4_bytes(n);
    for (long w = blockIdx.x; w < W; w += gridDim.x) {
        const long pg = page[w * pgs];
        if (pg < 0 || pg >= blocks) continue;        /* block-uniform */
        const float v = ds_bf(x[w * xp + (long)b * 32 + lane]);
        float am = v < 0.0f ? -v : v;
        am = am == am ? am : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float t = __shfl_xor(am, o);
            am = t > am ? t : am;
        }
        am = am > 6.0f * 0x1p-126f ? am : 6.0f * 0x1p-126f;
        const uint32_t u = __builtin_bit_cast(uint32_t, am * (1.0f / 6.0f));
        const int k = (int)((u >> 23) & 0xffu) - 127 + ((u & 0x7fffffu) ? 1 : 0);
        const float scale = __builtin_bit_cast(float, (uint32_t)(k + 127) << 23);
        const uint32_t c = ds_e2m1_code(v / scale);
        const uint32_t co = (uint32_t)__shfl_xor((int)c, 1);
        unsigned char* e = cache + pg * (long)bytes;
        unsigned char* e2 = nullptr;
        if (res) {   /* KVIX: the mirror always, the slot when resident */
            const int sl = res[pg];
            e = sl >= 0 ? cache + (long)sl * (long)bytes : nullptr;
            e2 = host + pg * (long)bytes;
        }
        if (e) {
            if (!(lane & 1)) e[b * 16 + lane / 2] = (unsigned char)(c | (co << 4));
            if (lane == 0) e[n / 2 + b] = (unsigned char)(k + 127);
            if (b == 0 && n / 2 + n / 32 + lane < bytes) e[n / 2 + n / 32 + lane] = 0;
        }
        if (e2) {
            if (!(lane & 1)) e2[b * 16 + lane / 2] = (unsigned char)(c | (co << 4));
            if (lane == 0) e2[n / 2 + b] = (unsigned char)(k + 127);
            if (b == 0 && n / 2 + n / 32 + lane < bytes) e2[n / 2 + n / 32 + lane] = 0;
        }
    }
}

/* ================================================================== entry_store, nvfp4 */
/* entry_store's format nvfp4: one thread a value, sixteen lanes a block (n / 16 blocks, n threads a
 * workgroup, a workgroup a row). The block's scale: among amax / c (c = 6, 4, 3, 2, 1.5, 1, 0.5) the
 * first that is an e4m3 value and gives every value of the block back bit for bit (ds_nv4_bf16 of
 * its code); none (a block quant_roundtrip did not produce) -> the rule's fp8(max(amax, 6 x 2^-9) /
 * 6), lossy. Then the codes (e2m1 of v / scale), two a byte, the scale bytes, the zero pad. */
/* KVRAM: `res` non-null -- `cache` is a host-backed group's slot pool and `host` its mirror rows: the entry is written to
 * the mirror row of block pg always and to slot res[pg] when the block is resident (the same bytes); `blocks` is the
 * id space. tp8 loop D136 (lever KMS, RADIANCE_KVRAM_STORE16=1, `wide`): the mirror row is built in LDS and written with
 * one 16-byte store a thread (ds_nv4_bytes(n) / 16 of them: 18 at n 512) instead of one byte store a thread a byte (~300
 * byte-wide writes over the link an entry) -- the same bytes at the same addresses (the row is 16-byte aligned: the mirror
 * is block-id addressed in rows of ds_nv4_bytes(n), a multiple of 16, from a pinned base). */
__global__ __launch_bounds__(1024) void ds41_entry_store_nv4_kernel(const uint16_t* x, long xp, const int32_t* page,
                                                                    long pgs, unsigned char* cache, long blocks,
                                                                    int n, long W, const int32_t* res = nullptr,
                                                                    unsigned char* host = nullptr, int wide = 0) { R4D_IKA_ENTRY();
    __shared__ uint4 kms[(1024 / 2 + 1024 / 16 + 15) / 16];   /* tp8 loop D136: one mirror row (<= ds_nv4_bytes(1024) = 576 B) */
    const int lane = threadIdx.x & 31, i = threadIdx.x, blk = i >> 4;
    const int bytes = ds_nv4_bytes(n);
    const unsigned half = (lane & 16) ? 0xffff0000u : 0x0000ffffu;
    const float kCand[7] = { 6.0f, 4.0f, 3.0f, 2.0f, 1.5f, 1.0f, 0.5f };
    for (long w = blockIdx.x; w < W; w += gridDim.x) {
        const long pg = page[w * pgs];
        if (pg < 0 || pg >= blocks) continue;        /* block-uniform */
        const uint32_t bits = x[w * xp + i];
        const float v = ds_bf((uint16_t)bits);
        float am = v < 0.0f ? -v : v;
        am = am == am ? am : 0.0f;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            const float t = __shfl_xor(am, o);
            am = t > am ? t : am;
        }
        uint32_t sb = ds_f32_e4m3((am > 6.0f * 0x1p-9f ? am : 6.0f * 0x1p-9f) / 6.0f);   /* the rule */
        bool found = am == 0.0f;
#pragma unroll
        for (int c = 0; c < 7; ++c) {
            const float sc = am / kCand[c];
            const uint32_t b8 = ds_f32_e4m3(sc);
            const bool exact = am > 0.0f && ds_e4m3_f32(b8) == sc;
            const bool ok = exact && ds_nv4_bf16(ds_e2m1_code(v / sc), sc) == bits;
            const unsigned all = (unsigned)__builtin_amdgcn_ballot_w32(ok) & half;
            if (!found && all == half) { found = true; sb = b8; }
        }
        const float scale = ds_e4m3_f32(sb);
        const float q = v / scale;
        const uint32_t c = ds_e2m1_code(q != q ? q : (q > 6.0f ? 6.0f : (q < -6.0f ? -6.0f : q)));
        const uint32_t co = (uint32_t)__shfl_xor((int)c, 1);
        unsigned char* e = cache + pg * (long)bytes;
        unsigned char* e2 = nullptr;
        if (res) {   /* KVRAM: the mirror always, the slot when resident */
            const int sl = res[pg];
            e = sl >= 0 ? cache + (long)sl * (long)bytes : nullptr;
            e2 = host + pg * (long)bytes;
        }
        if (e) {
            if (!(lane & 1)) e[i / 2] = (unsigned char)(c | (co << 4));
            if ((lane & 15) == 0) e[n / 2 + blk] = (unsigned char)sb;
            if (i < bytes - n / 2 - n / 16) e[n / 2 + n / 16 + i] = 0;
        }
        if (e2 && wide) {   /* tp8 loop D136 (KMS): the row in LDS, then 16-byte stores (e2 is block-uniform: res and pg are) */
            unsigned char* r8 = (unsigned char*)kms;
            if (!(lane & 1)) r8[i / 2] = (unsigned char)(c | (co << 4));
            if ((lane & 15) == 0) r8[n / 2 + blk] = (unsigned char)sb;
            if (i < bytes - n / 2 - n / 16) r8[n / 2 + n / 16 + i] = 0;
            __syncthreads();
            if (i < bytes / 16) ((uint4*)e2)[i] = kms[i];
            __syncthreads();   /* the next row of this workgroup rewrites kms */
        } else if (e2) {
            if (!(lane & 1)) e2[i / 2] = (unsigned char)(c | (co << 4));
            if ((lane & 15) == 0) e2[n / 2 + blk] = (unsigned char)sb;
            if (i < bytes - n / 2 - n / 16) e2[n / 2 + n / 16 + i] = 0;
        }
    }
}

/* ================================================================== launch shims */
/* Linear addressing of an index operand: rank 1 by its stride, anything else only if dense. */
long lin_stride(const RadTensor& t) {
    if (t.rank == 1) return (long)t.stride[0];
    return r4d_contig(&t) ? 1 : -1;
}

bool aligned(const void* p, unsigned bytes) { return ((uintptr_t)p & (uintptr_t)(bytes - 1)) == 0; }

constexpr int kDsChunk = 8192;                       /* index_topk's split: positions a chunk */
constexpr int kDsSplitRows = 16;                     /* ... at up to this many rows */
constexpr int kDsSplitMinChunks = 4;                 /* ... over at least this many chunks */
constexpr int kDsSplitMaxK = 2048;

/* index_candidates' keep words a row: a bit a block of `block` positions over `width`. */
long long keep_words(long long width, long long block) {
    return block < 1 || width < 1 ? 0 : ((width + block - 1) / block + 31) / 32;
}

/* The split's scratch: candidates [rows][nch][K] u64, counts [rows][nch] i32, used chunks [rows] i32. */
int64_t topk_split_bytes(long rows, long C, long K) {
    const long nch = (C + kDsChunk - 1) / kDsChunk;
    if (rows < 1 || nch < kDsSplitMinChunks || K < 1 || K > kDsSplitMaxK) return 0;
    return (int64_t)rows * nch * K * 8 + (int64_t)rows * nch * 4 + (int64_t)rows * 4 + 16;
}

/* Levers IX-LDSR2 / IX-NI (ds41-int9b): libr4d's fn4 switches ix_lds and ix_ni (rad_fn4_* in r4d_ds41_ggml.hip), each
 * 0 / 1, the start value RADIANCE_DS41_IX_LDS / RADIANCE_DS41_IX_NI = 1 (anything else or unset: 0); read at each launch.
 * Their counters (rad_ix_stats, every rank's launches summed; a recorded pass counts when it is recorded): LDS-form
 * launches and their rows, index_score launches under ix_ni, index_candidates launches under ix_ni. g_ix_mut: the
 * selftest's mutation controls (r4d_i9b_mutate 3 / 4 / 5 / 6), never set in production. */
int ix_env(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] == '1' && !e[1] ? 1 : 0;
}
/* ix_lds's start value: RADIANCE_DS41_IX_LDS = 1 (as before), 2 or 3 (lever IXW below: bit 1), 4 .. 7 (lever BFR, tp8 loop
 * P38: bit 2), 8 .. 15 (lever MXU, tp8 loop LC5 (a): bit 3), 16 .. 63 (lever IX-LDSM, tp8 loop R94: bits 4 / 5), 64 .. 127
 * (lever TK2, tp8 loop P99: bit 6, index_topk); anything else 0 (a value of one to three decimal digits, as before for
 * 0 .. 63). */
int ix_lds_env() {
    const char* e = std::getenv("RADIANCE_DS41_IX_LDS");
    if (!e || !e[0]) return 0;
    if (e[0] >= '1' && e[0] <= '9' && !e[1]) return e[0] - '0';
    if (e[0] >= '1' && e[0] <= '9' && e[1] >= '0' && e[1] <= '9' && !e[2]) return 10 * (e[0] - '0') + (e[1] - '0');
    if (e[0] == '1' && e[1] >= '0' && e[1] <= '2' && e[2] >= '0' && e[2] <= '9' && !e[3]) {
        const int v = 100 + 10 * (e[1] - '0') + (e[2] - '0');
        return v <= 127 ? v : 0;
    }
    return 0;
}
std::atomic<int> g_ix_lds{-1}, g_ix_ni{-1}, g_ix_mut{0};
std::atomic<long long> g_ix_lds_launch{0}, g_ix_lds_rows{0}, g_ix_ni_launch{0}, g_ix_ni_cand{0}, g_ix_bfr_launch{0},
    g_ix_mxu_launch{0}, g_ix_ldsm_launch{0}, g_ix_tk2_launch{0};   /* tk2: lever TK2 (tp8 loop P99) */
int ix_lds_on() {
    int v = g_ix_lds.load(std::memory_order_relaxed);
    if (v < 0) {
        int unread = -1;
        g_ix_lds.compare_exchange_strong(unread, ix_lds_env());
        v = g_ix_lds.load(std::memory_order_relaxed);
    }
    return v;
}
int ix_ni_on() {
    int v = g_ix_ni.load(std::memory_order_relaxed);
    if (v < 0) {
        int unread = -1;
        g_ix_ni.compare_exchange_strong(unread, ix_env("RADIANCE_DS41_IX_NI"));
        v = g_ix_ni.load(std::memory_order_relaxed);
    }
    return v;
}

int index_score_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7 || !a->t) return RAD_E_INVAL;
    const RadTensor &q = a->t[0], &w = a->t[1], &kc = a->t[2], &bt = a->t[3];
    const RadTensor &pos = a->t[4], &cu = a->t[5], &sc = a->t[6];
    const long long H = r4d_geti_or(a, "heads", 0), Dm = r4d_geti_or(a, "dim", 0);
    const long long ratio = r4d_geti_or(a, "ratio", 0);
    const long long part = r4d_geti_or(a, "row_part", -1);
    const long long block = r4d_geti_or(a, "block", 0);
    const float wscale = (float)r4d_getf(a, "wscale", 0.0);
    for (int i = 0; i < 7; ++i)
        if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);
    const RadTensor* keep = a->n_t > 7 && a->t[7].data ? &a->t[7] : nullptr;
    /* key_format: bf16 (Dm values an entry) or mxfp4 (ds_mx4_bytes(Dm) bytes an entry, unpacked to the
     * same bf16); an entry is `ratio` slots of the cache's last extent either way. */
    const char* kf = r4d_gets(a, "key_format");
    const bool kmx = kf && !std::strcmp(kf, "mxfp4");
    if (kf && !kmx && std::strcmp(kf, "bf16")) return R4D_NO(RAD_E_UNSUPPORTED);
    const long kslots = kmx ? (long)ds_mx4_bytes((int)Dm) / 2 : (long)Dm;
    if (H < 1 || Dm < 1 || ratio < 1 || Dm % ratio || !std::isfinite(wscale) || q.rank != 2 ||
        q.shape[0] < 1 || q.shape[1] != H * Dm || w.rank != 2 || w.shape[0] != q.shape[0] ||
        w.shape[1] != H || kc.rank != 4 || kc.shape[1] != 1 || kc.shape[3] * ratio != kslots ||
        kc.shape[2] % ratio || bt.rank != 2 || r4d_numel(&pos) != q.shape[0] || r4d_numel(&cu) < 2 ||
        sc.rank != 2 || sc.shape[0] < 1 || (part < 0 && sc.shape[0] != q.shape[0]) || sc.shape[1] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (q.dtype != RAD_BF16 || w.dtype != RAD_BF16 || kc.dtype != RAD_BF16 || bt.dtype != RAD_I32 ||
        pos.dtype != RAD_I32 || cu.dtype != RAD_I32 || sc.dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    /* This row: 128-wide keys read 16 bytes at a time, q read as bf16 pairs. */
    if (Dm != 128 || ratio > 16) return R4D_NO(RAD_E_UNSUPPORTED);
    const long ps = lin_stride(pos), cs = lin_stride(cu);
    if (ps < 0 || cs < 0 || q.stride[1] != 1 || (q.stride[0] & 1) || !aligned(q.data, 4) ||
        !aligned(kc.data, 16) || q.shape[0] > INT_MAX || sc.shape[1] > INT_MAX / 2 ||
        r4d_numel(&cu) - 1 > INT_MAX || bt.shape[1] > INT_MAX || H > INT_MAX / 128)
        return R4D_NO(RAD_E_SHAPE);
    if (sc.shape[0] > INT_MAX || (part > 0 && part > (long long)INT_MAX)) return R4D_NO(RAD_E_SHAPE);
    /* A run (row_part p) scores step rows [p R, p R + R), R the score's rows: q, w and pos are read
     * from row p R on; the rows the step does not hold score -inf. */
    const long row0 = part > 0 ? (long)part * (long)sc.shape[0] : 0;
    const long Mv = row0 < (long)q.shape[0]
                        ? ((long)q.shape[0] - row0 < (long)sc.shape[0] ? (long)q.shape[0] - row0
                                                                       : (long)sc.shape[0])
                        : 0;
    const long r0 = Mv > 0 ? row0 : 0;               /* no pointer past the operands */
    /* keep: a row for each row the run holds (at most the score's), keep_words over its width. */
    if (keep && (block < 1 || block > INT_MAX || keep->rank != 2 || keep->dtype != RAD_I32 ||
                 keep->shape[0] < Mv || keep->shape[0] > sc.shape[0] ||
                 keep->shape[1] != keep_words(sc.shape[1], block) || keep->stride[1] < 1))
        return R4D_NO(RAD_E_SHAPE);
    DsScoreArgs s{};
    s.q = (const uint16_t*)q.data + r0 * (long)q.stride[0];
    s.w = (const uint16_t*)w.data + r0 * (long)w.stride[0];
    s.kc = (const uint16_t*)kc.data;
    s.bt = (const int*)bt.data;
    s.pos = (const int*)pos.data + r0 * ps;
    s.cu = (const int*)cu.data;
    s.sc = (float*)sc.data;
    s.row0 = row0;
    s.qr = (long)q.stride[0];
    s.wr = (long)w.stride[0];
    s.wc = (long)w.stride[1];
    s.btr = (long)bt.stride[0];
    s.btc = (long)bt.stride[1];
    s.nblk = (long)kc.shape[0];
    s.ps = ps;
    s.cs = cs;
    s.sr = (long)sc.stride[0];
    s.scs = (long)sc.stride[1];
    s.nbt = (int)bt.shape[1];
    s.S = (int)(r4d_numel(&cu) - 1);
    s.M = (int)sc.shape[0];
    s.Mv = (int)Mv;
    s.C = (int)sc.shape[1];
    s.H = (int)H;
    s.ratio = (int)ratio;
    s.cbs = (int)kc.shape[2];
    s.slot = (int)kc.shape[3];
    s.kmx = kmx ? 1 : 0;
    s.kres = nullptr;
    s.khost = nullptr;
    if (const R4dKvHb* hb = r4d_kvhb_find(kc.data)) {   /* KVIX: a host-backed index group's slot pool */
        if (hb->row != (long)kc.shape[1] * (long)kc.shape[2] * (long)kc.shape[3] * 2) return R4D_NO(RAD_E_SHAPE);
        s.kres = hb->res;
        s.khost = hb->host;
        s.nblk = hb->n_blocks;
    }
    s.wscale = wscale;
    s.keep = keep ? (const int*)keep->data : nullptr;
    s.kr = keep ? (long)keep->stride[0] : 0;
    s.kcs = keep ? (long)keep->stride[1] : 0;
    s.block = keep ? (int)block : 1;
    s.bshift = -1;
    for (int sh = 0; sh < 31; ++sh)
        if ((1LL << sh) == (long long)s.block) s.bshift = sh;
    const int mut = g_ix_mut.load(std::memory_order_relaxed);
    s.ni = ix_ni_on() > 0 ? (mut == 4 ? 2 : 1) : 0;
    if (s.ni) g_ix_ni_launch.fetch_add(1, std::memory_order_relaxed);
    /* Prefill heights on WMMA (up to 32 heads, 16-byte q rows); the decode band on the scalar
     * kernel below (libref's bits). The form is picked by the pass height alone, with or without
     * keep, so a kept entry's score is the unrestricted op's.
     * Lever IXW (DRAFTER track round 21, fn4 ix_lds bit 1 = values 2 / 3): the decode band (<= kWmRows rows: decode,
     * speculative verify, the 64-row band's pieces) takes the same WMMA forms (a wave a row, only the dot's summation order
     * differs from libref): rule B -- a row's score is then the one the prefill heights give the same row, whatever the pass
     * height, the rows beside it or keep (deterministic and batch-invariant against its own reference, not the scalar bits).
     * One card (tools/dbench/ibench --wm 1, read-cold): 48 rows (16 x 3) at 2.4k positions 179.5 -> 61.3 us, 32 rows 122.4
     * -> 36.5, 48 rows at 1.2k 105.7 -> 33.5. Bit 0 (the LDS form) stays at prefill heights. */
    const int ixl = ix_lds_on();
    if ((s.M > kWmRows || (ixl & 2)) && H <= 32 && s.qr % 8 == 0 && aligned(s.q, 16) &&
        (s.M + 7) / 8 <= 65535) {
        /* lever IX-LDSM (ix_lds bit 4, tp8 loop R94): with BFR (bit 2) and, over MXFP4 keys, MXU (bit 3) set, the LDS form of the
         * WMMA form those bits pick at the prefill heights without keep -- the same bits (ds41_index_score_ldsm_kernel); bit 5:
         * 64-entry spans. It counts as an LDS-form launch (rad_ix_stats [0] / [1]) and in [6]. BFR's mutation 6 stays on the
         * WMMA form; mutation 3 reverses its chain (tests only). */
        if (!keep && (ixl & 16) && (ixl & 4) && (!s.kmx || (ixl & 8)) && mut != 6 && s.M > kWmRows &&
            (s.M + 8 * kIwLdsRows - 1) / (8 * kIwLdsRows) <= 65535) {
            g_ix_lds_launch.fetch_add(1, std::memory_order_relaxed);
            g_ix_lds_rows.fetch_add(s.Mv, std::memory_order_relaxed);
            g_ix_ldsm_launch.fetch_add(1, std::memory_order_relaxed);
            const bool e64 = (ixl & 32) != 0, one = s.S == 1;   /* one: every row of the pass is of sequence 0 */
            const unsigned gy = (unsigned)((s.M + 8 * kIwLdsRows - 1) / (8 * kIwLdsRows));
            const dim3 grid((unsigned)((s.C + (e64 ? 64 : kIwEB) - 1) / (e64 ? 64 : kIwEB)), gy);
#define R4D_LDSM(HT_, KMX_, EB_, REVK_)                                                                                      \
    (one ? R4D_EMIT(stream, (ds41_index_score_ldsm_kernel<HT_, KMX_, EB_, REVK_, true>), grid, dim3(256), 0u, s)            \
         : R4D_EMIT(stream, (ds41_index_score_ldsm_kernel<HT_, KMX_, EB_, REVK_, false>), grid, dim3(256), 0u, s))
            if (mut == 3 && H > 16 && !e64) {
                if (s.kmx) return R4D_LDSM(2, true, kIwEB, true);
                return R4D_LDSM(2, false, kIwEB, true);
            }
            if (s.kmx) {
                if (H > 16) {
                    if (e64) return R4D_LDSM(2, true, 64, false);
                    return R4D_LDSM(2, true, kIwEB, false);
                }
                if (e64) return R4D_LDSM(1, true, 64, false);
                return R4D_LDSM(1, true, kIwEB, false);
            }
            if (H > 16) {
                if (e64) return R4D_LDSM(2, false, 64, false);
                return R4D_LDSM(2, false, kIwEB, false);
            }
            if (e64) return R4D_LDSM(1, false, 64, false);
            return R4D_LDSM(1, false, kIwEB, false);
#undef R4D_LDSM
        }
        /* lever IX-LDSR2 (ix_lds bit 0): the LDS form, without keep, over MXFP4 keys -- the same bits */
        if (!keep && s.kmx && (ixl & 1) && s.M > kWmRows && (s.M + 8 * kIwLdsRows - 1) / (8 * kIwLdsRows) <= 65535) {
            g_ix_lds_launch.fetch_add(1, std::memory_order_relaxed);
            g_ix_lds_rows.fetch_add(s.Mv, std::memory_order_relaxed);
            const dim3 grid((unsigned)((s.C + kIwEB - 1) / kIwEB), (unsigned)((s.M + 8 * kIwLdsRows - 1) / (8 * kIwLdsRows)));
            if (mut == 3) {
                if (H > 16) return R4D_EMIT(stream, (ds41_index_score_lds_kernel<2, true>), grid, dim3(256), 0u, s);
                return R4D_EMIT(stream, (ds41_index_score_lds_kernel<1, true>), grid, dim3(256), 0u, s);
            }
            if (H > 16) return R4D_EMIT(stream, (ds41_index_score_lds_kernel<2, false>), grid, dim3(256), 0u, s);
            return R4D_EMIT(stream, (ds41_index_score_lds_kernel<1, false>), grid, dim3(256), 0u, s);
        }
        /* tp8 loop P38 (lever BFR, ix_lds bit 2 = values 4-7): the WMMA forms with every rounding as a select (ds_rbf<1>: the
         * same bits); mutation 6 (tests only, 32-head forms): an infinity rounded as a NaN. */
        const int bfr = (ixl & 4) ? (mut == 6 && H > 16 ? 2 : 1) : 0;
        if (bfr) g_ix_bfr_launch.fetch_add(1, std::memory_order_relaxed);
        /* tp8 loop LC5 (a), lever MXU (ix_lds bit 3 = values 8-15): over MXFP4 keys the same forms with the branch-free unpack
         * (ds_mx4_unpack8_fast: the same bf16 keys, so the same scores); bf16 keys and BFR's mutation 6 as without the bit. */
        const bool mxu = s.kmx && (ixl & 8) && bfr != 2;
        if (mxu) g_ix_mxu_launch.fetch_add(1, std::memory_order_relaxed);
        if (keep) {
            const dim3 grid((unsigned)((s.C + kIwKeepEB - 1) / kIwKeepEB), (unsigned)((s.M + 7) / 8));
            if (mxu) {
                if (H > 16) {
                    if (bfr) return R4D_EMIT(stream, (ds41_index_score_wm_kernel<2, true, 1, true>), grid, dim3(256), 0u, s);
                    return R4D_EMIT(stream, (ds41_index_score_wm_kernel<2, true, 0, true>), grid, dim3(256), 0u, s);
                }
                if (bfr) return R4D_EMIT(stream, (ds41_index_score_wm_kernel<1, true, 1, true>), grid, dim3(256), 0u, s);
                return R4D_EMIT(stream, (ds41_index_score_wm_kernel<1, true, 0, true>), grid, dim3(256), 0u, s);
            }
            if (H > 16) {
                if (bfr == 2) return R4D_EMIT(stream, (ds41_index_score_wm_kernel<2, true, 2>), grid, dim3(256), 0u, s);
                if (bfr) return R4D_EMIT(stream, (ds41_index_score_wm_kernel<2, true, 1>), grid, dim3(256), 0u, s);
                return R4D_EMIT(stream, (ds41_index_score_wm_kernel<2, true>), grid, dim3(256), 0u, s);
            }
            if (bfr) return R4D_EMIT(stream, (ds41_index_score_wm_kernel<1, true, 1>), grid, dim3(256), 0u, s);
            return R4D_EMIT(stream, (ds41_index_score_wm_kernel<1, true>), grid, dim3(256), 0u, s);
        }
        const dim3 grid((unsigned)((s.C + kIwEB - 1) / kIwEB), (unsigned)((s.M + 7) / 8));
        if (mxu) {
            if (H > 16) {
                if (bfr) return R4D_EMIT(stream, (ds41_index_score_wm_kernel<2, false, 1, true>), grid, dim3(256), 0u, s);
                return R4D_EMIT(stream, (ds41_index_score_wm_kernel<2, false, 0, true>), grid, dim3(256), 0u, s);
            }
            if (bfr) return R4D_EMIT(stream, (ds41_index_score_wm_kernel<1, false, 1, true>), grid, dim3(256), 0u, s);
            return R4D_EMIT(stream, (ds41_index_score_wm_kernel<1, false, 0, true>), grid, dim3(256), 0u, s);
        }
        if (H > 16) {
            if (bfr == 2) return R4D_EMIT(stream, (ds41_index_score_wm_kernel<2, false, 2>), grid, dim3(256), 0u, s);
            if (bfr) return R4D_EMIT(stream, (ds41_index_score_wm_kernel<2, false, 1>), grid, dim3(256), 0u, s);
            return R4D_EMIT(stream, (ds41_index_score_wm_kernel<2, false>), grid, dim3(256), 0u, s);
        }
        if (bfr) return R4D_EMIT(stream, (ds41_index_score_wm_kernel<1, false, 1>), grid, dim3(256), 0u, s);
        return R4D_EMIT(stream, (ds41_index_score_wm_kernel<1, false>), grid, dim3(256), 0u, s);
    }
    /* Head split: more workgroups while the grid is short of the card. The head sum is closed in
     * head order either way, so every split gives the same bits. With keep the work is a row's kept
     * positions (kDsKeptEst expected), not its width. */
    const long cw = keep ? (s.C < kDsKeptEst ? (long)s.C : kDsKeptEst) : (long)s.C;
    int HS = 1;
    while (HS < (keep ? 4 : 8) && HS * 2 <= H && (cw * HS * 2 + 255) / 256 * s.M <= 1024 &&
           (long)H * (256 / (HS * 2)) * 4 <= 32768)
        HS *= 2;
    const unsigned gy = (unsigned)(s.M < 65535 ? s.M : 65535);
    const int epb = 256 / HS;
    const dim3 grid((unsigned)((cw + epb - 1) / epb), gy);
    const uint32_t lds = HS > 1 ? (uint32_t)(H * epb * 4) : 0u;
    if (keep) switch (HS) {
        case 1: return R4D_EMIT(stream, ds41_index_score_kept_kernel<1>, grid, dim3(256), lds, s);
        case 2: return R4D_EMIT(stream, ds41_index_score_kept_kernel<2>, grid, dim3(256), lds, s);
        default: return R4D_EMIT(stream, ds41_index_score_kept_kernel<4>, grid, dim3(256), lds, s);
    }
    switch (HS) {
        case 1: return R4D_EMIT(stream, ds41_index_score_kernel<1>, grid, dim3(256), lds, s);
        case 2: return R4D_EMIT(stream, ds41_index_score_kernel<2>, grid, dim3(256), lds, s);
        case 4: return R4D_EMIT(stream, ds41_index_score_kernel<4>, grid, dim3(256), lds, s);
        default: return R4D_EMIT(stream, ds41_index_score_kernel<8>, grid, dim3(256), lds, s);
    }
}

int index_candidates_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t) return RAD_E_INVAL;
    const RadTensor &sc = a->t[0], &pos = a->t[1], &keep = a->t[2];
    const long long block = r4d_geti_or(a, "block", 0), kb = r4d_geti_or(a, "topk_blocks", 0);
    const long long ratio = r4d_geti_or(a, "ratio", 0);
    if (!sc.data || !pos.data || !keep.data) return R4D_NO(RAD_E_INVAL);
    if (block < 1 || kb < 1 || ratio < 1 || sc.rank != 2 || sc.shape[0] < 1 || sc.shape[1] < 1 ||
        r4d_numel(&pos) != sc.shape[0] || keep.rank != 2 || keep.shape[0] != sc.shape[0] ||
        keep.shape[1] != keep_words(sc.shape[1], block))
        return R4D_NO(RAD_E_SHAPE);
    if (sc.dtype != RAD_F32 || pos.dtype != RAD_I32 || keep.dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    const long ps = lin_stride(pos);
    if (ps < 0 || sc.shape[0] > INT_MAX || sc.shape[1] > INT_MAX / 2 || block > INT_MAX)
        return R4D_NO(RAD_E_SHAPE);
    DsCandArgs c{};
    c.sc = (const float*)sc.data;
    c.pos = (const int*)pos.data;
    c.keep = (int*)keep.data;
    c.sr = (long)sc.stride[0];
    c.scs = (long)sc.stride[1];
    c.ps = ps;
    c.kr = (long)keep.stride[0];
    c.kcs = (long)keep.stride[1];
    c.M = (int)sc.shape[0];
    c.C = (int)sc.shape[1];
    c.block = (int)block;
    c.KB = (int)(kb < INT_MAX ? kb : INT_MAX);
    c.ratio = (int)(ratio < INT_MAX ? ratio : INT_MAX);
    /* lever IX-NI: read a row only below its reach (exact, DsBlockKey); 5 = the selftest's mutation (the full width
     * read over a plane ix_ni left unwritten past reach: NOT exact) */
    c.ni = ix_ni_on() > 0 && g_ix_mut.load(std::memory_order_relaxed) != 5 ? 1 : 0;
    if (ix_ni_on() > 0) g_ix_ni_cand.fetch_add(1, std::memory_order_relaxed);
    const unsigned g = (unsigned)(c.M < 65535 ? c.M : 65535);
    return R4D_EMIT(stream, ds41_index_candidates_kernel, dim3(g), dim3(kDsSelThreads), 0, c);
}

/* Lever TK2's counters (RADIANCE_DS41_TK2_STATS=1 at load; read once): per device, every 256th TK2 launch of the process a
 * blocking symbol read of g_tk2_rows (cumulative; it does not wait for the rank's compute stream, so it can lag by the
 * launches in flight) and one stderr line -- a reading arm, not a timing one. Not inside a graph capture, which a blocking
 * copy would break. */
std::atomic<int> g_tk2_count{0};                     /* rad_ix_tk2_count: count without the env, no report line */
bool tk2_stats_env() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_DS41_TK2_STATS");
        return e && e[0] == '1' && !e[1];
    }();
    return on;
}
void tk2_report(RadStream stream) {
    static std::atomic<unsigned> launches{ 0 };
    if (++launches % 256u) return;
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing((hipStream_t)stream, &capture) != hipSuccess || capture != hipStreamCaptureStatusNone) return;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return;
    unsigned long long v[5] = { 0, 0, 0, 0, 0 };
    if (hipMemcpyFromSymbol(v, HIP_SYMBOL(g_tk2_rows), sizeof v, 0, hipMemcpyDeviceToHost) != hipSuccess) return;
    const unsigned long long rows = v[0] + v[1] + v[2] + v[3] + v[4];
    std::fprintf(stderr,
                 "libr4d index_topk TK2 (tp8 loop P99, ix_lds bit 6) device %d: %llu rows since the start -- compacted at 11 bits "
                 "%llu (2 plane reads), at 22 bits %llu (3), not fitting %u pairs %llu (4, as stock), every candidate taken %llu, "
                 "<= %d keys (stock) %llu\n",
                 device, rows, v[0], v[1], (unsigned)kDsTk2Pairs, v[2], v[3], kDsCacheUse, v[4]);
}

int index_topk_params(const RadArgs* a, long long* topk, long long* ratio) {
    *topk = r4d_geti_or(a, "topk", 0);
    *ratio = r4d_geti_or(a, "ratio", 0);
    return (*topk < 1 || *ratio < 1) ? RAD_E_SHAPE : RAD_OK;
}

int index_topk_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4 || !a->t) return RAD_E_INVAL;
    const RadTensor &sc = a->t[0], &pos = a->t[2], &sel = a->t[3];
    const RadTensor* keep = a->t[1].data ? &a->t[1] : nullptr;
    long long topk, ratio;
    if (index_topk_params(a, &topk, &ratio) != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    const long long block = r4d_geti_or(a, "block", 0);
    if (!sc.data || !pos.data || !sel.data || sc.rank != 2 || sc.shape[0] < 1 ||
        r4d_numel(&pos) != sc.shape[0] || sel.rank != 2 || sel.shape[0] != sc.shape[0] ||
        sel.shape[1] != topk ||
        (keep && (block < 1 || block > INT_MAX || keep->rank != 2 || keep->shape[0] != sc.shape[0] ||
                  keep->shape[1] != keep_words(sc.shape[1], block))))
        return R4D_NO(RAD_E_SHAPE);
    if (sc.dtype != RAD_F32 || pos.dtype != RAD_I32 || sel.dtype != RAD_I32 ||
        (keep && keep->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    const long ps = lin_stride(pos);
    if (ps < 0 || sc.shape[0] > INT_MAX || sc.shape[1] < 0 || sc.shape[1] > INT_MAX / 2 ||
        topk > INT_MAX / 2)
        return R4D_NO(RAD_E_SHAPE);
    DsTopkArgs t{};
    t.sc = (const float*)sc.data;
    t.keep = keep ? (const int*)keep->data : nullptr;
    t.pos = (const int*)pos.data;
    t.sel = (int*)sel.data;
    t.sr = (long)sc.stride[0];
    t.scs = (long)sc.stride[1];
    t.kr = keep ? (long)keep->stride[0] : 0;
    t.kcs = keep ? (long)keep->stride[1] : 0;
    t.ps = ps;
    t.selr = (long)sel.stride[0];
    t.selc = (long)sel.stride[1];
    t.M = (int)sc.shape[0];
    t.C = (int)sc.shape[1];
    t.K = (int)topk;
    t.ratio = (int)(ratio < INT_MAX ? ratio : INT_MAX);
    t.block = keep ? (int)block : 1;
    t.bshift = -1;
    for (int sh = 0; sh < 31; ++sh)
        if ((1LL << sh) == (long long)t.block) t.bshift = sh;
    /* With keep, walk the kept blocks only (the same selection: DsKeptKey). */
    t.kept = keep && block <= 65536 ? 1 : 0;
    /* Few rows over a long row: chunks in parallel, then one merge a row. The same selection, so
     * the same bits, as the one-block-a-row kernel. */
    const int64_t need = t.M <= kDsSplitRows ? topk_split_bytes(t.M, t.C, t.K) : 0;
    if (need > 0 && a->scratch && a->scratch_bytes >= need && aligned(a->scratch, 8)) {
        DsSplitArgs sp{};
        sp.t = t;
        sp.chunk = kDsChunk;
        sp.nch = (t.C + kDsChunk - 1) / kDsChunk;
        /* the kept chunks' lists: at most ceil(blocks / nch) blocks a chunk (every block kept) */
        const long nbw = ((long)t.C + t.block - 1) / t.block;
        if ((nbw + sp.nch - 1) / sp.nch > kDsKeptMax) sp.t.kept = 0;
        sp.cand = (unsigned long long*)a->scratch;
        sp.cnt = (int*)((unsigned char*)a->scratch + (int64_t)t.M * sp.nch * t.K * 8);
        sp.used = sp.cnt + (int64_t)t.M * sp.nch;
        const int rc = R4D_EMIT(stream, ds41_index_topk_split1_kernel,
                                dim3((unsigned)sp.nch, (unsigned)t.M), dim3(kDsSelThreads), 0, sp);
        if (rc != RAD_OK) return rc;
        return R4D_EMIT(stream, ds41_index_topk_split2_kernel, dim3((unsigned)t.M),
                        dim3(kDsSelThreads), 0, sp);
    }
    const unsigned g = (unsigned)(t.M < 65535 ? t.M : 65535);
    /* lever TK2 (tp8 loop P99, ix_lds bit 6): rows past the cache's keys in fewer plane reads, the same selection; a plane
     * no wider than the cache runs the stock kernel (every row would) */
    if ((ix_lds_on() & 64) && t.C > kDsCacheUse) {
        DsTopkTk2Args x{};
        x.t = t;
        const bool env = tk2_stats_env();
        x.stats = env || g_tk2_count.load(std::memory_order_relaxed) ? 1 : 0;
        x.mut = g_ix_mut.load(std::memory_order_relaxed) == 7 ? 7 : 0;
        g_ix_tk2_launch.fetch_add(1, std::memory_order_relaxed);
        const int rc = R4D_EMIT(stream, ds41_index_topk_tk2_kernel, dim3(g), dim3(kDsSelThreads), 0, x);
        if (rc == RAD_OK && env) tk2_report(stream);
        return rc;
    }
    return R4D_EMIT(stream, ds41_index_topk_kernel, dim3(g), dim3(kDsSelThreads), 0, t);
}

template <int HG, int DS>
int attn_emit(RadStream stream, const DsAttnArgs& s, unsigned gz) {
    const uint32_t lds = (uint32_t)(ds_attn_tile_off(s.nkp, HG) + kDsTileBytes);
    const dim3 grid((unsigned)DS, (unsigned)((s.H + HG - 1) / HG), gz);
    return R4D_EMIT(stream, (ds41_attn_sparse_sink_kernel<HG, DS>), grid, dim3(256), lds, s);
}

template <int HG, int NT, int DPT, bool PVD, bool ORT = false>
int attn_dec_go(RadStream stream, const DsAttnArgsT<ORT>& s) {
    constexpr int P = 4;                                /* key tiles in flight in PV */
    const int nkq = (s.nk + 31) / 32 * 32;
    const long lds = ds_dec_lds(nkq, HG, PVD ? 0 : NT, s.cnv && ds_dec_nvt(HG, NT, DPT, PVD, true)).total;
    if (lds > 65536) return RAD_E_UNSUPPORTED;
    const dim3 grid((unsigned)((s.H + HG - 1) / HG), (unsigned)s.M);
    if (s.wf8) {   /* window_format fp8_e4m3 (lever KVWIN) */
        if (s.cnv) return R4D_EMIT(stream, (ds41_attn_dec_kernel<HG, NT, DPT, P, PVD, true, ORT, true>), grid, dim3(NT), (uint32_t)lds, s);
        return R4D_EMIT(stream, (ds41_attn_dec_kernel<HG, NT, DPT, P, PVD, false, ORT, true>), grid, dim3(NT), (uint32_t)lds, s);
    }
    if (s.cnv) return R4D_EMIT(stream, (ds41_attn_dec_kernel<HG, NT, DPT, P, PVD, true, ORT>), grid, dim3(NT), (uint32_t)lds, s);
    return R4D_EMIT(stream, (ds41_attn_dec_kernel<HG, NT, DPT, P, PVD, false, ORT>), grid, dim3(NT), (uint32_t)lds, s);
}

/* tp8 loop D26 step 2: a form for the plain latent alone (bf16 window and latent: the trunk's served gathered pass, DKV-G's cnv 0)
 * -- the packed / fp8-window twins' PV fences take at most four sums a thread (HPT DPT <= 4), so 8 heads at 512 threads (HPT 4)
 * has none; a pass the form does not take (packed, fp8 window, LDS) falls to the rule's next form. */
template <int HG, int NT, int DPT, bool PVD, bool ORT = false>
int attn_dec_go_plain(RadStream stream, const DsAttnArgsT<ORT>& s) {
    constexpr int P = 4;
    if (s.cnv || s.wf8) return RAD_E_UNSUPPORTED;
    const int nkq = (s.nk + 31) / 32 * 32;
    const long lds = ds_dec_lds(nkq, HG, PVD ? 0 : NT, false).total;
    if (lds > 65536) return RAD_E_UNSUPPORTED;
    const dim3 grid((unsigned)((s.H + HG - 1) / HG), (unsigned)s.M);
    return R4D_EMIT(stream, (ds41_attn_dec_kernel<HG, NT, DPT, P, PVD, false, ORT>), grid, dim3(NT), (uint32_t)lds, s);
}

/* The decode band's kernel. The form by how many (row, head) pairs the pass has, any choice giving
 * the same bits (measured on R9700, 32 heads x 640 keys: one row 17 us, 2 rows 27, 3-4 rows 44,
 * 5-8 rows 73, 48 rows 367; the scalar kernel 129-582). On an LDS refusal (long rows), the next
 * smaller form; the one-head form takes every row this op accepts. */
/* Packed-latent forms only the A/B knob reaches (no plain twin is instantiated). */
template <int HG, int NT, int DPT, bool PVD>
int attn_dec_go_nv(RadStream stream, const DsAttnArgs& s) {
    constexpr int P = 4;
    const int nkq = (s.nk + 31) / 32 * 32;
    const long lds = ds_dec_lds(nkq, HG, PVD ? 0 : NT, ds_dec_nvt(HG, NT, DPT, PVD, true)).total;
    if (lds > 65536 || !s.cnv || s.wf8) return RAD_E_UNSUPPORTED;   /* no packed-window twin: the rule */
    const dim3 grid((unsigned)((s.H + HG - 1) / HG), (unsigned)s.M);
    return R4D_EMIT(stream, (ds41_attn_dec_kernel<HG, NT, DPT, P, PVD, true>), grid, dim3(NT), (uint32_t)lds, s);
}

/* RADIANCE_DS41_NVFORM=N (8.11., an A/B knob for the latency bench; unset: the rule below): the packed latent's decode
 * band in form N -- 0-6 as attn_dec_emit's switch, 7 one head tiled (512 threads), 8 four heads direct at 512 threads
 * (two heads a PV thread), 9 two heads direct at 512 threads. Every form sums each output in the same order: the same
 * bits. A form the LDS refuses falls back to the rule. */
int ds_nvform() {
    static const int f = [] {
        const char* e = std::getenv("RADIANCE_DS41_NVFORM");
        return e && *e ? std::atoi(e) : -1;
    }();
    return f;
}

/* Lever NVG's knob: RADIANCE_DS41_NVGATHER=<rows>, 1..kWmRows (more: kWmRows): passes of at most <rows> rows over the
 * packed latent take the gather + plain kernel launches; unset, 0 or not a number: off. Read once. */
int ds_nvgather() {
    static const int n = [] {
        const char* e = std::getenv("RADIANCE_DS41_NVGATHER");
        const int v = e && *e ? std::atoi(e) : 0;
        return v < 0 ? 0 : (v > kWmRows ? kWmRows : v);
    }();
    return n;
}
long ds_nvgather_bytes(long rows, long topk) { return rows * topk * kDsAttnD * 2; }

/* Lever DKV-F's knob: RADIANCE_DS41_NVFAST=1 (read once; unset, 0 or not a number: off, today's kernel): attn_sparse_sink's
 * WMMA prefill form over the packed latent decodes its tiles by ds_nv4_unpack64_fast (the same bf16 words). The
 * lever DKV-U ops (attn_sparse_sink(_rope_roundtrip)_unpacked) always do. */
int ds_nvfast() {
    static const int n = [] {
        const char* e = std::getenv("RADIANCE_DS41_NVFAST");
        return e && *e ? std::atoi(e) : 0;
    }();
    return n;
}

/* Lever DKV-U's LDS knob: RADIANCE_DS41_DKV_NOLDS=1 (read once; unset: 0): the unpacked attention's WMMA form without the
 * transposing LDS (NL: the plain form's LDS and occupancy; a packed tile decoded lane by lane) at every pass; the ops'
 * plan_full 1 (the caller knows the plan holds the pass) takes it for that pass. */
int ds_dkv_nolds() {
    static const int n = [] {
        const char* e = std::getenv("RADIANCE_DS41_DKV_NOLDS");
        return e && *e ? std::atoi(e) : 0;
    }();
    return n;
}

/* Lever DKV-U: the `unpacked` operand as the plan's rows -- [rows][k D] bf16, rows packed one after another (the plan
 * indexes them as one run of rows x k entries), 16-byte aligned; false: not a plan (the op runs without it). */
bool lu_operand(const RadTensor* u, long* cap) {
    if (!u || !u->data || u->dtype != RAD_BF16 || u->rank != 2 || u->shape[0] < 1 || u->shape[1] < kDsAttnD ||
        u->shape[1] % kDsAttnD || u->stride[1] != 1 || u->stride[0] != u->shape[1] || !aligned(u->data, 16))
        return false;
    *cap = (long)(u->shape[0] * (u->shape[1] / kDsAttnD));
    return true;
}
/* Lever DKV-G: a decode-band pass over rows a latent_gather launch already unpacked (`gathered`, [>= M][>= topk D]
 * bf16: row m's selection j at m pitch + j D) -- lever NVG's plain-kernel pass, no gather of its own. false: not
 * that pass (the op runs as without the operand). */
template <class A>
bool g_fold(const A& s, const RadTensor* g, A* out, long band = kWmRows) {
    const long topk = (long)s.nk - s.win;
    if (!g || !g->data || !s.cnv || s.M > band || topk < 1 || g->dtype != RAD_BF16 || g->rank != 2 ||
        g->shape[0] < s.M || g->shape[1] < topk * kDsAttnD || g->stride[1] != 1 || (g->stride[0] % 8) ||
        !aligned(g->data, 16))
        return false;
    *out = s;
    out->cnv = 0;
    out->cg = (const uint16_t*)g->data;
    out->cgr = (long)g->stride[0];
    return true;
}
/* Lever NVG: the gather launch for a pass that takes it (packed latent, the knob on, at most its rows, the scratch
 * the hook sized) -> RAD_OK with *g = s over the unpacked selections (cnv 0, cg the scratch); RAD_E_UNSUPPORTED with
 * nothing launched otherwise; the launch's error if it fails. */
template <class A>
int nv_gather(RadStream stream, const RadArgs* ra, const A& s, A* g) {
    const int cap = ds_nvgather();
    if (!s.cnv || cap < 1 || s.M > cap || !ra || !ra->scratch) return RAD_E_UNSUPPORTED;
    const long topk = (long)s.nk - s.win;
    if (topk < 1 || ra->scratch_bytes < ds_nvgather_bytes(s.M, topk) || !aligned(ra->scratch, 16))
        return RAD_E_UNSUPPORTED;
    uint16_t* out = (uint16_t*)ra->scratch;
    const DsAttnArgs& b = s;
    const int rc = R4D_EMIT(stream, ds41_latent_gather_nv4_kernel, dim3((unsigned)((topk + 7) / 8), (unsigned)s.M),
                            dim3(256), 0u, b, out, topk * (long)kDsAttnD, (int*)nullptr);
    if (rc != RAD_OK) return rc;
    *g = s;
    g->cnv = 0;
    g->cg = out;
    g->cgr = topk * (long)kDsAttnD;
    return RAD_OK;
}

/* A bench pin (tools/dbench/abench, DRAFTER track): the decode band's form 0-6 for every pass the plain rule
 * serves (-1: the rule). Every form sums each output in the same order, so a pin moves only the time. */
std::atomic<int> g_dec_pin{-1};
std::atomic<int> g_dec_wqa{1};   /* lever WQ-A on (bench: r4d_attn_wqa(0) = the old rule) */
/* tp8 loop D26 (DECODE round 22, 19.11.2026): libr4d's fn4 ds41_attn_dec (RADIANCE_DS41_ATTN_DEC=N at load; -1 = not read
 * yet) -- 0 = the rule; N = 1 .. 9 = form N - 1 (7 / 8: the 512-thread direct forms, step 2), or TU = 10 .. 99 = form U - 1 at
 * <= 32 rows and form T - 1 above (a 0 digit = the rule there; the per-workgroup latency and the workgroup count favour other
 * forms at c16's 24 rows than at c32's 48: one start A/Bs the split) at the passes of more than kDecSwKeys keys a row (the trunk's compressed layers:
 * window 128 + top-k 512 = 640 keys) where the rule takes form 4 (> 256 row-head pairs: at 16 heads a rank the 24-row lanes of
 * c16 and the 48-row lanes of c32, and the band-64 passes of depth 3). Why (M lq167, follower card 0, c32 48-row full lane step):
 * ds41_attn_dec <8, 512> is 4,376 us = 11 % of the 39.5-ms busy, ~199 us a call over 22 layers, ~4x its bytes floor; form 4 runs
 * 2 workgroups a row (96 at 48 rows on 64 CUs: 1.5 rounds), forms 5 / 6 run 4 / 8 (192 / 384) and the 1024-thread forms 0-3 read
 * the keys straight from global in the PV. Every form sums each output in the same order (attn_dec_go's note): the same bytes,
 * so the pair A/Bs them in process on the step log (a flip bumps the fn4 epoch: recorded passes re-record). */
constexpr int kDecSwKeys = 256;
std::atomic<int> g_dec_sw{-1};
std::atomic<long long> g_dec_sw_calls{0};   /* launches the switch moved off the rule's form 4 */
int dec_sw_now() {
    int v = g_dec_sw.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_DS41_ATTN_DEC");
        char* end = nullptr;
        const long x = e && *e ? std::strtol(e, &end, 10) : 0;
        const int want = e && *e && end && !*end && x >= 0 && x <= 99 ? (int)x : 0;   /* 0 .. 9, or the height split TU (D26) */
        int unread = -1;
        if (g_dec_sw.compare_exchange_strong(unread, want) && want >= 1)
            std::fprintf(stderr, "radiance: libr4d: tp8 loop D26 (ds41_attn_dec %d, RADIANCE_DS41_ATTN_DEC): the decode band's "
                                 "attention at > %d keys a row and > 256 row-head pairs: form code %d (N <= 9: form N - 1; TU: form U - 1 "
                                 "at <= 32 rows, T - 1 above, 0 = the rule's 4)\n",
                         want, kDecSwKeys, want);
        v = g_dec_sw.load(std::memory_order_relaxed);
    }
    return v;
}
/* Lever DAW (DRAFTER track 19.11.2026 round 9): the DSpark query pass's window-only attention (several rows a sequence,
 * every row at its block's last position, so a sequence's rows read one key set) on the WMMA prefill form below
 * kWmRows rows too. The op opts in by its int param "wm_from" (deepseek41 declares it on the drafter's stage attention
 * only, under RADIANCE_DS41_DSPARK_AWM): a pass of at least that many rows takes the WMMA form. Rule B: the WMMA form
 * is the trunk's prefill kernel (a workgroup a (16-head tile, row): deterministic, batch- and placement-invariant), not
 * the decode band's bits. Bench hook r4d_attn_wm_from (>= 1: every pass of at least that many rows; 0: the op's
 * param). */
std::atomic<int> g_wm_from_pin{0};

/* tp8 loop P32 (PREFILL round 26, COORDINATOR 16:45 / IDEAS #12): RADIANCE_DS41_ATTN_SKIP=1 at load -- the WMMA prefill form
 * (ds41_attn_sparse_sink_wm_kernel, every pass above the decode band and lever DAW's) walks only the 16-key tiles that hold a
 * key: the same bits (the kernel's skp note), less work where a row's keys do not fill its 640 slots (a newcomer from position
 * 0: on average ~26 of 40 tiles at ratio 2, ~33 at ratio 1 over 1,150 rows, A). Unset / 0: every tile (the program before).
 * =2 (tp8 loop P32b, PREFILL round 27): the skip AND the rows longest first (the kernel's skp bit 1: workgroup y runs row
 * M - 1 - y) -- the same bits; a newcomer's rows hold more keys the later they are, so in row order the last workgroups of a
 * pass are its 40-tile rows (one card: the newcomer's launch -1.5..-3.0 %). =3: =2 + the kernel's GL form (skp bit 2: the K rows
 * as global loads, a packed tile unpacked where it is loaded -- the kernel's GL note; the same bits). The kernel's skp: bit 0 skip,
 * bit 1 rows reversed, bit 2 GL. Bench hook r4d_attn_skip_pin (0 / 1 / 2 / 3; -1 = the env). One stderr line a process when on. */
int attn_skip_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_DS41_ATTN_SKIP");
        const int on = e && !std::strcmp(e, "1") ? 1 : (e && !std::strcmp(e, "2") ? 3 : (e && !std::strcmp(e, "3") ? 7 : 0));
        if (on == 7)
            std::fprintf(stderr, "radiance: libr4d: RADIANCE_DS41_ATTN_SKIP=3 (tp8 loop P32 + P32b): the WMMA prefill attention walks only "
                                 "the key tiles that hold a key, its rows longest first, its K rows as global loads (the same bits)\n");
        else if (on == 1)
            std::fprintf(stderr, "radiance: libr4d: RADIANCE_DS41_ATTN_SKIP=1 (tp8 loop P32): the WMMA prefill attention walks only "
                                 "the key tiles that hold a key (the same bits)\n");
        else if (on == 3)
            std::fprintf(stderr, "radiance: libr4d: RADIANCE_DS41_ATTN_SKIP=2 (tp8 loop P32 + P32b): the WMMA prefill attention walks only "
                                 "the key tiles that hold a key, its rows longest first (the same bits)\n");
        return on;
    }();
    return v;
}
std::atomic<int> g_attn_skip_pin{-1};
[[maybe_unused]] const int g_attn_skip_load = attn_skip_env();   /* read (and its line printed) when libr4d loads */
int attn_skip_now() {   /* the kernel's skp: bit 0 the skip, bit 1 the rows longest first */
    const int p = g_attn_skip_pin.load(std::memory_order_relaxed);
    return p >= 0 ? (p == 0 ? 0 : (p == 2 ? 3 : (p == 3 ? 7 : 1))) : attn_skip_env();
}

/* ORT (attn_sparse_sink_rope_roundtrip): the same forms with the fused epilogue; the knob's packed-only forms
 * 7-9 are not instantiated with it (the rule serves those requests). */
template <bool ORT = false>
int attn_dec_emit(RadStream stream, const DsAttnArgsT<ORT>& s) {
    if (s.M > 65535 || (s.H + 0L) > 65535L * 8) return RAD_E_UNSUPPORTED;
    const long hr = (long)s.M * s.H;
    if (s.cnv && ds_nvform() >= 0) {
        int rc = RAD_E_UNSUPPORTED;
        switch (ds_nvform()) {
            case 0: rc = attn_dec_go<1, 1024, 2, true, ORT>(stream, s); break;
            case 1: rc = attn_dec_go<2, 1024, 2, true, ORT>(stream, s); break;
            case 2: rc = attn_dec_go<4, 1024, 2, true, ORT>(stream, s); break;
            case 3: rc = attn_dec_go<8, 1024, 2, true, ORT>(stream, s); break;
            case 4: rc = attn_dec_go<8, 512, 2, false, ORT>(stream, s); break;
            case 5: rc = attn_dec_go<4, 512, 2, false, ORT>(stream, s); break;
            case 6: rc = attn_dec_go<2, 512, 2, false, ORT>(stream, s); break;
            case 7: if constexpr (!ORT) rc = attn_dec_go_nv<1, 512, 2, false>(stream, s); break;
            case 8: if constexpr (!ORT) rc = attn_dec_go_nv<4, 512, 2, true>(stream, s); break;
            case 9: if constexpr (!ORT) rc = attn_dec_go_nv<2, 512, 2, true>(stream, s); break;
            default: break;
        }
        if (rc != RAD_E_UNSUPPORTED) return rc;
    }
    int c = hr <= 32 ? 0 : (hr <= 64 ? 1 : (hr <= 128 ? 2 : (hr <= 256 ? 3 : 4)));
    /* Lever WQ-A (DRAFTER track, 18.11.2026 round 5): window-only passes (at most 256 keys a row: the DSpark stages'
     * window + block, the trunk's SWA layers) with several rows a sequence take the 512-thread forms of 2 / 4 heads, one
     * row a sequence at <= 128 (row, head) pairs the 2-head one -- tools/dbench/abench (xeon, busy card, us): 24 rows x 3
     * a sequence form 4 77.6 -> form 6 41.2; 32 x 2 70.2 -> form 5 46.6; 32 x 4 78.0 -> 47.8; 40 x 5 82.0 -> 56.2; 48 x 3
     * 91.5 -> 64.9; 8 x 1 form 2 21.8 -> form 6 19.1; 16 x 1 and 48 x 1 unchanged (form 3 30.2, form 4 59.9 the best).
     * Every form sums each output in the same order: the same bits (abench: 0 bytes differ at every form and shape). */
    if (s.nk <= 256 && s.S > 0 && g_dec_wqa.load(std::memory_order_relaxed) != 0) {
        if ((long)s.M > (long)s.S) c = hr <= 384 ? 6 : 5;
        else if (hr <= 128) c = 6;
    }
    if (c == 4 && s.nk > kDecSwKeys) {   /* tp8 loop D26: fn4 ds41_attn_dec (0 = the rule) */
        /* N = 1 .. 9: form N - 1 at every such pass; TU = 10 .. 99 (the height split): form U - 1 at <= 32 rows (c16's 24-row
         * lanes), form T - 1 above (c32's 48-row lanes, the band-64 depth-3 passes), a 0 digit = the rule's form 4 there */
        const int v = dec_sw_now();
        const int d = v <= 9 ? v : (s.M <= 32 ? v % 10 : v / 10);
        if (d >= 1 && d <= 9 && d - 1 != 4) {
            c = d - 1;
            g_dec_sw_calls.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (const int pin = g_dec_pin.load(std::memory_order_relaxed); pin >= 0 && pin <= 8) c = pin;   /* bench pin */
    /* tp8 loop D26 step 2 (DECODE round 22): forms 7 / 8 = the direct PV (keys read from global in the PV, no tile barriers) at 512
     * threads with 8 / 4 heads a workgroup -- the 1024-thread direct forms take a whole WGP each (32 waves at <= 9 waves a SIMD),
     * the 512-thread tiled forms walk 80 tiles behind a barrier each at 640 keys; reached only by the bench pin and fn4
     * ds41_attn_dec 8 / 9, over the plain latent only (attn_dec_go_plain; a packed / fp8-window pass falls to 3 / 2). The same
     * per-output order as every form (the direct PV's walk = forms 0-3's): the same bytes. */
    static const int next[9] = { -1, 0, 1, 2, 5, 6, 1, 3, 2 };
    while (c >= 0) {
        int rc = RAD_E_UNSUPPORTED;
        switch (c) {
            case 0: rc = attn_dec_go<1, 1024, 2, true, ORT>(stream, s); break;
            case 1: rc = attn_dec_go<2, 1024, 2, true, ORT>(stream, s); break;
            case 2: rc = attn_dec_go<4, 1024, 2, true, ORT>(stream, s); break;
            case 3: rc = attn_dec_go<8, 1024, 2, true, ORT>(stream, s); break;
            case 4: rc = attn_dec_go<8, 512, 2, false, ORT>(stream, s); break;
            case 5: rc = attn_dec_go<4, 512, 2, false, ORT>(stream, s); break;
            case 6: rc = attn_dec_go<2, 512, 2, false, ORT>(stream, s); break;
            case 7: rc = attn_dec_go_plain<8, 512, 2, true, ORT>(stream, s); break;
            case 8: rc = attn_dec_go_plain<4, 512, 2, true, ORT>(stream, s); break;
            default: break;
        }
        if (rc != RAD_E_UNSUPPORTED) return rc;
        c = next[c];
    }
    return RAD_E_UNSUPPORTED;
}

/* attn_sparse_sink's checks and arguments (the launch below; attn_sparse_sink_rope_roundtrip's too). */
int attn_setup(const RadArgs* a, DsAttnArgs* res) {
    /* Operands 4-6 are optional (null without a compressed source), as in libref. */
    if (!a || a->n_t < 11 || !a->t) return RAD_E_INVAL;
    const RadTensor &q = a->t[0], &wc = a->t[1], &wbt = a->t[2], &wused = a->t[3];
    const RadTensor* cc = a->t[4].data ? &a->t[4] : nullptr;
    const RadTensor* cbt = a->t[5].data ? &a->t[5] : nullptr;
    const RadTensor* sel = a->t[6].data ? &a->t[6] : nullptr;
    const RadTensor &pos = a->t[7], &cu = a->t[8], &sink = a->t[9], &out = a->t[10];
    const long long H = r4d_geti_or(a, "heads", 0), D = r4d_geti_or(a, "dim", 0);
    const long long win = r4d_geti_or(a, "window", 0), ratio = r4d_geti_or(a, "ratio", 0);
    const long long topk = r4d_geti_or(a, "topk", 0);
    const float scale = (float)r4d_getf(a, "scale", 0.0);
    const bool comp = ratio > 0;
    /* latent_format nvfp4: the compressed cache holds each entry packed (ds_nv4_bytes(D) bytes); the
     * window cache stays bf16, the window a multiple of 32 (the kernels' key blocks start packed at it). */
    const char* lf = r4d_gets(a, "latent_format");
    const bool cnv = comp && lf && !std::strcmp(lf, "nvfp4");
    if (lf && !cnv && std::strcmp(lf, "bf16") && !(std::strcmp(lf, "nvfp4") == 0 && !comp))
        return R4D_NO(RAD_E_UNSUPPORTED);
    const long long cslots = cnv ? ds_nv4_bytes((int)D) / 2 : D;
    /* window_format fp8_e4m3 (lever KVWIN): the window cache holds each key packed (kDsW8Bytes, the fp8 window
     * slot); with selections the window a multiple of 32 (the kernels' key blocks start plain or nvfp4 at it). */
    const char* wf = r4d_gets(a, "window_format");
    const bool wf8 = wf && !std::strcmp(wf, "fp8_e4m3");
    if (wf && !wf8 && std::strcmp(wf, "bf16")) return R4D_NO(RAD_E_UNSUPPORTED);
    const long long wslots = wf8 ? (long long)kDsW8Slot : D;
    if (H < 1 || D < 2 || D > 4096 || win < 1 || ratio < 0 || topk < 0 || !std::isfinite(scale) ||
        scale <= 0 || (comp && (!cc || !cbt || !sel || topk < 1 || D % ratio)))
        return R4D_NO(RAD_E_SHAPE);
    if (!q.data || !wc.data || !wbt.data || !wused.data || !pos.data || !cu.data || !sink.data ||
        !out.data || q.rank != 2 || q.shape[0] < 1 || q.shape[1] != H * D || out.rank != 2 ||
        out.shape[0] != q.shape[0] || out.shape[1] != H * D || wc.rank != 4 || wc.shape[1] != 1 ||
        wc.shape[3] != wslots || wbt.rank != 2 || r4d_numel(&pos) != q.shape[0] || r4d_numel(&sink) != H ||
        sink.dtype != RAD_F32 || r4d_numel(&cu) < 2 || r4d_numel(&wused) < r4d_numel(&cu) - 1)
        return R4D_NO(RAD_E_SHAPE);
    const long long cbs = comp ? cc->shape[2] : 0;
    if (cnv && win % 32) return R4D_NO(RAD_E_UNSUPPORTED);
    if (wf8 && (D != kDsAttnD || (comp && win % 32))) return R4D_NO(RAD_E_UNSUPPORTED);
    if (comp && (cc->rank != 4 || cc->shape[1] != 1 || cc->shape[3] * ratio != cslots || cbs % ratio ||
                 cbt->rank != 2 || sel->rank != 2 || sel->shape[0] != q.shape[0] ||
                 sel->shape[1] != topk || cbt->shape[0] != wbt.shape[0]))
        return R4D_NO(RAD_E_SHAPE);
    if (q.dtype != RAD_BF16 || wc.dtype != RAD_BF16 || out.dtype != RAD_BF16 || wbt.dtype != RAD_I32 ||
        wused.dtype != RAD_I32 || pos.dtype != RAD_I32 || cu.dtype != RAD_I32 ||
        (comp && (cc->dtype != RAD_BF16 || cbt->dtype != RAD_I32 || sel->dtype != RAD_I32)))
        return R4D_NO(RAD_E_DTYPE);
    /* This row: the 512-wide latent, read 16 bytes at a time; at most 1024 + 2048 keys a row. */
    if (D != kDsAttnD || win > 1024 || topk > 2048 || ratio > 64) return R4D_NO(RAD_E_UNSUPPORTED);
    const long S = (long)(r4d_numel(&cu) - 1);
    const long ps = lin_stride(pos), cs = lin_stride(cu), wus = lin_stride(wused), sks = lin_stride(sink);
    if (ps < 0 || cs < 0 || wus < 0 || sks < 0 || q.stride[1] != 1 || out.stride[1] != 1 ||
        (q.stride[0] & 1) || (out.stride[0] & 1) || !aligned(q.data, 4) || !aligned(out.data, 4) ||
        !aligned(wc.data, 16) || (comp && !aligned(cc->data, 16)) || wbt.shape[0] < S ||
        q.shape[0] > INT_MAX || S > INT_MAX || wbt.shape[1] > INT_MAX ||
        (comp && cbt->shape[1] > INT_MAX) || wc.shape[2] < 1 || wc.shape[2] > INT_MAX || cbs > INT_MAX)
        return R4D_NO(RAD_E_SHAPE);
    DsAttnArgs s{};
    s.q = (const uint16_t*)q.data;
    s.wc = (const uint16_t*)wc.data;
    s.wbt = (const int*)wbt.data;
    s.wused = (const int*)wused.data;
    s.cc = comp ? (const uint16_t*)cc->data : nullptr;
    s.cbt = comp ? (const int*)cbt->data : nullptr;
    s.sel = comp ? (const int*)sel->data : nullptr;
    s.pos = (const int*)pos.data;
    s.cu = (const int*)cu.data;
    s.sink = (const float*)sink.data;
    s.out = (uint16_t*)out.data;
    s.qr = (long)q.stride[0];
    s.outr = (long)out.stride[0];
    s.wbtr = (long)wbt.stride[0];
    s.wbtc = (long)wbt.stride[1];
    s.nwblk = (long)wc.shape[0];
    s.cbtr = comp ? (long)cbt->stride[0] : 0;
    s.cbtc = comp ? (long)cbt->stride[1] : 0;
    s.ncblk = comp ? (long)cc->shape[0] : 0;
    if (const R4dKvHb* hb = comp ? r4d_kvhb_find(cc->data) : nullptr) {   /* KVRAM */
        s.cres = hb->res;
        s.chost = hb->host;
        s.ncblk = hb->n_blocks;
    }
    s.selr = comp ? (long)sel->stride[0] : 0;
    s.selc = comp ? (long)sel->stride[1] : 0;
    s.wus = wus;
    s.ps = ps;
    s.cs = cs;
    s.sks = sks;
    s.nwbt = (int)wbt.shape[1];
    s.bs = (int)wc.shape[2];
    s.ncbt = comp ? (int)cbt->shape[1] : 0;
    s.cbs = comp ? (int)cbs : 1;
    s.ratio = comp ? (int)ratio : 1;
    s.cnv = cnv ? 1 : 0;
    s.wf8 = wf8 ? 1 : 0;
    s.cslot = comp ? (int)cc->shape[3] : 1;
    s.S = (int)S;
    s.M = (int)q.shape[0];
    s.H = (int)H;
    s.win = (int)win;
    s.nk = (int)(win + (comp ? topk : 0));
    s.nkp = (s.nk + 3) / 4 * 4;
    s.scale = scale;
    *res = s;
    return RAD_OK;
}

/* tp8 loop D25 step 3 (DECODE round 21): the op's int `band` (49 .. 64; absent or out of range: kWmRows) moves the top of the
 * decode band for THIS op -- a pass of at most `band` rows runs the scalar decode kernels (libref's bits: every row its own
 * chains, so its alone bytes whatever the pass height), above it the WMMA forms as today. Only deepseek41's gathered decode
 * attentions declare it (RADIANCE_DS41_DKV_ONE=1: a 49 .. 64-row decode segment in ONE launch instead of F58's band pieces);
 * every other op runs kWmRows as before. */
long dec_band(const RadArgs* a) {
    const long long b = a ? r4d_geti_or(a, "band", kWmRows) : kWmRows;
    return b > kWmRows && b <= 64 ? (long)b : (long)kWmRows;
}

/* Lever TSK's switch (DRAFTER track round 15): RADIANCE_DS41_TSK at load -- unset: never (the scratch hook sizes nothing, fn4
 * ds41_tsk 1 is refused: the program is today's byte for byte); 0: the scratch sized, off at start (an in-process A/B turns it
 * on); 1: sized, on at start. fn4 ds41_tsk 0 / 1 (r4d_ds41_ggml.hip's rad_fn4_*). */
int tsk_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_DS41_TSK");
        if (!e || !*e) return -1;
        if (!std::strcmp(e, "0") || !std::strcmp(e, "1") || !std::strcmp(e, "2") || !std::strcmp(e, "3")) {
            std::fprintf(stderr, "radiance: libr4d: lever TSK: the compressing layers' decode-band attention (<= %d rows) in the split-key "
                                 "WMMA form (chunks of %d key tiles fixed by key index; rule B: its own reference) %s (RADIANCE_DS41_TSK=%s; "
                                 "fn4 ds41_tsk 0 / 1 / 2 = 1 with the merge's grid past the full-card cliff, 1's bytes / 3 = 2 + lever TDD: "
                                 "a sequence's shared gathered selections written once + a row map, 1's bytes); attn_sparse_sink's "
                                 "scratch sized for it\n",
                         kWmRows, kTskTpc, *e == '3' ? "ON at start, merge past the cliff, TDD" : *e == '2' ? "ON at start, merge past the cliff"
                                         : *e == '1' ? "ON at start" : "off at start", e);
            return *e - '0';
        }
        std::fprintf(stderr, "radiance: libr4d: RADIANCE_DS41_TSK=%s is not 0 / 1 / 2 / 3: lever TSK not loaded (today's attention)\n", e);
        return -1;
    }();
    return v;
}
std::atomic<int> g_tsk{tsk_env() > 0 ? tsk_env() : 0};
std::atomic<long long> g_tsk_decl{0};
std::atomic<int> g_tsk_bench{0};   /* bench only (r4d_tsk_bench_nomerge): 1 = without the merge launch, 2 = the merge alone */
/* Lever TDD (DRAFTER track round 38): fn4 ds41_tsk 3 (RADIANCE_DS41_TSK=3 at load) = 2 + latent_gather writes a sequence's shared
 * selections once (its first row's slots) plus a map [M][topk] of where each row's selection sits, and lever TSK's gathered pass
 * reads through the map: the same bf16 entries in the same key order = TSK's bytes (rule A against ds41_tsk 1 / 2). The map is
 * libr4d's own buffer, one per gathered view (the latent_gather output pointer), made at the first gather that view takes
 * (r4d_8a8_split_ctr's pattern); its state (on, rows, topk) is set at that gather's issue and read at each attention's issue, both
 * in stream order. A view whose gather wrote a map is read through it whatever the switch says later, and never by a form without
 * it (the stock gathered decode pass is skipped for it: the packed cache serves that call). */
std::atomic<int> g_tdd{-1};        /* -1: the switch's (ds41_tsk 3); 0 / 1: a bench's (r4d_tdd_set) */
constexpr long kTddRows = 64, kTddTopk = 2048;
struct TddView { int* map = nullptr; long rows = 0, topk = 0; bool on = false; };
std::mutex g_tdd_mu;
std::map<const void*, TddView> g_tdd_views;
bool tdd_on() { const int b = g_tdd.load(std::memory_order_relaxed); return b >= 0 ? b > 0 : g_tsk.load(std::memory_order_relaxed) == 3; }
/* The gather's issue: the view's map (made once) when the lever takes this gather (on, <= 64 rows, topk <= 2048), else nullptr
 * and the view marked off (its rows are written whole). */
int* tdd_gather_map(const void* view, long M, long topk) {
    std::lock_guard<std::mutex> lk(g_tdd_mu);
    TddView& v = g_tdd_views[view];
    if (!tdd_on() || M < 1 || M > kTddRows || topk < 1 || topk > kTddTopk) { v.on = false; return nullptr; }
    if (!v.map) {
        void* p = nullptr;
        if (hipMalloc(&p, (size_t)kTddRows * kTddTopk * sizeof(int)) != hipSuccess) { v.on = false; return nullptr; }
        v.map = (int*)p;
    }
    v.on = true; v.rows = M; v.topk = topk;
    return v.map;
}
/* An attention's issue over a gathered view: its map when the view's last gather wrote one (and covers these rows), else nullptr. */
const int* tdd_view_map(const void* view, long M, long topk, bool* deduped) {
    std::lock_guard<std::mutex> lk(g_tdd_mu);
    auto it = g_tdd_views.find(view);
    const bool on = it != g_tdd_views.end() && it->second.on;
    if (deduped) *deduped = on;
    return on && M <= it->second.rows && topk == it->second.topk ? it->second.map : nullptr;
}
/* the chunk partials of M rows: o [M][nch][H][D] f32, then (m, den) [M][nch][H][2] f32 */
long tsk_chunks(long nk) { return ((nk + 15) / 16 + kTskTpc - 1) / kTskTpc; }
long tsk_ws_bytes(long M, long H, long nk) { return M * tsk_chunks(nk) * H * (kDsAttnD + 2) * 4 + 256; }
/* The TSK launches for a decode-band pass of a compressing layer (s: attn_setup's, ORT's epilogue in so); gth: the gathered
 * selections when the op has them (lever DKV-G's fold). RAD_E_UNSUPPORTED with nothing launched when the switch is off or
 * the layer is not one TSK serves; a pass it should serve but cannot (scratch, alignment) is declined LOUDLY: that call runs
 * the stock form, whose bytes differ (not batch-invariant against the TSK calls). */
template <bool ORT>
int tsk_emit(RadStream stream, const RadArgs* ra, const DsAttnArgsT<ORT>& s0, const RadTensor* gth, long band) {
    if (g_tsk.load(std::memory_order_relaxed) < 1) return RAD_E_UNSUPPORTED;
    /* tp8 loop DECODE round 23 (merge onto ds41-pp-dev): to the op's decode band (kWmRows, or D25 step 3's 64 under
     * RADIANCE_DS41_DKV_GPIECE=2), so a 49 .. 64-row depth-3 pass takes TSK as its <= 48-row passes do: one row a workgroup
     * whatever M (grid z), so its bytes do not depend on the pass height */
    if (!s0.cc || !s0.sel || s0.wf8 || s0.M < 1 || s0.M > band || s0.nk <= s0.win) return RAD_E_UNSUPPORTED;
    DsAttnArgsT<ORT> s = s0;
    bool ga = false;
    const int* tmap = nullptr;
    if (gth) {
        bool dd = false;   /* lever TDD: a deduplicated view is read through its map or not at all (the packed cache serves) */
        const int* mp = tdd_view_map(gth->data, s0.M, (long)s0.nk - s0.win, &dd);
        DsAttnArgsT<ORT> g{};
        if ((!dd || mp) && g_fold(s0, gth, &g, band)) { s = g; ga = true; tmap = mp; }
    }
    const long nch = tsk_chunks(s.nk);
    const long need = tsk_ws_bytes(s.M, s.H, s.nk);
    const char* why = nullptr;
    if (!ra || !ra->scratch || ra->scratch_bytes < need) why = "the op's scratch is smaller than the chunk partials";
    else if (!aligned(ra->scratch, 16)) why = "the scratch is not 16-byte aligned";
    else if (s.qr % 8 || !aligned(s.q, 16)) why = "q rows are not 16-byte aligned";
    else if (s.outr % 4 || !aligned(s.out, 8)) why = "out rows are not 8-byte aligned";
    else if ((s.H + 15) / 16 > 65535 || nch > 65535 || ds_tsk_lds() > 65536) why = "the grid / LDS";
    else if (s.cnv && (s.win % 32)) why = "a packed latent's window is not a multiple of 32";
    if (why) {
        if (g_tsk_decl.fetch_add(1, std::memory_order_relaxed) == 0)
            std::fprintf(stderr, "radiance: libr4d: lever TSK DECLINED a decode-band attention (M %d, H %d, %d keys): %s -- that call "
                                 "runs the stock form (its bytes differ: not batch-invariant against the TSK calls)\n",
                         s.M, s.H, s.nk, why);
        return RAD_E_UNSUPPORTED;
    }
    float* wso = (float*)ra->scratch;
    float* wsm = wso + (long)s.M * nch * s.H * kDsAttnD;
    const float sl2 = (float)((double)s.scale * 1.4426950408889634);
    const dim3 grid((unsigned)((s.H + 15) / 16), (unsigned)nch, (unsigned)(s.M < 65535 ? s.M : 65535));
    const DsAttnArgs b = s;
    const int bm = g_tsk_bench.load(std::memory_order_relaxed);
    const int rc = bm == 2 ? RAD_OK
                 : ga ? R4D_EMIT(stream, ds41_attn_tsk_kernel<true>, grid, dim3(128), (uint32_t)ds_tsk_lds(), b, sl2, wso, wsm, (int)nch, tmap)
                      : R4D_EMIT(stream, ds41_attn_tsk_kernel<false>, grid, dim3(128), (uint32_t)ds_tsk_lds(), b, sl2, wso, wsm, (int)nch,
                                 (const int*)nullptr);
    if (rc != RAD_OK || bm == 1) return rc;
    const long n = (long)s.M * s.H * (kDsAttnD / 4);
    /* lever TSKC (DRAFTER track 19.11.2026 round 22; fn4 ds41_tsk 2): the merge's grid stepped past the R9700 full-card cliff
     * (r4d_common.h r4d_cliff_rows). Its 256-thread workgroups are (M x H x 128) / 256 = M x H / 2: at H 16 (64 heads / TP4) a
     * 32-row pass (c16's lanes of 8 x 4, c32's 16 x 2) launches exactly 256 = 2048 waves and a 64-row pass 512: tbench (xeon
     * GPU1, the merge alone) 16.8-16.9 us at 32 rows (8 x 4, 16 x 2, 4 x 8, 32 x 1 alike) vs 8.4 at 24, 10.3-10.5 at 40, 11.4-11.5
     * at 48; served (lq190 stamps) 17.2-17.6 us a call at 32 rows vs 9.1-9.4 at 48 on both nodes. The extra workgroup's threads
     * have i >= M H 128: they store nothing (tsk_merge's `ok`), so the bytes are value 1's. */
    unsigned nb = (unsigned)((n + 255) / 256);
    if (g_tsk.load(std::memory_order_relaxed) >= 2) nb = r4d_cliff_rows(nb, 1, 8);   /* 2, and 3 (= 2 + TDD) */
    return R4D_EMIT(stream, ds41_attn_tsk_merge_kernel<ORT>, dim3(nb), dim3(256), 0u, s,
                    (const float*)wso, (const float*)wsm, (int)nch);
}

/* lu (lever DKV-U, attn_sparse_sink_unpacked's operand): a WMMA pass over the packed latent reads the plan's rows;
 * gth (lever DKV-G, attn_sparse_sink_gathered's): a decode-band pass over the packed latent reads latent_gather's rows.
 * Either absent, or not usable for the pass: today's launches. */
int attn_body(const RadArgs* a, RadStream stream, const RadTensor* lu = nullptr, const RadTensor* gth = nullptr,
              bool lu_full = false) {
    DsAttnArgs s{};
    {
        const int rc = attn_setup(a, &s);
        if (rc != RAD_OK) return rc;
    }
    const long long H = s.H;
    const float scale = s.scale;
    const RadTensor &q = a->t[0], &out = a->t[10];
    const long band = dec_band(a);   /* tp8 loop D25 step 3: kWmRows unless the op declares a wider band */
    /* Prefill heights on WMMA (16-byte q and out rows); the decode band on the scalar kernels
     * below (libref's bits). */
    {
        const int nkt = (s.nk + 15) / 16;
        const long lds = ds_wm_sbuf_off(nkt) + kWmSbufBytes + ((s.cnv || s.wf8) ? kWmNvBytes : 0);
        /* lever DAW: the op's "wm_from" (or the bench pin) takes the WMMA form from that many rows */
        const int wpin = g_wm_from_pin.load(std::memory_order_relaxed);
        const long long wfrom = wpin > 0 ? wpin : r4d_geti_or(a, "wm_from", 0);
        const bool wlow = wfrom >= 1 && s.M >= wfrom && !s.cnv && !s.wf8 && s.nk == s.win;
        if ((s.M > band || wlow) && s.qr % 8 == 0 && s.outr % 8 == 0 && aligned(q.data, 16) &&
            aligned(out.data, 16) && lds <= 65536 && (H + 15) / 16 <= 65535) {
            const unsigned gy = (unsigned)(s.M < 65535 ? s.M : 65535);
            const dim3 grid((unsigned)((H + 15) / 16), gy);
            const float sl2 = (float)((double)scale * 1.4426950408889634);
            const int skp = attn_skip_now();   /* tp8 loop P32 */
            if (s.wf8) {
                if (s.cnv) return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, true, true>), grid, dim3(128), (uint32_t)lds, s, sl2, skp);
                return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, false, true>), grid, dim3(128), (uint32_t)lds, s, sl2, skp);
            }
            long cap = 0;
            if (s.cnv && s.S <= kLuSeqMax && lu_operand(lu, &cap)) {   /* lever DKV-U */
                DsAttnArgsU u{};
                static_cast<DsAttnArgs&>(u) = s;
                u.lu = (uint16_t*)lu->data;
                u.lucap = cap;
                if (lu_full || ds_dkv_nolds() > 0) {   /* the LDS-free packed tiles: the plain form's LDS */
                    if (skp & 4)   /* tp8 loop P32b: GL */
                        return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, true, false, true, true, true, true>), grid,
                                        dim3(128), (uint32_t)(ds_wm_sbuf_off(nkt) + kWmSbufBytes), u, sl2, skp);
                    return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, true, false, true, true, true>), grid,
                                    dim3(128), (uint32_t)(ds_wm_sbuf_off(nkt) + kWmSbufBytes), u, sl2, skp);
                }
                if (skp & 4)
                    return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, true, false, true, true, false, true>), grid,
                                    dim3(128), (uint32_t)lds, u, sl2, skp);
                return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, true, false, true, true>), grid, dim3(128),
                                (uint32_t)lds, u, sl2, skp);
            }
            if (s.cnv && ds_nvfast() > 0)   /* lever DKV-F */
                return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, true, false, true>), grid, dim3(128),
                                (uint32_t)lds, s, sl2, skp);
            if (s.cnv) return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, true>), grid, dim3(128), (uint32_t)lds, s, sl2, skp);
            if (skp & 4)   /* tp8 loop P32b: GL */
                return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, false, false, false, false, false, true>), grid, dim3(128),
                                (uint32_t)lds, s, sl2, skp);
            return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, false>), grid, dim3(128), (uint32_t)lds, s, sl2, skp);
        }
    }
    /* Head group and d split by how many workgroups the rows give. Every choice sums each output
     * in the same order, so the bits do not depend on it. */
    const long rows = s.M;
    if (rows <= band) {   /* lever TSK (fn4 ds41_tsk 1): the compressing layers' decode band (to the op's band: D25 step 3's 64) */
        const int rt = tsk_emit<false>(stream, a, s, gth, band);
        if (rt != RAD_E_UNSUPPORTED) return rt;
    }
    bool tdd_view = false;   /* lever TDD: a deduplicated gathered view is TSK's alone */
    if (gth) tdd_view_map(gth->data, s.M, (long)s.nk - s.win, &tdd_view);
    if (rows <= band && gth && !tdd_view) {   /* lever DKV-G */
        DsAttnArgs g{};
        if (g_fold(s, gth, &g, band)) {
            const int rc = attn_dec_emit<false>(stream, g);
            if (rc != RAD_E_UNSUPPORTED) return rc;
        }
    }
    if (rows <= band) {
        DsAttnArgs g{};
        const int gr = nv_gather(stream, a, s, &g);   /* lever NVG (off unless RADIANCE_DS41_NVGATHER) */
        if (gr != RAD_OK && gr != RAD_E_UNSUPPORTED) return gr;
        if (gr == RAD_OK) {
            const int rc = attn_dec_emit<false>(stream, g);
            if (rc != RAD_E_UNSUPPORTED) return rc;
        }
        const int rc = attn_dec_emit<false>(stream, s);
        if (rc != RAD_E_UNSUPPORTED) return rc;
    }
    int HG = 8, DS = 1;
    if (rows * H < 2048) HG = rows * H >= 512 ? 4 : 2;
    if (HG == 2) DS = 2;
    while (HG > 1 && ds_attn_tile_off(s.nkp, HG) + kDsTileBytes > 65536) HG /= 2;
    if (ds_attn_tile_off(s.nkp, HG) + kDsTileBytes > 65536) return R4D_NO(RAD_E_UNSUPPORTED);
    const unsigned gz = (unsigned)(s.M < 65535 ? s.M : 65535);
    if (DS == 2) {
        if (HG == 2) return attn_emit<2, 2>(stream, s, gz);
        return attn_emit<1, 2>(stream, s, gz);
    }
    switch (HG) {
        case 8: return attn_emit<8, 1>(stream, s, gz);
        case 4: return attn_emit<4, 1>(stream, s, gz);
        case 2: return attn_emit<2, 1>(stream, s, gz);
        default: return attn_emit<1, 1>(stream, s, gz);
    }
}

/* attn_sparse_sink_rope_roundtrip (lever K1 fold d): attn_sparse_sink over operands 0-10, then
 * rope_rows_roundtrip over its `out` with cos_sin (operand 11) at the attention's positions -- the
 * attention output's inverse rope and fp8 round trip (DeepSeek-V4.1's o, before wo_a). A pass of at most
 * kWmRows rows whose geometry the fused epilogue takes (gptj, `off` even so a rotated pair is one thread's
 * column pair, blocks of 32 = a half-wave of column pairs) runs the decode band's kernel with ds_ort_pair in
 * its epilogue: one launch, the bytes of the two. Any other pass (prefill heights, another geometry) issues
 * attn_sparse_sink's launch and then rope_rows_roundtrip's, the two ops themselves. Parameters: the
 * attention's, then rope_rows' rot / off / mode / inverse (n_head = heads, head_dim = dim) and
 * quant_roundtrip's block / format, its scale as `block_scale` (`scale` is the attention's). */
int attn_ort_body(const RadArgs* a, RadStream stream, const RadTensor* lu = nullptr, const RadTensor* gth = nullptr,
                  bool lu_full = false) {
    namespace q = r4d_ds41q;
    if (!a || a->n_t < 12 || !a->t) return RAD_E_INVAL;
    const RadTensor &pos = a->t[7], &out = a->t[10], &cs = a->t[11];
    /* VRAM audit track R: the optional rope_rows (operand 12; 13 after unpacked / gathered) -- the rope's cos_sin rows, one
     * i32 a row, in place of the positions for the rope alone (a reader skips a row < 0 or >= cos_sin's rows as it skipped
     * such a position). Absent (a null tensor): the positions, today's operands. */
    const int rri = (lu || gth) ? 13 : 12;
    const RadTensor* rr = a->n_t > rri && a->t[rri].data ? &a->t[rri] : nullptr;
    long rrs = 0;
    if (rr && (rr->dtype != RAD_I32 || r4d_numel(rr) != out.shape[0] || (rrs = lin_stride(*rr)) < 0))
        return R4D_NO(RAD_E_SHAPE);
    const long long H = r4d_geti_or(a, "heads", 0), D = r4d_geti_or(a, "dim", 0);
    const long long rot = r4d_geti_or(a, "rot", 0), off = r4d_geti_or(a, "off", -1);
    const long long inv = r4d_geti_or(a, "inverse", -1), block = r4d_geti_or(a, "block", 0);
    const char* mode = r4d_gets(a, "mode");
    const char* fs = r4d_gets(a, "format");
    const char* ss = r4d_gets(a, "block_scale");
    if (!mode || !fs || !ss) return R4D_NO(RAD_E_UNSUPPORTED);
    const bool gptj = !std::strcmp(mode, "gptj");
    if (!gptj && std::strcmp(mode, "neox")) return R4D_NO(RAD_E_UNSUPPORTED);
    int fmt, sc;   /* quant_rt_body's names */
    if (!std::strcmp(fs, "fp8_e4m3")) fmt = q::kFp8;
    else if (!std::strcmp(fs, "fp4_e2m1")) fmt = q::kFp4;
    else return R4D_NO(RAD_E_UNSUPPORTED);
    if (!std::strcmp(ss, "ue8m0")) sc = q::kUe8m0;
    else if (!std::strcmp(ss, "e4m3") && fmt == q::kFp4) sc = q::kE4m3;
    else if (!std::strcmp(ss, "f32") && fmt == q::kFp8) sc = q::kScaleF32;
    else return R4D_NO(RAD_E_UNSUPPORTED);
    if (H < 1 || D < 2 || rot < 2 || (rot & 1) || off < 0 || off + rot > D || (inv != 0 && inv != 1) ||
        block < 1 || (H * D) % block)
        return R4D_NO(RAD_E_SHAPE);
    /* rope_rows_body's angle plane */
    if (!cs.data || !pos.data || !out.data || cs.dtype != RAD_F32 || cs.rank != 2 || cs.shape[1] != rot ||
        out.rank != 2)
        return R4D_NO(RAD_E_SHAPE);
    const long band = dec_band(a);   /* tp8 loop D25 step 3 */
    if (out.shape[0] <= band && gptj && !(off & 1) && block == 32) {
        DsAttnArgs s{};
        const int rc = attn_setup(a, &s);
        if (rc != RAD_OK) return rc;
        DsAttnArgsOrt so{};
        static_cast<DsAttnArgs&>(so) = s;
        so.o.cs = (const float*)cs.data;
        so.o.cp = (long)cs.stride[0];
        so.o.cst = (long)cs.stride[1];
        so.o.tab_rows = (long)cs.shape[0];
        so.o.off = (int)off;
        so.o.half = (int)(rot / 2);
        so.o.fmt = fmt;
        so.o.sc = sc;
        so.o.sign = inv ? -1.0f : 1.0f;
        so.o.rpos = rr ? (const int*)rr->data : s.pos;   /* track R: absent, the attention's positions as before */
        so.o.rps = rr ? rrs : s.ps;
        {   /* lever TSK (fn4 ds41_tsk 1): the compressing layers' decode band, the epilogue in its merge */
            const int rt = tsk_emit<true>(stream, a, so, gth, band);
            if (rt != RAD_E_UNSUPPORTED) return rt;
        }
        DsAttnArgsOrt sg{};
        bool tdd_view = false;   /* lever TDD: a deduplicated gathered view is TSK's alone */
        if (gth) tdd_view_map(gth->data, so.M, (long)so.nk - so.win, &tdd_view);
        if (gth && !tdd_view && g_fold(so, gth, &sg, band)) {   /* lever DKV-G */
            const int rc4 = attn_dec_emit<true>(stream, sg);
            if (rc4 != RAD_E_UNSUPPORTED) return rc4;
        }
        const int gr = nv_gather(stream, a, so, &sg);   /* lever NVG (off unless RADIANCE_DS41_NVGATHER) */
        if (gr != RAD_OK && gr != RAD_E_UNSUPPORTED) return gr;
        if (gr == RAD_OK) {
            const int rc3 = attn_dec_emit<true>(stream, sg);
            if (rc3 != RAD_E_UNSUPPORTED) return rc3;
        }
        const int rc2 = attn_dec_emit<true>(stream, so);
        if (rc2 != RAD_E_UNSUPPORTED) return rc2;
    }
    /* the two launches: attn_sparse_sink, then rope_rows_roundtrip over out at its own parameters */
    {
        const int rc = attn_body(a, stream, lu, gth, lu_full);
        if (rc != RAD_OK) return rc;
    }
    auto pint = [](const char* k, long long v) { RadParam r{}; r.key = k; r.kind = RAD_P_INT; r.ival = v; return r; };
    auto pstr = [](const char* k, const char* v) { RadParam r{}; r.key = k; r.kind = RAD_P_STR; r.sval = v; return r; };
    RadParam pp[] = { pint("M", out.shape[0]), pint("n_head", H), pint("head_dim", D), pint("rot", rot),
                      pint("off", off), pstr("mode", mode), pint("inverse", inv), pint("block", block),
                      pstr("format", fs), pstr("scale", ss), pstr("dtype", "bf16") };
    RadTensor tt[3] = { out, cs, rr ? *rr : pos };   /* track R: rope_rows where given */
    RadArgs ra = *a;
    ra.t = tt;
    ra.n_t = 3;
    ra.p = pp;
    ra.n_p = (int)(sizeof(pp) / sizeof(pp[0]));
    return r4d_rad_rope_rows_roundtrip(&ra, stream);
}

std::atomic<int> g_dqr_abl{0};   /* bench only: r4d_dqr_abl_pin */
/* attn_sparse_sink_dqr (lever DQR, DRAFTER track 21.11.2026 round 69): ds41_rope_rows (forward) over q at qpos (operand 12),
 * then attn_sparse_sink (operands 0-10), then rope_rows_roundtrip (inverse) over out at qpos with cos_sin (operand 11) -- the
 * DSpark stage's q_rope -> attention -> o_rope / o_q (DOF: o_f) as ONE launch of the WMMA form (ds41_attn_sparse_sink_wm_kernel
 * QO). Served only where that form takes every pass: the plain bf16 window (ratio 0, no latent / window format), wm_from >= 1
 * at M >= wm_from (lever DAW) or M above the decode band, gptj, off even, block 32, the kernel's alignment and LDS. Anything
 * else is refused (q is the op's input: the chain's in-place rope of q has no place here; the arch declares it only where
 * this holds). Parameters: attn_sparse_sink's, then rot / off / mode (n_head = heads, head_dim = dim; q forward, out inverse),
 * block / format / block_scale (quant_roundtrip's). */
int attn_dqr_body(const RadArgs* a, RadStream stream) {
    namespace q = r4d_ds41q;
    if (!a || a->n_t < 13 || !a->t) return RAD_E_INVAL;
    const RadTensor &qt = a->t[0], &out = a->t[10], &cs = a->t[11], &qpos = a->t[12];
    const long long rot = r4d_geti_or(a, "rot", 0), off = r4d_geti_or(a, "off", -1), block = r4d_geti_or(a, "block", 0);
    const long long orp = r4d_geti_or(a, "out_rope", -1);   /* 1: + the output's rope / round trip; 0: q's rope only */
    const bool ort = orp == 1;
    const char* mode = r4d_gets(a, "mode");
    const char* fs = r4d_gets(a, "format");
    const char* ss = r4d_gets(a, "block_scale");
    if (!mode || !fs || !ss || std::strcmp(mode, "gptj") || (orp != 0 && orp != 1)) return R4D_NO(RAD_E_UNSUPPORTED);
    int fmt, sc;   /* quant_rt_body's names */
    if (!std::strcmp(fs, "fp8_e4m3")) fmt = q::kFp8;
    else if (!std::strcmp(fs, "fp4_e2m1")) fmt = q::kFp4;
    else return R4D_NO(RAD_E_UNSUPPORTED);
    if (!std::strcmp(ss, "ue8m0")) sc = q::kUe8m0;
    else if (!std::strcmp(ss, "e4m3") && fmt == q::kFp4) sc = q::kE4m3;
    else if (!std::strcmp(ss, "f32") && fmt == q::kFp8) sc = q::kScaleF32;
    else return R4D_NO(RAD_E_UNSUPPORTED);
    DsAttnArgs s{};
    {
        const int rc = attn_setup(a, &s);
        if (rc != RAD_OK) return rc;
    }
    const long long D = kDsAttnD;
    /* heads % 16: the epilogue's loop runs every step over whole waves (r4d_xor_max<4>'s DPP) */
    if (rot < 2 || (rot & 1) || off < 0 || (off & 1) || off + rot > D || block != 32 || s.cnv || s.wf8 || s.nk != s.win || s.H % 16)
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (!cs.data || cs.dtype != RAD_F32 || cs.rank != 2 || cs.shape[1] != rot || !qpos.data || qpos.dtype != RAD_I32 ||
        r4d_numel(&qpos) != s.M)
        return R4D_NO(RAD_E_SHAPE);
    const long qps = lin_stride(qpos);
    if (qps < 0) return R4D_NO(RAD_E_SHAPE);
    const long band = dec_band(a);
    const int nkt = (s.nk + 15) / 16;
    /* the plain form's LDS + the NV transposing region it never touches (the q table sits past it) + q's roped columns */
    const long lds = ds_wm_sbuf_off(nkt) + kWmSbufBytes + kWmNvBytes + 16 * rot * 2;
    const int wpin = g_wm_from_pin.load(std::memory_order_relaxed);
    const long long wfrom = wpin > 0 ? wpin : r4d_geti_or(a, "wm_from", 0);
    const bool wlow = wfrom >= 1 && s.M >= wfrom;
    if ((off & 7) || (rot & 7)) return R4D_NO(RAD_E_UNSUPPORTED);   /* Q^T's 8-column chunks wholly in or out of the rope */
    if (!(s.M > band || wlow) || s.qr % 8 || s.outr % 8 || !aligned(qt.data, 16) || !aligned(out.data, 16) || lds > 65536 ||
        (s.H + 15) / 16 > 65535)
        return R4D_NO(RAD_E_UNSUPPORTED);
    DsAttnArgsQo so{};
    static_cast<DsAttnArgs&>(so) = s;
    so.o.cs = (const float*)cs.data;
    so.o.cp = (long)cs.stride[0];
    so.o.cst = (long)cs.stride[1];
    so.o.tab_rows = (long)cs.shape[0];
    so.o.off = (int)off;
    so.o.half = (int)(rot / 2);
    so.o.fmt = fmt;
    so.o.sc = sc;
    so.o.sign = -1.0f;   /* out: rope_rows inverse 1 */
    so.qsign = 1.0f;     /* q: rope_rows inverse 0 */
    so.qpos = (const int*)qpos.data;
    so.qps = qps;
    so.abl = g_dqr_abl.load(std::memory_order_relaxed);
    const unsigned gy = (unsigned)(s.M < 65535 ? s.M : 65535);
    const dim3 grid((unsigned)((s.H + 15) / 16), gy);
    const float sl2 = (float)((double)s.scale * 1.4426950408889634);
    const int skp = attn_skip_now();   /* tp8 loop P32 */
    if (ort) {   /* out_rope 1: q's rope + the output's rope / round trip (QO 3) */
        if (skp & 4)   /* tp8 loop P32b: GL */
            return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, false, false, false, false, false, true, 3>), grid, dim3(128),
                            (uint32_t)lds, so, sl2, skp);
        return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, false, false, false, false, false, false, 3>), grid, dim3(128),
                        (uint32_t)lds, so, sl2, skp);
    }
    if (skp & 4)   /* out_rope 0: q's rope only (QO 1); out = attn_sparse_sink's */
        return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, false, false, false, false, false, true, 1>), grid, dim3(128),
                        (uint32_t)lds, so, sl2, skp);
    return R4D_EMIT(stream, (ds41_attn_sparse_sink_wm_kernel<true, false, false, false, false, false, false, 1>), grid, dim3(128),
                    (uint32_t)lds, so, sl2, skp);
}

/* Levers DKV-U / DKV-G: the packed compressed cache, its block table and cu_seqlens as attn_sparse_sink's operands
 * 4 / 5 / 8 (dim 512, latent_format nvfp4, `ratio`) into s; RAD_OK or the refusal. */
int lat_setup(const RadArgs* a, const RadTensor& cc, const RadTensor& cbt, const RadTensor& cu, DsAttnArgs* res) {
    const long long D = r4d_geti_or(a, "dim", 0), ratio = r4d_geti_or(a, "ratio", 0);
    const char* lf = r4d_gets(a, "latent_format");
    if (D != kDsAttnD || ratio < 1 || ratio > 64 || !lf || std::strcmp(lf, "nvfp4")) return R4D_NO(RAD_E_UNSUPPORTED);
    const long long cslots = ds_nv4_bytes((int)D) / 2;
    if (!cc.data || !cbt.data || !cu.data || cc.rank != 4 || cc.shape[1] != 1 || cc.shape[3] * ratio != cslots ||
        cc.shape[2] % ratio || cbt.rank != 2 || r4d_numel(&cu) < 2 || cbt.shape[0] < r4d_numel(&cu) - 1 ||
        !aligned(cc.data, 16) || cbt.shape[1] > INT_MAX || cc.shape[2] > INT_MAX)
        return R4D_NO(RAD_E_SHAPE);
    if (cc.dtype != RAD_BF16 || cbt.dtype != RAD_I32 || cu.dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    const long cs = lin_stride(cu);
    if (cs < 0) return R4D_NO(RAD_E_SHAPE);
    DsAttnArgs s{};
    s.cc = (const uint16_t*)cc.data;
    s.cbt = (const int*)cbt.data;
    s.cu = (const int*)cu.data;
    s.cbtr = (long)cbt.stride[0];
    s.cbtc = (long)cbt.stride[1];
    s.ncblk = (long)cc.shape[0];
    if (const R4dKvHb* hb = r4d_kvhb_find(cc.data)) {   /* KVRAM */
        s.cres = hb->res;
        s.chost = hb->host;
        s.ncblk = hb->n_blocks;
    }
    s.cs = cs;
    s.ncbt = (int)cbt.shape[1];
    s.cbs = (int)cc.shape[2];
    s.ratio = (int)ratio;
    s.cnv = 1;
    s.cslot = (int)cc.shape[3];
    s.S = (int)(r4d_numel(&cu) - 1);
    *res = s;
    return RAD_OK;
}

/* latent_unpack (lever DKV-U): comp_cache, comp_bt, positions, cu_seqlens -> unpacked [rows][k dim] (the plan's rows;
 * attn_sparse_sink_unpacked's operand for the same pass). A pass of more than kLuSeqMax sequences writes nothing (the
 * attention then takes none of it: the same rule there). */
int lu_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5 || !a->t) return RAD_E_INVAL;
    const RadTensor &pos = a->t[2], &u = a->t[4];
    DsAttnArgsU s{};
    {
        const int rc = lat_setup(a, a->t[0], a->t[1], a->t[3], &s);
        if (rc != RAD_OK) return rc;
    }
    long cap = 0;
    const long ps = lin_stride(pos);
    if (!pos.data || pos.dtype != RAD_I32 || ps < 0 || r4d_numel(&pos) < 1 || r4d_numel(&pos) > INT_MAX ||
        !lu_operand(&u, &cap))
        return R4D_NO(RAD_E_SHAPE);
    s.pos = (const int*)pos.data;
    s.ps = ps;
    s.M = (int)r4d_numel(&pos);
    s.lu = (uint16_t*)u.data;
    s.lucap = cap;
    if (s.S > kLuSeqMax) return RAD_OK;
    const long wg = (cap + 7) / 8;
    return R4D_EMIT(stream, ds41_latent_unpack_nv4_kernel, dim3((unsigned)(wg < 1024 ? wg : 1024)), dim3(256), 0u, s);
}

/* latent_gather (lever DKV-G): comp_cache, comp_bt, sel, cu_seqlens -> gathered [M][topk dim]: row m's valid selection
 * j unpacked at gathered[m][j dim, (j + 1) dim) by lever NVG's gather kernel (its checks and bytes); the other
 * selections' rows are not written. */
int lg_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5 || !a->t) return RAD_E_INVAL;
    const RadTensor &sel = a->t[2], &g = a->t[4];
    DsAttnArgs s{};
    {
        const int rc = lat_setup(a, a->t[0], a->t[1], a->t[3], &s);
        if (rc != RAD_OK) return rc;
    }
    const long long topk = r4d_geti_or(a, "topk", 0);
    if (topk < 1 || topk > 2048 || !sel.data || sel.rank != 2 || sel.shape[1] != topk || sel.shape[0] < 1 ||
        sel.shape[0] > 65535 || !g.data || g.rank != 2 || g.shape[0] < sel.shape[0] || g.shape[1] < topk * kDsAttnD ||
        g.stride[1] != 1 || (g.stride[0] % 8) || !aligned(g.data, 16))
        return R4D_NO(RAD_E_SHAPE);
    if (sel.dtype != RAD_I32 || g.dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    s.sel = (const int*)sel.data;
    s.selr = (long)sel.stride[0];
    s.selc = (long)sel.stride[1];
    s.M = (int)sel.shape[0];
    s.win = 0;
    s.nk = (int)topk;
    int* const map = tdd_gather_map(g.data, (long)s.M, (long)topk);   /* lever TDD */
    return R4D_EMIT(stream, ds41_latent_gather_nv4_kernel, dim3((unsigned)((topk + 7) / 8), (unsigned)s.M), dim3(256), 0u,
                    s, (uint16_t*)g.data, (long)g.stride[0], map);
}

}  // namespace

/* entry_store's format mxfp4 (r4d_ds41_elem.hip's entry_store_body hands it over): x [W, n] bf16, n a
 * multiple of 32 up to 1024, into block page[w] of a cache [blocks, heads, block_size, slot] whose
 * heads x block_size x slot bf16 slots hold ds_mx4_bytes(n) bytes. */
extern "C" int r4d_ds41_entry_store_mx4(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &page = a->t[1], &cache = a->t[2];
    const long n = (long)r4d_geti_or(a, "n", 0), bs = (long)r4d_geti_or(a, "block_size", 0);
    if (n < 32 || n > 1024 || n % 32 || bs < 1 || x.rank != 2 || x.shape[0] < 1 || x.shape[1] != n ||
        r4d_numel(&page) < x.shape[0] || cache.rank != 4 || cache.shape[2] != bs ||
        cache.shape[1] * cache.shape[2] * cache.shape[3] * 2 != ds_mx4_bytes((int)n) || x.stride[1] != 1 ||
        !aligned(cache.data, 16))
        return R4D_NO(RAD_E_SHAPE);
    if (x.dtype != RAD_BF16 || page.dtype != RAD_I32 || cache.dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const long W = x.shape[0], pgs = lin_stride(page);
    if (pgs < 0) return R4D_NO(RAD_E_SHAPE);
    const unsigned g = (unsigned)(W < 65535 ? W : 65535);
    if (const R4dKvHb* hb = r4d_kvhb_find(cache.data)) {   /* KVIX: both copies */
        if (hb->row != (long)ds_mx4_bytes((int)n)) return R4D_NO(RAD_E_SHAPE);   /* one entry a block */
        return R4D_EMIT(stream, ds41_entry_store_mx4_kernel, dim3(g), dim3((unsigned)n), 0u, (const uint16_t*)x.data,
                        (long)x.stride[0], (const int32_t*)page.data, pgs, (unsigned char*)cache.data, hb->n_blocks, (int)n,
                        W, hb->res, (unsigned char*)hb->host);
    }
    return R4D_EMIT(stream, ds41_entry_store_mx4_kernel, dim3(g), dim3((unsigned)n), 0u, (const uint16_t*)x.data,
                    (long)x.stride[0], (const int32_t*)page.data, pgs, (unsigned char*)cache.data,
                    (long)cache.shape[0], (int)n, W, (const int32_t*)nullptr, (unsigned char*)nullptr);
}

/* entry_store's format nvfp4 (entry_store_body hands it over): x [W, n] bf16, n a multiple of 16 up to
 * 1024, into block page[w] of a cache [blocks, heads, block_size, slot] whose bf16 slots hold
 * ds_nv4_bytes(n) bytes. */
extern "C" int r4d_ds41_entry_store_nv4(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &page = a->t[1], &cache = a->t[2];
    const long n = (long)r4d_geti_or(a, "n", 0), bs = (long)r4d_geti_or(a, "block_size", 0);
    if (n < 32 || n > 1024 || n % 32 || bs < 1 || x.rank != 2 || x.shape[0] < 1 || x.shape[1] != n ||
        r4d_numel(&page) < x.shape[0] || cache.rank != 4 || cache.shape[2] != bs ||
        cache.shape[1] * cache.shape[2] * cache.shape[3] * 2 != ds_nv4_bytes((int)n) || x.stride[1] != 1 ||
        !aligned(cache.data, 16))
        return R4D_NO(RAD_E_SHAPE);
    if (x.dtype != RAD_BF16 || page.dtype != RAD_I32 || cache.dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const long W = x.shape[0], pgs = lin_stride(page);
    if (pgs < 0) return R4D_NO(RAD_E_SHAPE);
    const unsigned g = (unsigned)(W < 65535 ? W : 65535);
    if (const R4dKvHb* hb = r4d_kvhb_find(cache.data)) {   /* KVRAM: both copies */
        if (hb->row != (long)ds_nv4_bytes((int)n)) return R4D_NO(RAD_E_SHAPE);   /* one entry a block */
        /* tp8 loop D136 (lever KMS): RADIANCE_KVRAM_STORE16=1 (read once) -- the mirror row in 16-byte stores; unset = byte stores */
        static const int kms = [] {
            const char* e = std::getenv("RADIANCE_KVRAM_STORE16");
            const int on = e && e[0] == '1' && !e[1] ? 1 : 0;
            if (on) std::fprintf(stderr, "libr4d: RADIANCE_KVRAM_STORE16=1 (tp8 loop D136, lever KMS): entry_store nvfp4 writes a "
                                         "host-backed group's mirror row in 16-byte stores (the same bytes)\n");
            return on;
        }();
        const bool wide = kms && aligned(hb->host, 16) && hb->row % 16 == 0;
        return R4D_EMIT(stream, ds41_entry_store_nv4_kernel, dim3(g), dim3((unsigned)n), 0u, (const uint16_t*)x.data,
                        (long)x.stride[0], (const int32_t*)page.data, pgs, (unsigned char*)cache.data, hb->n_blocks, (int)n,
                        W, hb->res, (unsigned char*)hb->host, wide ? 1 : 0);
    }
    return R4D_EMIT(stream, ds41_entry_store_nv4_kernel, dim3(g), dim3((unsigned)n), 0u, (const uint16_t*)x.data,
                    (long)x.stride[0], (const int32_t*)page.data, pgs, (unsigned char*)cache.data,
                    (long)cache.shape[0], (int)n, W, (const int32_t*)nullptr, (unsigned char*)nullptr, 0);
}

extern "C" int r4d_rad_ds41_index_score(const RadArgs* a, RadStream stream) {
    return index_score_body(a, stream);
}
/* Levers IX-LDSR2 / IX-NI (ds41-int9b): the fn4 switches' state (r4d_ds41_ggml.hip's rad_fn4_*), the counters and the
 * selftest's mutation hook. */
int r4d_ix_lds_get() { return ix_lds_on(); }
int r4d_ix_ni_get() { return ix_ni_on(); }
void r4d_ix_lds_set(int v) { g_ix_lds.store(v >= 0 && v <= 127 ? v : 0, std::memory_order_relaxed); }   /* bit 0 IX-LDSR2, bit 1 IXW, bit 2 BFR, bit 3 MXU, bit 4 IX-LDSM (bit 5 its 64-entry spans), bit 6 TK2 (index_topk, tp8 loop P99) */
void r4d_ix_ni_set(int v) { g_ix_ni.store(v ? 1 : 0, std::memory_order_relaxed); }
extern "C" void r4d_ix_mutate(int which) { g_ix_mut.store(which, std::memory_order_relaxed); }
#ifdef R4D_EMU_HOST
/* tests/r4d_emu ds41idx (f), tp8 loop LC5 (a): one code word at one scale byte through ds_mx4_unpack8 (old4) and lever MXU's
 * ds_mx4_unpack8_fast (fast4) -- the exhaustive check of the two unpacks (host builds only). */
extern "C" void r4d_emu_mx4_unpack(uint32_t w, uint32_t e, uint32_t* old4, uint32_t* fast4) {
    const uint4 o = ds_mx4_unpack8(w, e), f = ds_mx4_unpack8_fast(w, ds_mx4_scale(e));
    old4[0] = o.x; old4[1] = o.y; old4[2] = o.z; old4[3] = o.w;
    fast4[0] = f.x; fast4[1] = f.y; fast4[2] = f.z; fast4[3] = f.w;
}
#endif
/* out[0] LDS-form launches, [1] their rows (the run rows each launch holds), [2] index_score launches under ix_ni, [3]
 * index_candidates launches under ix_ni; every rank's launches summed, cumulative. Returns how many it wrote (4); with
 * n >= 5 also [4] = WMMA-form launches under lever BFR (ix_lds bit 2, tp8 loop P38) and returns 5; with n >= 6 also [5] =
 * WMMA-form launches over MXFP4 keys under lever MXU (ix_lds bit 3, tp8 loop LC5 (a)) and returns 6; with n >= 7 also [6] =
 * launches of lever IX-LDSM's form (ix_lds bit 4, tp8 loop R94; also counted in [0] / [1]) and returns 7; with n >= 8 also [7] =
 * index_topk launches of lever TK2's kernel (ix_lds bit 6, tp8 loop P99) and returns 8. */
extern "C" int rad_ix_stats(long long* out, int n) {
    if (!out || n < 4) return 0;
    out[0] = g_ix_lds_launch.load(std::memory_order_relaxed);
    out[1] = g_ix_lds_rows.load(std::memory_order_relaxed);
    out[2] = g_ix_ni_launch.load(std::memory_order_relaxed);
    out[3] = g_ix_ni_cand.load(std::memory_order_relaxed);
    if (n < 5) return 4;
    out[4] = g_ix_bfr_launch.load(std::memory_order_relaxed);
    if (n < 6) return 5;
    out[5] = g_ix_mxu_launch.load(std::memory_order_relaxed);
    if (n < 7) return 6;
    out[6] = g_ix_ldsm_launch.load(std::memory_order_relaxed);
    if (n < 8) return 7;
    out[7] = g_ix_tk2_launch.load(std::memory_order_relaxed);
    return 8;
}
/* Lever TK2 (tp8 loop P99): the current device's row counters (counted only under RADIANCE_DS41_TK2_STATS=1 or after
 * rad_ix_tk2_count(1)): out[0] rows compacted at 11 bits, [1] at 22 bits, [2] not fitting (4 plane reads, as stock), [3]
 * every candidate taken, [4] rows of at most 8,192 keys (stock); a blocking read. reset != 0 zeroes them after the read.
 * Returns how many it wrote (5), 0 on a short buffer or a failed read. */
extern "C" int rad_ix_tk2_rows(unsigned long long* out, int n, int reset) {
    if (!out || n < 5) return 0;
    if (hipMemcpyFromSymbol(out, HIP_SYMBOL(g_tk2_rows), 5 * sizeof(unsigned long long), 0, hipMemcpyDeviceToHost) != hipSuccess)
        return 0;
    if (reset) {
        const unsigned long long zero[5] = { 0, 0, 0, 0, 0 };
        (void)hipMemcpyToSymbol(HIP_SYMBOL(g_tk2_rows), zero, sizeof zero, 0, hipMemcpyHostToDevice);
    }
    return 5;
}
/* Counting on (1) / back to the start env's (0) for the selftest and the emulator, which cannot set the env before load. */
extern "C" void rad_ix_tk2_count(int on) { g_tk2_count.store(on ? 1 : 0, std::memory_order_relaxed); }
extern "C" int r4d_rad_ds41_index_candidates(const RadArgs* a, RadStream stream) {
    return index_candidates_body(a, stream);
}
extern "C" int r4d_rad_ds41_index_topk(const RadArgs* a, RadStream stream) {
    return index_topk_body(a, stream);
}
/* Called at declare with the band's bound and no tensors: the split's partials for up to
 * kDsSplitRows rows of `width` positions; 0 (no split) when a row is short. */
extern "C" int64_t r4d_rad_ds41_index_topk_scratch(const RadArgs* a) {
    long long topk, ratio;
    if (index_topk_params(a, &topk, &ratio) != RAD_OK) return 0;
    long long M = r4d_geti_or(a, "M", kDsSplitRows);
    if (M < 1 || M > kDsSplitRows) M = kDsSplitRows;
    return topk_split_bytes((long)M, (long)r4d_geti_or(a, "width", 0), (long)topk);
}
/* Lever NVG's scratch (attn_sparse_sink and attn_sparse_sink_rope_roundtrip): the knob's rows (at most the band's
 * upper bound) x topk unpacked entries of D bf16 when the op reads the packed latent and the knob is on; else none,
 * so unset the arena is today's. */
extern "C" int64_t r4d_rad_ds41_attn_sparse_sink_scratch(const RadArgs* a) {
    const int64_t nvg = [a]() -> int64_t {
        const int cap = ds_nvgather();
        if (cap < 1) return 0;
        const char* lf = r4d_gets(a, "latent_format");
        if (!lf || std::strcmp(lf, "nvfp4") || r4d_geti_or(a, "ratio", 0) < 1) return 0;
        long long M = r4d_geti_or(a, "M", cap);
        const long long topk = r4d_geti_or(a, "topk", 0);
        if (M < 1 || M > cap) M = cap;
        if (topk < 1 || topk > 2048) return 0;
        return (int64_t)ds_nvgather_bytes((long)M, (long)topk);
    }();
    /* Lever TSK (RADIANCE_DS41_TSK at load; unset: nothing): the chunk partials of the band's rows (at most kWmRows) on a
     * compressing layer. TSK's launches do not take NVG's gather (one region, the larger of the two). */
    int64_t tsk = 0;
    if (tsk_env() >= 0 && r4d_geti_or(a, "ratio", 0) >= 1) {
        const long bnd = dec_band(a);   /* the op's decode band: kWmRows, or 64 under D25 step 3 */
        long long M = r4d_geti_or(a, "M", bnd);
        if (M < 1 || M > bnd) M = bnd;
        const long long H = r4d_geti_or(a, "heads", 0), win = r4d_geti_or(a, "window", 0), topk = r4d_geti_or(a, "topk", 0);
        if (H >= 1 && H <= 4096 && win >= 1 && win <= 1024 && topk >= 1 && topk <= 2048)
            tsk = (int64_t)tsk_ws_bytes((long)M, (long)H, (long)(win + topk));
    }
    return nvg > tsk ? nvg : tsk;
}
/* Lever TSK's fn4 switch ds41_tsk (r4d_ds41_ggml.hip's rad_fn4_*): 1 only when RADIANCE_DS41_TSK sized the scratch at load. */
bool r4d_tsk_known(int v) { return v == 0 || (v >= 1 && v <= 3 && tsk_env() >= 0); }
int r4d_tsk_get() { return g_tsk.load(std::memory_order_relaxed); }
void r4d_tsk_set(int v) { g_tsk.store(v >= 1 && v <= 3 && tsk_env() >= 0 ? v : 0, std::memory_order_relaxed); }
/* bench only (tools/dbench/tbench, round 22): 1 = TSK without its merge launch, 2 = the merge alone (prices the merge) */
void r4d_tsk_bench_nomerge(int v) { g_tsk_bench.store(v == 1 || v == 2 ? v : 0, std::memory_order_relaxed); }
/* lever TDD (round 38): a bench's override of the switch (-1 = ds41_tsk 3 decides) */
void r4d_tdd_set(int v) { g_tdd.store(v < 0 ? -1 : (v ? 1 : 0), std::memory_order_relaxed); }
extern "C" long long r4d_tsk_declines() { return g_tsk_decl.load(std::memory_order_relaxed); }
extern "C" int r4d_rad_ds41_attn_sparse_sink(const RadArgs* a, RadStream stream) {
    return attn_body(a, stream);
}
/* The decode band's form pin for benches (g_dec_pin; -1 = the rule). */
extern "C" void r4d_attn_dec_pin(int c) { g_dec_pin.store(c, std::memory_order_relaxed); }
extern "C" void r4d_attn_wqa(int on) { g_dec_wqa.store(on, std::memory_order_relaxed); }
/* tp8 loop D26: fn4 ds41_attn_dec's state (r4d_ds41_ggml.hip's rad_fn4_*; the r4d_emu test sets it directly) and how many
 * launches it moved off form 4 (cumulative, every rank). */
extern "C" int r4d_attn_dec_sw_get() { return dec_sw_now(); }
extern "C" int r4d_attn_dec_sw_known(int v) { return v >= 0 && v <= 99 ? 1 : 0; }   /* 8 / 9: forms 7 / 8 (D26 step 2); 10 .. 99 the height split TU */
extern "C" int r4d_attn_dec_sw_set(int v) {
    if (!r4d_attn_dec_sw_known(v)) return -1;
    g_dec_sw.store(v, std::memory_order_relaxed);
    return 1;
}
extern "C" long long r4d_attn_dec_sw_calls() { return g_dec_sw_calls.load(std::memory_order_relaxed); }
extern "C" void r4d_attn_wm_from(int rows) { g_wm_from_pin.store(rows > 0 ? rows : 0, std::memory_order_relaxed); }
/* tp8 loop P32: the WMMA prefill attention's empty-tile skip for benches / tests (0 off, 1 on, -1 = RADIANCE_DS41_ATTN_SKIP) */
extern "C" void r4d_attn_skip_pin(int v) { g_attn_skip_pin.store(v < 0 ? -1 : (v == 2 || v == 3 ? v : (v ? 1 : 0)), std::memory_order_relaxed); }
extern "C" int r4d_rad_ds41_attn_sparse_sink_rope_roundtrip(const RadArgs* a, RadStream stream) {
    return attn_ort_body(a, stream);
}
/* lever DQR (DRAFTER track round 69): the DSpark stage's q rope + attention + output rope / round trip, one WMMA launch */
extern "C" int r4d_rad_ds41_attn_sparse_sink_dqr(const RadArgs* a, RadStream stream) { return attn_dqr_body(a, stream); }
extern "C" void r4d_dqr_abl_pin(int v) { g_dqr_abl.store(v & 3, std::memory_order_relaxed); }   /* bench only (tools/dbench/dqr) */
/* Levers DKV-U / DKV-G (14.11.2026): latent_unpack / latent_gather and the attentions over their rows (the op's operands,
 * then `unpacked` / `gathered`: operand 11 of attn_sparse_sink's forms, 12 of the rope_roundtrip fold's). */
extern "C" int r4d_rad_ds41_latent_unpack(const RadArgs* a, RadStream stream) { return lu_body(a, stream); }
extern "C" int r4d_rad_ds41_latent_gather(const RadArgs* a, RadStream stream) { return lg_body(a, stream); }
extern "C" int r4d_rad_ds41_attn_sparse_sink_unpacked(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 12 || !a->t) return RAD_E_INVAL;
    return attn_body(a, stream, &a->t[11], nullptr, r4d_geti_or(a, "plan_full", 0) == 1);
}
extern "C" int r4d_rad_ds41_attn_sparse_sink_rope_roundtrip_unpacked(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 13 || !a->t) return RAD_E_INVAL;
    return attn_ort_body(a, stream, &a->t[12], nullptr, r4d_geti_or(a, "plan_full", 0) == 1);
}
extern "C" int r4d_rad_ds41_attn_sparse_sink_gathered(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 12 || !a->t) return RAD_E_INVAL;
    return attn_body(a, stream, nullptr, &a->t[11]);
}
extern "C" int r4d_rad_ds41_attn_sparse_sink_rope_roundtrip_gathered(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 13 || !a->t) return RAD_E_INVAL;
    return attn_ort_body(a, stream, nullptr, &a->t[12]);
}
