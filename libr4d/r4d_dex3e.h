/* r4d_dex3e.h -- lever DEX3's acceptance-pricing arm DEX3E (DRAFTER track 23.11.2026 round 148). Pure host, header only.
 *
 * DEX3 asks whether the drafter's routed experts may be requantised from MXFP4 (4.25 bits) to the trunk's 2-bit EXL3
 * trellis: the op gets 5.4 / 3.4 % faster (r147a), and pays only if the drafts it proposes stay as good. Their inputs
 * come from the trunk, so the price in accepted drafts can only be read in serving. This arm gives the served drafter
 * weights carrying the error such a requant would: RADIANCE_DS41_DSPARK_DEX3E=<D> (0 <= D <= 0.5) makes the IL relayout
 * (r4d_ds41_ggml_layout.cpp, moe_gemm_mxil / moe_gemm_mxil_glu: only the drafter's routed experts take that layout)
 * replace each matrix's values x by the Gaussian test channel of a quantiser of relative mean squared error D,
 *
 *     y = (1 - D) x + sqrt((1 - D) D) s z,      E[(y - x)^2] = D s^2,
 *
 * s^2 the mean square of x over the value's tile (16 rows x 64 columns: an EXL3 2-bit tensor's error is white inside its
 * 128 x 128 Hadamard blocks, at the variance its row and column scales give that neighbourhood), z ~ N(0, 1) from a hash
 * of (matrix content, row, column) -- the same bytes on every run, thread and rank order -- and writes y back as MXFP4
 * (per block of 32 the E8M0 exponent of the smaller squared error of the two that fit its largest value, codes rounded
 * to the nearest E2M1 value). The re-encode adds MXFP4's own rounding (+0.008 of relative squared error on the real
 * experts, kit/r148/dex3eh.cpp), so D = 0.057 gives the 0.065 an EXL3 2-bit mul1 requant without a Hessian measures on
 * them (kit/r148/exl3mse.py: plain Viterbi over 2^16 states on the regularised 16 x 16 tiles). D = 0 leaves the bytes
 * (the hook's plumbing and its stderr line alone). Unset or empty: nothing runs, the relayout's bytes are the tag's.
 * Proposals change, verified text does not (rule B: verification keeps the text).
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace r4d_dex3e {

/* block_mxfp4 (ggml): byte 0 the E8M0 exponent e, bytes 1..16 the codes, qs[j] low nibble = element j, high = j + 16;
 * a value is kv[code] * 2^(e - 128), kv = 2 x E2M1. */
constexpr int kBlk = 17;
static const int kKv[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

/* The env, read once: D, or -1 (off). */
inline double env_d() {
    static const double d = [] {
        const char* s = std::getenv("RADIANCE_DS41_DSPARK_DEX3E");
        if (!s || !*s) return -1.0;
        char* e = nullptr;
        const double v = std::strtod(s, &e);
        if (e == s || *e || !(v >= 0.0 && v <= 0.5)) {
            std::fprintf(stderr, "lever DEX3E (RADIANCE_DS41_DSPARK_DEX3E=%s): refused (a number 0..0.5); off\n", s);
            return -1.0;
        }
        return v;
    }();
    return d;
}

inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

/* Two N(0, 1) from one 64-bit hash: Box-Muller on its two 32-bit halves. */
inline void gauss2(uint64_t h, float* z0, float* z1) {
    const double u1 = ((double)(uint32_t)(h >> 32) + 0.5) * (1.0 / 4294967296.0);
    const double u2 = ((double)(uint32_t)h + 0.5) * (1.0 / 4294967296.0);
    const double r = std::sqrt(-2.0 * std::log(u1)), t = 6.283185307179586 * u2;
    *z0 = (float)(r * std::cos(t));
    *z1 = (float)(r * std::sin(t));
}

inline float unit(int e) { return std::ldexp(1.0f, e - 128); }

/* The nearest kv magnitude index (0..7) to |v| / u. */
inline int nearest_mag(float a) {
    /* kv 0 1 2 3 4 6 8 12; midpoints 0.5 1.5 2.5 3.5 5 7 10 */
    if (a < 2.5f) return a < 0.5f ? 0 : (a < 1.5f ? 1 : 2);
    if (a < 5.0f) return a < 3.5f ? 3 : 4;
    return a < 7.0f ? 5 : (a < 10.0f ? 6 : 7);
}

/* Encode 32 values into one block at exponent e: the codes and the squared error. */
inline double encode_at(const float* y, int e, uint8_t* code) {
    const float u = unit(e), inv = 1.0f / u;
    double sse = 0.0;
    for (int j = 0; j < 32; ++j) {
        const float a = std::fabs(y[j]) * inv;
        const int m = nearest_mag(a);
        const float q = (float)kKv[m] * u;
        const float d = std::fabs(y[j]) - q;
        sse += (double)d * d;
        code[j] = (uint8_t)(m == 0 ? 0 : (y[j] < 0.0f ? (m | 8) : m));
    }
    return sse;
}

/* One block of 32 values written as MXFP4 into b (17 bytes); keeps b's exponent for an all-zero block. */
inline void encode_block(const float* y, uint8_t* b) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(y[j]));
    uint8_t c0[32], c1[32];
    int e = b[0];
    if (amax > 0.0f) {
        /* the smallest e with 12 * 2^(e - 128) >= amax, and the one below it (finer, clips the largest) */
        int eh = (int)std::ceil(std::log2((double)amax / 12.0)) + 128;
        if (eh > 254) eh = 254;
        if (eh < 1) eh = 1;
        while (eh < 254 && 12.0f * unit(eh) < amax) ++eh;
        const double s1 = encode_at(y, eh, c1);
        const double s0 = eh > 1 ? encode_at(y, eh - 1, c0) : 1e300;
        if (s0 < s1) { e = eh - 1; std::memcpy(c1, c0, 32); }
        else e = eh;
    } else {
        std::memset(c1, 0, 32);
    }
    b[0] = (uint8_t)e;
    for (int j = 0; j < 16; ++j) b[1 + j] = (uint8_t)(c1[j] | (c1[j + 16] << 4));
}

inline void decode_block(const uint8_t* b, float* x) {
    const float u = unit(b[0]);
    for (int j = 0; j < 16; ++j) {
        x[j] = (float)kKv[b[1 + j] & 15] * u;
        x[j + 16] = (float)kKv[b[1 + j] >> 4] * u;
    }
}

struct Stats {
    double err = 0.0, sig = 0.0;   /* sum (out - x)^2, sum x^2 */
    int64_t blocks = 0, same = 0;  /* blocks, blocks whose 17 bytes came back unchanged */
};

/* The test channel over `rows` rows of `nb` blocks (rows % 16 == 0), in place. */
inline void apply(uint8_t* blk, int64_t rows, int64_t nb, double D, Stats* st) {
    /* the matrix's salt: its size and its first 4 KiB, so each expert draws its own noise and every run the same */
    uint64_t salt = mix64((uint64_t)rows * 0x100000001B3ull ^ (uint64_t)nb);
    const int64_t nbytes = rows * nb * kBlk, nh = nbytes < 4096 ? nbytes : 4096;
    for (int64_t i = 0; i + 8 <= nh; i += 8) {
        uint64_t w;
        std::memcpy(&w, blk + i, 8);
        salt = mix64(salt ^ w);
    }
    const double a = 1.0 - D, bz = std::sqrt((1.0 - D) * D);
    constexpr int kTr = 16, kTb = 2;   /* tile: 16 rows x 2 blocks (64 columns) */
    std::vector<float> x((size_t)kTr * kTb * 32), y(x.size());
    uint8_t orig[kBlk];
    for (int64_t r0 = 0; r0 < rows; r0 += kTr) {
        const int nr = (int)(rows - r0 < kTr ? rows - r0 : kTr);
        for (int64_t b0 = 0; b0 < nb; b0 += kTb) {
            const int nbt = (int)(nb - b0 < kTb ? nb - b0 : kTb);
            double ss = 0.0;
            for (int r = 0; r < nr; ++r)
                for (int bb = 0; bb < nbt; ++bb) {
                    float* xv = &x[((size_t)r * kTb + bb) * 32];
                    decode_block(blk + ((r0 + r) * nb + b0 + bb) * kBlk, xv);
                    for (int j = 0; j < 32; ++j) ss += (double)xv[j] * xv[j];
                }
            const double s = std::sqrt(ss / ((double)nr * nbt * 32));
            for (int r = 0; r < nr; ++r)
                for (int bb = 0; bb < nbt; ++bb) {
                    const size_t o = ((size_t)r * kTb + bb) * 32;
                    const uint64_t base = (uint64_t)(r0 + r) * (uint64_t)(nb * 32) + (uint64_t)(b0 + bb) * 32;
                    if (D > 0.0) {
                        for (int j = 0; j < 32; j += 2) {
                            float z0, z1;
                            gauss2(mix64(salt ^ (base + (uint64_t)j)), &z0, &z1);
                            y[o + j] = (float)(a * x[o + j] + bz * s * z0);
                            y[o + j + 1] = (float)(a * x[o + j + 1] + bz * s * z1);
                        }
                    }
                    uint8_t* b = blk + ((r0 + r) * nb + b0 + bb) * kBlk;
                    std::memcpy(orig, b, kBlk);
                    if (D > 0.0) encode_block(&y[o], b);   /* D 0: the bytes stay (the hook's plumbing alone) */
                    float q[32];
                    decode_block(b, q);
                    for (int j = 0; j < 32; ++j) {
                        const double d = (double)q[j] - x[o + j];
                        st->err += d * d;
                        st->sig += (double)x[o + j] * x[o + j];
                    }
                    st->blocks += 1;
                    st->same += std::memcmp(orig, b, kBlk) == 0;
                }
        }
    }
}

/* The relayout's hook: off unless the env names D; one stderr line on the first matrix and every 256th after. */
inline void relayout_hook(uint8_t* blk, int64_t rows, int64_t nb) {
    const double D = env_d();
    if (D < 0.0) return;
    Stats s;
    apply(blk, rows, nb, D, &s);
    static std::mutex mu;
    static Stats tot;
    static int64_t n = 0;
    std::lock_guard<std::mutex> g(mu);
    tot.err += s.err; tot.sig += s.sig; tot.blocks += s.blocks; tot.same += s.same;
    ++n;
    if (n == 1 || n % 256 == 0)
        std::fprintf(stderr, "lever DEX3E (RADIANCE_DS41_DSPARK_DEX3E=%g): %lld drafter expert matrices so far (this one %lld x %lld), "
                     "rel rms error %.4f (target sqrt(D) %.4f + MXFP4 re-encode), blocks unchanged %.2f %%\n",
                     D, (long long)n, (long long)rows, (long long)nb * 32, tot.sig > 0 ? std::sqrt(tot.err / tot.sig) : 0.0,
                     std::sqrt(D), tot.blocks ? 100.0 * (double)tot.same / (double)tot.blocks : 0.0);
}

}  // namespace r4d_dex3e
