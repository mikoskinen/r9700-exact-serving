/* ===== kernel-team-1126: the W4A8 INT4 bench kernel (radiance-w4a8q tools/w4a8bench/w4a8bench.hip moe_w4a8 + quant_i8, 26.11.2026)
 * adapted to the ETP=1 rank's two parity classes in ONE launch (an expert's class gives its N / K and its weights come from a
 * pointer table, as the MXFP4 forms take them), so it runs on the same rows, routing and stages as the a8 / iu8 forms.
 * Weights: int4 two's complement [N/16][K/64][32 lanes][16 B] an expert + one f32 scale a channel, SYNTHETIC random.
 * MODE 0 the kernel; 1 no unpack; 2 no WMMA (loads + unpack, int adds); 3 no global loads (register operands; unpack + WMMA);
 * 4 WMMA only (register operands, no unpack); 6 write-out only. */
typedef int kt_v8i __attribute__((ext_vector_type(8)));
typedef int kt_v2i __attribute__((ext_vector_type(2)));
typedef unsigned kt_u4v __attribute__((ext_vector_type(4)));
typedef unsigned kt_u2v __attribute__((ext_vector_type(2)));
__device__ __forceinline__ kt_v2i kt_deq(unsigned w) {
    kt_v2i r; r[0] = (int)((w << 4) & 0xF0F0F0F0u); r[1] = (int)(w & 0xF0F0F0F0u); return r;
}
template <int MT, int NPW, int MODE>
__global__ __launch_bounds__(256) void kt_w4_kernel(const int8_t* __restrict__ A, const float* __restrict__ As, const kt_u4v* const* __restrict__ Wt,
                                                    const float* const* __restrict__ St, const int* __restrict__ sorted, const int* __restrict__ off,
                                                    const int2* __restrict__ work, uint16_t* __restrict__ Y, int lda, int ldy, int N0, int N1, int K0,
                                                    int K1, int topk, int gather) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, WV = blockDim.x >> 5;
    const int2 wk = work[blockIdx.y];
    const int e = wk.x, r0 = wk.y, cls = e & 1;
    const int N = cls ? N1 : N0, K = cls ? K1 : K0;
    const int base = off[e], ne = off[e + 1] - base;
    const int ntiles = N >> 4;
    const int nt0 = (blockIdx.x * WV + wave) * NPW;
    if (nt0 >= ntiles) return;
    const int kpb = K >> 6;
    const kt_u2v* pa[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        int rl = r0 + i * 16 + (lane & 15);
        rl = rl < ne ? rl : ne - 1;
        const int pos = base + rl;
        const int ar = gather ? sorted[pos] / topk : pos;
        pa[i] = (const kt_u2v*)(A + (size_t)ar * lda + 8 * (lane >> 4));
    }
    const kt_u4v* We = Wt[e];
    const kt_u4v* pw[NPW];
#pragma unroll
    for (int j = 0; j < NPW; ++j) {
        const int t = (nt0 + j) < ntiles ? nt0 + j : ntiles - 1;
        pw[j] = We + (size_t)t * kpb * 32 + lane;
    }
    kt_v8i acc[NPW][MT];
#pragma unroll
    for (int j = 0; j < NPW; ++j)
#pragma unroll
        for (int i = 0; i < MT; ++i) acc[j][i] = (kt_v8i)(0);
    if constexpr (MODE != 6) {
        kt_u4v wn[NPW];
        if constexpr (MODE != 3 && MODE != 4) {
#pragma unroll
            for (int j = 0; j < NPW; ++j) wn[j] = __builtin_nontemporal_load(pw[j]);
        }
        for (int kb = 0; kb < kpb; ++kb) {
            kt_u4v wv[NPW];
            const unsigned h = (unsigned)kb * 0x9E3779B9u ^ (unsigned)threadIdx.x;
            if constexpr (MODE == 3 || MODE == 4) {
#pragma unroll
                for (int j = 0; j < NPW; ++j) { wv[j][0] = h * 3u; wv[j][1] = h * 5u; wv[j][2] = h * 7u; wv[j][3] = h ^ (unsigned)j; }
            } else {
#pragma unroll
                for (int j = 0; j < NPW; ++j) wv[j] = wn[j];
                if (kb + 1 < kpb) {
#pragma unroll
                    for (int j = 0; j < NPW; ++j) wn[j] = __builtin_nontemporal_load(pw[j] + (size_t)(kb + 1) * 32);
                }
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                kt_v2i af[MT];
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if constexpr (MODE == 3 || MODE == 4) { af[i][0] = (int)(h ^ (unsigned)(s * 4 + i)); af[i][1] = (int)(h + (unsigned)s); }
                    else { const kt_u2v t = pa[i][2 * (kb * 4 + s)]; af[i][0] = (int)t[0]; af[i][1] = (int)t[1]; }
                }
#pragma unroll
                for (int j = 0; j < NPW; ++j) {
                    kt_v2i bf;
                    if constexpr (MODE == 1 || MODE == 4) { bf[0] = (int)wv[j][s]; bf[1] = (int)wv[j][s]; }
                    else bf = kt_deq(wv[j][s]);
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if constexpr (MODE == 2) { acc[j][i][0] += bf[0] + af[i][0]; acc[j][i][1] += bf[1] + af[i][1]; }
                        else acc[j][i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af[i], true, bf, acc[j][i], false);
                    }
                }
            }
        }
    }
    float asc[MT][8];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int ml = r0 + i * 16 + 8 * (lane >> 4) + q;
            ml = ml < ne ? ml : ne - 1;
            const int pos = base + ml;
            asc[i][q] = As[gather ? sorted[pos] / topk : pos];
        }
    const float* Se = St[e];
#pragma unroll
    for (int j = 0; j < NPW; ++j) {
        if (nt0 + j >= ntiles) continue;
        const int n = (nt0 + j) * 16 + (lane & 15);
        const float ws = Se[n] * 0.0625f;
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int ml = r0 + i * 16 + 8 * (lane >> 4) + q;
                if (ml >= ne) continue;
                const float v = (float)acc[j][i][q] * asc[i][q] * ws;
                uint32_t u = __float_as_uint(v);
                Y[(size_t)(base + ml) * ldy + n] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            }
    }
}
/* int8 per-row quantiser (w4a8bench quant_i8): scale = max|x| / 127, q = rint(x * 127 / max|x|), each 16-byte k step in the iu8
 * fragment's order; one launch a projection. */
__global__ __launch_bounds__(128) void kt_quant_i8(const uint16_t* __restrict__ X, int8_t* __restrict__ Q, float* __restrict__ S, int K) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const uint16_t* x = X + (size_t)row * K;
    float amax = 0.f;
    for (int k = tid * 8; k < K; k += 128 * 8) {
        const kt_u4v v = *(const kt_u4v*)(x + k);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float lo = __uint_as_float(v[c] << 16), hi = __uint_as_float(v[c] & 0xFFFF0000u);
            amax = fmaxf(amax, fmaxf(fabsf(lo), fabsf(hi)));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    __shared__ float red[4];
    if ((tid & 31) == 0) red[tid >> 5] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    if (tid == 0) S[row] = amax / 127.f;
    for (int st = tid; st < K / 16; st += 128) {
        const kt_u4v v0 = *(const kt_u4v*)(x + st * 16), v1 = *(const kt_u4v*)(x + st * 16 + 8);
        float f[16];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            f[2 * c] = __uint_as_float(v0[c] << 16); f[2 * c + 1] = __uint_as_float(v0[c] & 0xFFFF0000u);
            f[8 + 2 * c] = __uint_as_float(v1[c] << 16); f[8 + 2 * c + 1] = __uint_as_float(v1[c] & 0xFFFF0000u);
        }
        unsigned o[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int j = 8 * ((p & 7) >> 2) + 4 * (p >> 3) + (p & 3);
            int q = (int)rintf(f[j] * inv);
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
            o[p >> 2] |= ((unsigned)q & 0xFFu) << (8 * (p & 3));
        }
        kt_u4v ov; ov[0] = o[0]; ov[1] = o[1]; ov[2] = o[2]; ov[3] = o[3];
        *(kt_u4v*)(Q + (size_t)row * K + st * 16) = ov;
    }
}
__global__ void kt_fill_rand(unsigned* p, size_t n, unsigned seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned h = (unsigned)i * 2654435761u ^ seed;
        h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        p[i] = h;
    }
}
__global__ void kt_fill_scale(float* p, size_t n, unsigned seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned h = (unsigned)i * 2246822519u ^ seed; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        p[i] = (0.5f + (float)(h & 1023) / 1024.f) * 1e-3f;
    }
}
typedef void (*KtW4Fn)(const int8_t*, const float*, const kt_u4v* const*, const float* const*, const int*, const int*, const int2*, uint16_t*,
                       int, int, int, int, int, int, int, int);
template <int MT, int NPW> static KtW4Fn kt_w4_mode(int mode) {
    switch (mode) {
    case 1: return kt_w4_kernel<MT, NPW, 1>; case 2: return kt_w4_kernel<MT, NPW, 2>; case 3: return kt_w4_kernel<MT, NPW, 3>;
    case 4: return kt_w4_kernel<MT, NPW, 4>; case 6: return kt_w4_kernel<MT, NPW, 6>; default: return kt_w4_kernel<MT, NPW, 0>;
    }
}
template <int MT> static KtW4Fn kt_w4_npw(int npw, int mode) {
    return npw == 1 ? kt_w4_mode<MT, 1>(mode) : npw == 2 ? kt_w4_mode<MT, 2>(mode) : kt_w4_mode<MT, 4>(mode);
}
static KtW4Fn kt_w4_pick(int mt, int npw, int mode) {
    return mt == 1 ? kt_w4_npw<1>(npw, mode) : mt == 2 ? kt_w4_npw<2>(npw, mode) : kt_w4_npw<4>(npw, mode);
}
/* the W4 form of a call: MT 16-row tiles a wave, NPW 16-column tiles a wave, WV waves a block, mode */
static int g_w4 = 0, g_w4_mt = 4, g_w4_npw = 4, g_w4_wv = 4, g_w4_mode = 0;
static void* g_w4tab[12][2];    /* [stage][proj] device table of kE weight pointers */
static void* g_w4stab[12][2];   /* [stage][proj] device table of kE scale pointers */
static size_t g_w4bytes[2][2];  /* [proj][cls] bytes an expert (codes + f32 scales) */
