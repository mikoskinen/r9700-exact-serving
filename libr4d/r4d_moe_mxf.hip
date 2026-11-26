// r4d_moe_mxf.hip -- kernel team 26.11.2026 (branch kt-mxf-1126): "MXF", the routed-expert GEMM for DeepSeek V4.1's MXFP4 release
// experts with no LDS operand staging and no barrier in the K loop.
//
// Weights: the release bytes re-laid losslessly (r4d_mxf_pack) into WMMA fragment order. Layout v2 (an expert matrix): the codes
// plane, one 512-byte record a (16-channel tile, 64-K bundle) = 32 lanes x 16 B of E2M1 codes; then the d plane, 32 lanes x 1 B
// (8 d) a (tile, bundle); then f32 cscale[N]. (v1 interleaved 544-byte records: lines straddled, nontemporal loads paid ~20 %.)
// Lane l of tile t, bundle b holds channel 16 t + (l & 15)
// and K 64 b + 32 h + 8 s + j (h = l >> 4, dword s = 0..3, j = 0..7): byte i of dword s = code(k0 + i) | code(k0 + 4 + i) << 4,
// k0 = 64 b + 32 h + 8 s. So lanes 0-15 hold 32-group 2b and lanes 16-31 group 2b + 1 of the bundle, and the lane's d byte is
// d = Wref(channel) - E8M0(channel, group), Wref = the row's max E8M0 (8 d stored: the LDS table's byte offset). After the records,
// f32 cscale[N] = 2^(Wref - 127). Bytes: N K 17 / 32 + 4 N = the release's 4.25 bits + 4 B a channel.
//   The K labelling (lane half h <-> 32 consecutive K) is a permutation applied identically to both WMMA operands (r4d_fp8_wmma.h
// "K labelling"), so the activation operand of lane (token, h) for step s is 8 consecutive bytes of the token's row at
// 64 b + 32 h + 8 s: the served r4d_quant_act_fp8 output, unchanged, two 16-byte loads a lane a bundle.
// Decode: v_perm through the table row kMxfMag[d] (e4m3 of e2m1 x 2^-d, exact for d <= 8; release trunk spans <= 7), sign by
// and_or: 8 VALU a dword (8 weights).
// Math: v_wmma_f32_16x16x16_fp8_fp8, weights = A (16 channels), activations = B (16 tokens); one f32 chain a tile over the whole
// K. The activation scale a (row, 128 of K) is carried: at each 128 boundary acc *= s_prev * rcp(s_next) (a lane owns one token,
// so one factor a lane a token tile), and the last s is applied at the store: y = (acc * s_last) * cscale. The per-element
// operation sequence is the same for every tile shape, work split, row position and launch, so every instantiation gives the
// same bits (rule B).
// Store: a lane owns one token and 8 consecutive channels: one 16-byte bf16 store a (tile, token).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

typedef float mxf_v8f __attribute__((ext_vector_type(8)));
typedef int mxf_v2i __attribute__((ext_vector_type(2)));
typedef unsigned mxf_u4 __attribute__((ext_vector_type(4)));

constexpr int kRec = 544;

__constant__ unsigned kMxfMag[16][2] = {
    {0x3c383000u, 0x4c484440u}, {0x34302800u, 0x44403c38u}, {0x2c282000u, 0x3c383430u}, {0x24201800u, 0x34302c28u},
    {0x1c181000u, 0x2c282420u}, {0x14100800u, 0x24201c18u}, {0x0c080400u, 0x1c181410u}, {0x06040200u, 0x14100c08u},
    {0x03020100u, 0x0c080604u}, {0x02010000u, 0x06040302u}, {0x01000000u, 0x03020201u}, {0x00000000u, 0x02010100u},
    {0x00000000u, 0x01000000u}, {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u}};

// ---- packer: canonical planes (codes [N][K/2], element 2i in the low nibble of byte i; E8M0 [N][K/32]) -> MXF records
__global__ void mxf_rowref(const uint8_t* __restrict__ e8, int N, int K, uint8_t* __restrict__ wref, float* __restrict__ cs) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    int mx = 0;
    for (int g = 0; g < K / 32; ++g) mx = max(mx, (int)e8[(size_t)n * (K / 32) + g]);
    wref[n] = (uint8_t)mx;
    cs[n] = mx == 0 ? __uint_as_float(0x00400000u) : __uint_as_float((unsigned)mx << 23);
}
__global__ void mxf_pack_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ e8, const uint8_t* __restrict__ wref, int N,
                                int K, uint8_t* __restrict__ out, int d8) {
    const int kpb = K >> 6;
    const long total = (long)(N >> 4) * kpb * 32;
    const long g = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    const int l = (int)(g & 31);
    const long tb = g >> 5;
    const int b = (int)(tb % kpb), t = (int)(tb / kpb);
    const int n = 16 * t + (l & 15), h = l >> 4;
    const uint8_t* row = codes + (size_t)n * (K / 2);
    mxf_u4 w;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k0 = 64 * b + 32 * h + 8 * s;   // 8 codes = 4 bytes of the row, k0 even
        const unsigned v = *(const unsigned*)(row + k0 / 2);   // nibbles k0 .. k0 + 7 (low nibble first)
        unsigned o = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned lo = (v >> (4 * i)) & 15u, hi = (v >> (4 * (i + 4))) & 15u;
            o |= (lo | (hi << 4)) << (8 * i);
        }
        w[s] = o;
    }
    *(mxf_u4*)(out + (size_t)tb * 512 + 16 * l) = w;   // v2: codes plane, 512-byte records (cache-line aligned)
    if (!d8) return;
    int d = (int)wref[n] - (int)e8[(size_t)n * (K / 32) + 2 * b + h];
    d = d < 0 ? 0 : (d > 15 ? 15 : d);
    out[(size_t)(N >> 4) * kpb * 512 + (size_t)tb * 32 + l] = (uint8_t)(8 * d);   // v2: the d plane after the codes
}
// v3 d plane: 3 bits a (lane, bundle), ten bundles a dword: [N/16][ceil(K/640)][32 lanes] u32, bits 3 (b % 10) = d of bundle b.
// Lossless while every row's E8M0 span is <= 7 (all 40 trunk layers of the release); a larger d sets *bad.
__global__ void mxf_pack_d3_kernel(const uint8_t* __restrict__ e8, const uint8_t* __restrict__ wref, int N, int K, uint8_t* __restrict__ out,
                                   int* __restrict__ bad) {
    const int kpb = K >> 6, nq = (kpb + 9) / 10;
    const long total = (long)(N >> 4) * nq * 32;
    const long g = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    const int l = (int)(g & 31);
    const long tq = g >> 5;
    const int q = (int)(tq % nq), t = (int)(tq / nq);
    const int n = 16 * t + (l & 15), h = l >> 4;
    unsigned w = 0;
    for (int i = 0; i < 10; ++i) {
        const int b = 10 * q + i;
        if (b >= kpb) break;
        const int d = (int)wref[n] - (int)e8[(size_t)n * (K / 32) + 2 * b + h];
        if (d < 0 || d > 7) atomicExch(bad, 1);
        w |= (unsigned)(d & 7) << (3 * i);
    }
    ((unsigned*)(out + (size_t)(N >> 4) * kpb * 512))[(size_t)tq * 32 + l] = w;
}

// ---- work items: (expert, first row) of every RB-row block of every live expert, expert-major; items[0] = count
__global__ __launch_bounds__(512) void mxf_items_kernel(const int* __restrict__ off, int nE, int RB, int* __restrict__ items, int cap) {
    __shared__ int sc[512];
    const int t = threadIdx.x;
    const int n = t < nE ? (off[t + 1] - off[t] + RB - 1) / RB : 0;
    sc[t] = n;
    __syncthreads();
    for (int d = 1; d < 512; d <<= 1) {
        const int v = t >= d ? sc[t - d] : 0;
        __syncthreads();
        sc[t] += v;
        __syncthreads();
    }
    const int start = sc[t] - n;
    for (int i = 0; i < n; ++i)
        if (start + i < cap) { items[2 + 2 * (start + i)] = t; items[3 + 2 * (start + i)] = i * RB; }
    if (t == 511) items[0] = sc[511] < cap ? sc[511] : cap;
}

struct MxfArgs {
    const uint8_t* A; const float* As; long lda; int sld;
    const uint8_t* const* W;
    const int* sorted; const int* off; const int* items;
    uint16_t* Y; long ldy;
    int N0, N1, K0, K1, Nmax, topk, gather, parts;
};

__device__ __forceinline__ mxf_v2i mxf_dec(unsigned w, unsigned t0, unsigned t1) {
    mxf_v2i r;
    r[0] = (int)(__builtin_amdgcn_perm(t1, t0, w & 0x07070707u) | ((w << 4) & 0x80808080u));
    r[1] = (int)(__builtin_amdgcn_perm(t1, t0, (w >> 4) & 0x07070707u) | (w & 0x80808080u));
    return r;
}
constexpr int kBufW3 = 0x31004000;   // gfx12 buffer resource word 3 (as r4d_upscaler.hip)
__device__ __forceinline__ __amdgpu_buffer_rsrc_t mxf_rsrc(const void* q) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(q), 0, 0x7fffffff, kBufW3);
}
// A wave-uniform value loaded through a pointer lands in a VGPR; a buffer descriptor built from it then costs a readfirstlane
// waterfall loop at EVERY load (ktm3/ktm4 ISA: 576 v_readfirstlane + 288 v_cmpx a 448-WMMA loop). These put them in SGPRs.
__device__ __forceinline__ int mxf_u(int v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ __forceinline__ const uint8_t* mxf_up(const uint8_t* q) {
    const uint64_t v = (uint64_t)q;
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)v), hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(v >> 32));
    return (const uint8_t*)(((uint64_t)hi << 32) | lo);
}

// The K loop of one wave: NW 16-channel tiles x TT 16-token tiles over all of K. Every load is a buffer load: the expert's records
// and the activation rows are SGPR descriptors, a lane keeps one VGPR offset a token tile (activations) and one for all its weight
// tiles (16 lane), the tile / bundle steps are SGPR offsets.
// WPOL: the weight loads' cache policy (gfx12 TH: 0 regular temporal, 1 nontemporal, 3 last use). XPF 1: activations one bundle
// ahead (double buffer); 0: loaded at the bundle's start (fewer VGPRs).
// MODE 0 full; 2 no WMMA (loads + decode, the decoded bits folded by an integer add); 3 no weight loads (register words, activations
// loaded, decode + WMMA); 5 no activation loads (weights loaded, decode + WMMA); 6 items + epilogue only.
template <int TT, int NW, int PF, int WPOL, int XPF, int MODE, int DB3, int EPI>
__device__ __forceinline__ void mxf_body(const MxfArgs& p, const uint2* __restrict__ tab, uint4* __restrict__ stg, int e, int r0, int rows,
                                         int base, int N, int K, int t0, int lane) {
    const int h = lane >> 4, c16 = lane & 15;
    const __amdgpu_buffer_rsrc_t ar = mxf_rsrc(p.A), sr = mxf_rsrc(p.As);
    unsigned aoff[TT], soff[TT];
#pragma unroll
    for (int i = 0; i < TT; ++i) {
        int rl = 16 * i + c16;
        rl = rl < rows ? rl : rows - 1;
        const int pos = base + r0 + rl;
        int arow = pos;
        if (p.gather) { const int sv = p.sorted[pos]; arow = (sv < 0 ? 0 : sv) / p.topk; }
        aoff[i] = (unsigned)arow * (unsigned)p.lda + 32u * (unsigned)h;
        soff[i] = (unsigned)arow * (unsigned)p.sld * 4u;
    }
    const int kpb = K >> 6, ntile = N >> 4, nch = K >> 7;
    const uint8_t* We = mxf_up(p.W[e]);
    const __amdgpu_buffer_rsrc_t wr = mxf_rsrc(We);
    const unsigned tbytes = (unsigned)kpb * 512u, dplane = (unsigned)ntile * tbytes;
    const unsigned nq = (unsigned)(kpb + 9) / 10u;   // DB3: d dwords a lane a tile
    const unsigned dbytes = DB3 ? (unsigned)ntile * nq * 128u : (unsigned)ntile * (unsigned)kpb * 32u;
    unsigned wtile[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) wtile[j] = (unsigned)min(t0 + j, ntile - 1);
    const unsigned vw = 16u * (unsigned)lane, vd = (unsigned)lane;
    mxf_v8f acc[NW][TT];
#pragma unroll
    for (int j = 0; j < NW; ++j)
#pragma unroll
        for (int i = 0; i < TT; ++i) acc[j][i] = (mxf_v8f)(0.f);
    float sprev[TT], snext[TT];
#pragma unroll
    for (int i = 0; i < TT; ++i) {
        sprev[i] = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(sr, soff[i], 0, 0));
        snext[i] = nch > 1 ? __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(sr, soff[i], 4, 0)) : 1.f;
    }
    if constexpr (MODE != 6) {
        // K loop v6: one iteration = one 128-K chunk = two 64-K bundles (buffers 0 / 1, static), the carry once at the chunk start.
        // Weights PF = 2 bundles ahead (bundle 2c + 2 + f is issued right after bundle 2c + f is consumed); activations XPF 1: one
        // bundle ahead, 0: at the bundle start.
        mxf_u4 wq[2][NW];
        unsigned dq[2][NW];
        unsigned d3c[NW], d3n[NW];   // DB3: the lane's current / next ten-bundle d dword a tile
        auto ldwb = [&](int f, int kb) {
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                wq[f][j] = __builtin_amdgcn_raw_buffer_load_b128(wr, vw, (int)(wtile[j] * tbytes + (unsigned)kb * 512u), WPOL);
                if constexpr (!DB3) dq[f][j] = __builtin_amdgcn_raw_buffer_load_b8(wr, vd, (int)(dplane + (wtile[j] * (unsigned)kpb + (unsigned)kb) * 32u), 0);
            }
        };
        auto ldd3 = [&](unsigned* dst, int q) {
#pragma unroll
            for (int j = 0; j < NW; ++j) dst[j] = __builtin_amdgcn_raw_buffer_load_b32(wr, 4u * (unsigned)lane, (int)(dplane + (wtile[j] * nq + (unsigned)q) * 128u), 0);
        };
        mxf_u4 xq[2][TT][2];
        auto ldx = [&](int f, int kb) {
#pragma unroll
            for (int i = 0; i < TT; ++i) {
                xq[f][i][0] = __builtin_amdgcn_raw_buffer_load_b128(ar, aoff[i], kb * 64, 0);
                xq[f][i][1] = __builtin_amdgcn_raw_buffer_load_b128(ar, aoff[i], kb * 64 + 16, 0);
            }
        };
        auto bundle = [&](int f, int kb) {
            if constexpr (MODE == 5) {
                const unsigned hh = (unsigned)kb * 0x9E3779B9u ^ (unsigned)lane;
#pragma unroll
                for (int i = 0; i < TT; ++i) {
                    xq[f][i][0] = mxf_u4{hh & 0x3f3f3f3fu, (hh * 3u) & 0x3f3f3f3fu, (hh * 5u) & 0x3f3f3f3fu, (hh * 7u) & 0x3f3f3f3fu};
                    xq[f][i][1] = mxf_u4{(hh * 9u) & 0x3f3f3f3fu, (hh * 11u) & 0x3f3f3f3fu, (hh ^ (unsigned)i) & 0x3f3f3f3fu, (hh + 1u) & 0x3f3f3f3fu};
                }
            } else if constexpr (!XPF) {
                ldx(f, kb);
            }
            if constexpr (MODE == 3) {
                const unsigned hh = (unsigned)kb * 0x9E3779B9u ^ (unsigned)threadIdx.x;
#pragma unroll
                for (int j = 0; j < NW; ++j) { wq[f][j] = mxf_u4{hh * 3u, hh * 5u, hh * 7u, hh ^ (unsigned)j}; dq[f][j] = (hh >> 7) & 0x38u; d3c[j] = hh * 0x2492493u; }
            }
            uint2 tb[NW];
            if constexpr (DB3) {
                const unsigned sh = 3u * (unsigned)(kb % 10);
#pragma unroll
                for (int j = 0; j < NW; ++j) tb[j] = tab[(d3c[j] >> sh) & 7u];
            } else {
#pragma unroll
                for (int j = 0; j < NW; ++j) tb[j] = tab[dq[f][j] >> 3];
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
#pragma unroll
                for (int j = 0; j < NW; ++j) {
                    const mxf_v2i a = mxf_dec(wq[f][j][s], tb[j].x, tb[j].y);
#pragma unroll
                    for (int i = 0; i < TT; ++i) {
                        const mxf_u4& xv = xq[f][i][s >> 1];
                        mxf_v2i b;
                        b[0] = (int)xv[2 * (s & 1)];
                        b[1] = (int)xv[2 * (s & 1) + 1];
                        if constexpr (MODE == 2) {
                            acc[j][i][0] = __int_as_float(__float_as_int(acc[j][i][0]) + a[0] + b[0]);
                            acc[j][i][1] = __int_as_float(__float_as_int(acc[j][i][1]) ^ a[1] ^ b[1]);
                        } else {
                            acc[j][i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc[j][i]);
                        }
                    }
                }
            }
        };
        if constexpr (MODE != 3) {
            ldwb(0, 0); ldwb(1, 1);
            if constexpr (DB3) { ldd3(d3c, 0); if (nq > 1) ldd3(d3n, 1); }
        }
        if constexpr (MODE != 5 && XPF) ldx(0, 0);
        for (int c = 0; c < nch; ++c) {
            const int kb = 2 * c;
            if constexpr (DB3 && MODE != 3) {
                if (c > 0 && c % 5 == 0) {
#pragma unroll
                    for (int j = 0; j < NW; ++j) d3c[j] = d3n[j];
                    if ((unsigned)(c / 5 + 1) < nq) ldd3(d3n, c / 5 + 1);
                }
            }
            if (c > 0) {   // a new 128 of K: carry each token's accumulators into the new scale
#pragma unroll
                for (int i = 0; i < TT; ++i) {
                    const float q = sprev[i] * __builtin_amdgcn_rcpf(snext[i]);
                    sprev[i] = snext[i];
                    if (c + 1 < nch) snext[i] = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(sr, soff[i], (c + 1) * 4, 0));
#pragma unroll
                    for (int j = 0; j < NW; ++j) acc[j][i] *= q;
                }
            }
            if constexpr (MODE != 5 && XPF) ldx(1, kb + 1);
            bundle(0, kb);
            if constexpr (MODE != 3) { if (kb + 2 < kpb) ldwb(0, kb + 2); }
            if constexpr (MODE != 5 && XPF) { if (kb + 2 < kpb) ldx(0, kb + 2); }
            bundle(1, kb + 1);
            if constexpr (MODE != 3) { if (kb + 3 < kpb) ldwb(1, kb + 3); }
        }
    }
    // store: (acc * s_last) * cscale -> bf16, 16 B a (tile, token); EPI 1: through the wave's LDS slice, full NW x 32-byte row
    // segments (a row's NW tiles in one store instruction a lane group)
    const float* cs = (const float*)(We + (size_t)dplane + dbytes);
    if constexpr (EPI) {
        if (t0 + NW <= ntile) {
            const int chw = 16 * t0;
            const int colw = (p.parts == 2 && chw >= (N >> 1)) ? chw - (N >> 1) + (p.Nmax >> 1) : chw;
            float c8[NW][8];
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                const float4 ca = *(const float4*)(cs + 16 * (t0 + j) + 8 * h), cb = *(const float4*)(cs + 16 * (t0 + j) + 8 * h + 4);
                c8[j][0] = ca.x; c8[j][1] = ca.y; c8[j][2] = ca.z; c8[j][3] = ca.w; c8[j][4] = cb.x; c8[j][5] = cb.y; c8[j][6] = cb.z; c8[j][7] = cb.w;
            }
            constexpr int LPR = 2 * NW, RPI = 32 / LPR;   // lanes a row, rows an instruction
#pragma unroll
            for (int i = 0; i < TT; ++i) {
#pragma unroll
                for (int j = 0; j < NW; ++j) {
                    unsigned o[4];
#pragma unroll
                    for (int r = 0; r < 8; r += 2) {
                        const unsigned u0 = __float_as_uint((acc[j][i][r] * sprev[i]) * c8[j][r]);
                        const unsigned u1 = __float_as_uint((acc[j][i][r + 1] * sprev[i]) * c8[j][r + 1]);
                        const unsigned b0 = (u0 + 0x7fffu + ((u0 >> 16) & 1u)) >> 16, b1 = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) >> 16;
                        o[r >> 1] = b0 | (b1 << 16);
                    }
                    stg[c16 * LPR + 2 * j + h] = uint4{o[0], o[1], o[2], o[3]};
                }
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#pragma unroll
                for (int k = 0; k < 16 / RPI; ++k) {
                    const int r = k * RPI + lane / LPR, sg = lane % LPR;
                    const uint4 v = stg[r * LPR + sg];
                    if (16 * i + r < rows) *(uint4*)(p.Y + (size_t)(base + r0 + 16 * i + r) * p.ldy + colw + 8 * sg) = v;
                }
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
            }
            return;
        }
    }
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int t = t0 + j;
        if (t >= ntile) continue;
        const int ch0 = 16 * t + 8 * h;
        const float4 ca = *(const float4*)(cs + ch0), cb = *(const float4*)(cs + ch0 + 4);
        const float c8[8] = {ca.x, ca.y, ca.z, ca.w, cb.x, cb.y, cb.z, cb.w};
        const int col0 = (p.parts == 2 && ch0 >= (N >> 1)) ? ch0 - (N >> 1) + (p.Nmax >> 1) : ch0;
#pragma unroll
        for (int i = 0; i < TT; ++i) {
            const int rl = 16 * i + c16;
            if (rl >= rows) continue;
            unsigned o[4];
#pragma unroll
            for (int r = 0; r < 8; r += 2) {
                const unsigned u0 = __float_as_uint((acc[j][i][r] * sprev[i]) * c8[r]);
                const unsigned u1 = __float_as_uint((acc[j][i][r + 1] * sprev[i]) * c8[r + 1]);
                const unsigned b0 = (u0 + 0x7fffu + ((u0 >> 16) & 1u)) >> 16, b1 = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) >> 16;
                o[r >> 1] = b0 | (b1 << 16);
            }
            *(mxf_u4*)(p.Y + (size_t)(base + r0 + rl) * p.ldy + col0) = mxf_u4{o[0], o[1], o[2], o[3]};
        }
    }
}

template <int TTMAX, int NW, int PF, int WPOL, int XPF, int MODE, int DB3 = 0, int EPI = 0>
__global__ __launch_bounds__(128) void mxf_gemm_kernel(MxfArgs p) {
    __shared__ uint2 tab[16];
    __shared__ uint4 stgall[EPI ? 4 * 16 * 2 * NW : 1];
    if ((int)blockIdx.y >= mxf_u(p.items[0])) return;
    const int e = mxf_u(p.items[2 + 2 * blockIdx.y]), r0 = mxf_u(p.items[3 + 2 * blockIdx.y]);
    const int cls = e & 1, N = cls ? p.N1 : p.N0, K = cls ? p.K1 : p.K0;
    if ((int)(blockIdx.x * 4 * NW * 16) >= N) return;   // whole block past this expert's width
    if (threadIdx.x < 16) tab[threadIdx.x] = uint2{kMxfMag[threadIdx.x][0], kMxfMag[threadIdx.x][1]};
    __syncthreads();
    const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const int t0 = (blockIdx.x * 4 + wave) * NW;
    if (t0 >= (N >> 4)) return;
    const int base = mxf_u(p.off[e]), ne = mxf_u(p.off[e + 1]) - base;
    const int rows = min(16 * TTMAX, ne - r0);
    if (rows <= 0) return;
    uint4* stg = stgall + (EPI ? wave * 16 * 2 * NW : 0);
    if constexpr (TTMAX == 1) mxf_body<1, NW, PF, WPOL, XPF, MODE, DB3, EPI>(p, tab, stg, e, r0, rows, base, N, K, t0, lane);
    else {
        const int tt = (rows + 15) >> 4;
        if (tt == 1) mxf_body<1, NW, PF, WPOL, XPF, MODE, DB3, EPI>(p, tab, stg, e, r0, rows, base, N, K, t0, lane);
        else if (tt == 2) mxf_body<2, NW, PF, WPOL, XPF, MODE, DB3, EPI>(p, tab, stg, e, r0, rows, base, N, K, t0, lane);
        else if (TTMAX >= 3 && tt == 3) mxf_body<(TTMAX >= 3 ? 3 : 1), NW, PF, WPOL, XPF, MODE, DB3, EPI>(p, tab, stg, e, r0, rows, base, N, K, t0, lane);
        else mxf_body<TTMAX, NW, PF, WPOL, XPF, MODE, DB3, EPI>(p, tab, stg, e, r0, rows, base, N, K, t0, lane);
    }
}

typedef void (*MxfFn)(MxfArgs);
#define MXF_K(T, W, P, L, X, M) \
    if (ttmax == T && nw == W && pf == P && wpol == L && xpf == X && mode == M && !db3 && !epi) return mxf_gemm_kernel<T, W, P, L, X, M>;
#define MXF_KD(T, W, P, L, X, M, D, E) \
    if (ttmax == T && nw == W && pf == P && wpol == L && xpf == X && mode == M && db3 == D && epi == E) return mxf_gemm_kernel<T, W, P, L, X, M, D, E>;
#define MXF_DE(T, W, P, L, X, D, E) MXF_KD(T, W, P, L, X, 0, D, E) MXF_KD(T, W, P, L, X, 3, D, E) MXF_KD(T, W, P, L, X, 5, D, E) MXF_KD(T, W, P, L, X, 6, D, E)
#define MXF_MODES(T, W, P, L, X) MXF_K(T, W, P, L, X, 0) MXF_K(T, W, P, L, X, 2) MXF_K(T, W, P, L, X, 3) MXF_K(T, W, P, L, X, 5) MXF_K(T, W, P, L, X, 6)
#define MXF_POL(T, W, P, X) MXF_MODES(T, W, P, 0, X) MXF_MODES(T, W, P, 1, X)
MxfFn mxf_pick(int ttmax, int nw, int pf, int wpol, int xpf, int mode, int db3, int epi) {
    // the rule's two forms with the 3-bit d plane and / or the LDS-staged epilogue
    MXF_DE(4, 4, 2, 0, 0, 1, 0) MXF_DE(4, 4, 2, 0, 0, 0, 1) MXF_DE(4, 4, 2, 0, 0, 1, 1) MXF_DE(4, 2, 2, 1, 1, 1, 0) MXF_DE(4, 2, 2, 1, 1, 1, 1)
    MXF_DE(4, 2, 2, 1, 1, 0, 1) MXF_DE(4, 2, 2, 0, 1, 1, 1) MXF_DE(1, 1, 4, 1, 1, 1, 0)
    // prefill heights: the 64-row forms
    MXF_POL(4, 2, 2, 1) MXF_POL(4, 2, 2, 0) MXF_POL(4, 4, 2, 0) MXF_POL(4, 2, 4, 1) MXF_POL(4, 4, 4, 0) MXF_POL(2, 4, 2, 1)
    MXF_POL(2, 4, 2, 0)
    // decode heights
    MXF_POL(1, 1, 4, 1) MXF_POL(1, 2, 4, 1) MXF_POL(1, 2, 2, 1) MXF_POL(1, 4, 4, 1)
    MXF_K(4, 4, 2, 3, 0, 0) MXF_K(4, 2, 2, 3, 1, 0) MXF_K(1, 2, 4, 3, 1, 0)
    return nullptr;
}
#undef MXF_POL
#undef MXF_MODES
#undef MXF_K
#undef MXF_KD
#undef MXF_DE

// ---- on-card check: every e4m3 byte value (incl. the subnormals 0x01-0x07) through v_wmma_f32_16x16x16_fp8_fp8 against an
// identity operand: D[m][n] must equal e4m3(byte 16 m + n) exactly (NaN bytes 0x7f / 0xff replaced by 0).
__global__ void mxf_subtest_kernel(float* out) {
    const int lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    mxf_v2i a, b;
    unsigned aw[2] = {0, 0}, bw[2] = {0, 0};
    for (int j = 0; j < 8; ++j) {
        unsigned v = (unsigned)(16 * c + 8 * h + j);
        if ((v & 0x7f) == 0x7f) v = 0;
        aw[j >> 2] |= v << (8 * (j & 3));
        if (8 * h + j == c) bw[j >> 2] |= 0x38u << (8 * (j & 3));
    }
    a[0] = (int)aw[0]; a[1] = (int)aw[1]; b[0] = (int)bw[0]; b[1] = (int)bw[1];
    const mxf_v8f d = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, (mxf_v8f)(0.f));
    for (int r = 0; r < 8; ++r) out[(8 * h + r) * 16 + c] = d[r];   // D[m = 8 h + r][n = c]
}

}  // namespace

// Pack one expert matrix (device canonical planes) into MXF records at `out` (device, N K 17 / 32 + 4 N bytes). Returns 0.
// db3 0: the 8-bit d plane (v2); 1: the 3-bit plane (v3; returns 4 if a row's E8M0 span exceeds 7). scratch: >= N + 4 bytes.
static size_t mxf_dbytes(int N, int K, int db3) { return db3 ? (size_t)(N >> 4) * (((K >> 6) + 9) / 10) * 128 : (size_t)(N >> 4) * (K >> 6) * 32; }
extern "C" size_t r4d_mxf_bytes(int N, int K, int db3) { return (size_t)(N >> 4) * (K >> 6) * 512 + mxf_dbytes(N, K, db3) + (size_t)N * 4; }
extern "C" int r4d_mxf_pack(const void* codes, const void* e8, int N, int K, void* out, void* scratch, int db3, long stream) {
    hipStream_t s = (hipStream_t)stream;
    uint8_t* wref = (uint8_t*)scratch + 4;   // N bytes
    int* bad = (int*)scratch;
    float* cs = (float*)((uint8_t*)out + (size_t)(N >> 4) * (K >> 6) * 512 + mxf_dbytes(N, K, db3));
    if (hipMemsetAsync(bad, 0, 4, s) != hipSuccess) return 1;
    hipLaunchKernelGGL(mxf_rowref, dim3((N + 255) / 256), dim3(256), 0, s, (const uint8_t*)e8, N, K, wref, cs);
    const long total = (long)(N >> 4) * (K >> 6) * 32;
    hipLaunchKernelGGL(mxf_pack_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, s, (const uint8_t*)codes, (const uint8_t*)e8,
                       (const uint8_t*)wref, N, K, (uint8_t*)out, db3 ? 0 : 1);
    if (db3) {
        const long t3 = (long)(N >> 4) * (((K >> 6) + 9) / 10) * 32;
        hipLaunchKernelGGL(mxf_pack_d3_kernel, dim3((unsigned)((t3 + 255) / 256)), dim3(256), 0, s, (const uint8_t*)e8, (const uint8_t*)wref, N, K,
                           (uint8_t*)out, bad);
        int hb = 0;
        if (hipMemcpyAsync(&hb, bad, 4, hipMemcpyDeviceToHost, s) != hipSuccess || hipStreamSynchronize(s) != hipSuccess) return 1;
        if (hb) return 4;
    }
    return hipGetLastError() == hipSuccess ? 0 : 1;
}

// The work list of a call's routing (items: int [2 + 2 cap]); one 512-thread block.
extern "C" int r4d_mxf_items(const int* off, int nE, int RB, int* items, int cap, long stream) {
    if (nE > 512) return 2;
    hipLaunchKernelGGL(mxf_items_kernel, dim3(1), dim3(512), 0, (hipStream_t)stream, off, nE, RB, items, cap);
    return 0;
}
extern "C" int r4d_mxf_items_cap(int nE, int TR, int RB) { return (nE < TR ? nE : TR) + (TR + RB - 1) / RB; }

// One routed-expert GEMM call. cfg: ttmax (1 / 2 / 4: 16-row token tiles a work item), nw (16-channel tiles a wave, 4 waves a
// block), pf (2 / 4 bundles of weight lookahead), wpol (weight cache policy: 0 temporal, 1 nontemporal, 3 last use), xpf
// (activations one bundle ahead), mode (0 = the kernel; ablations above).
extern "C" int r4d_mxf_gemm(const void* A, const float* As, long lda, int sld, const void* const* W, const int* sorted, const int* off,
                            const int* items, int cap, void* Y, long ldy, int N0, int N1, int K0, int K1, int topk, int gather, int parts,
                            int ttmax, int nw, int pf, int wpol, int xpf, int mode, int db3, int epi, long stream) {
    MxfArgs p;
    p.A = (const uint8_t*)A; p.As = As; p.lda = lda; p.sld = sld; p.W = (const uint8_t* const*)W;
    p.sorted = sorted; p.off = off; p.items = items; p.Y = (uint16_t*)Y; p.ldy = ldy;
    p.N0 = N0; p.N1 = N1; p.K0 = K0; p.K1 = K1; p.Nmax = N0 > N1 ? N0 : N1; p.topk = topk; p.gather = gather; p.parts = parts;
    const int cg = (p.Nmax / 16 + 4 * nw - 1) / (4 * nw);
    const MxfFn fn = mxf_pick(ttmax, nw, pf, wpol, xpf, mode, db3, epi);
    if (!fn) { std::fprintf(stderr, "r4d_mxf_gemm: form t%d n%d p%d pol%d x%d mode %d d3 %d epi %d not instantiated\n", ttmax, nw, pf, wpol, xpf, mode, db3, epi); return 3; }
    hipLaunchKernelGGL(fn, dim3((unsigned)cg, (unsigned)cap), dim3(128), 0, (hipStream_t)stream, p);
    return hipGetLastError() == hipSuccess ? 0 : 1;
}

extern "C" int r4d_mxf_subtest(void) {
    float* d = nullptr;
    if (hipMalloc(&d, 256 * 4) != hipSuccess) return -1;
    hipLaunchKernelGGL(mxf_subtest_kernel, dim3(1), dim3(32), 0, 0, d);
    float h[256];
    if (hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost) != hipSuccess) return -1;
    hipFree(d);
    int bad = 0;
    for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 16; ++n) {
            unsigned v = (unsigned)(16 * m + n);
            if ((v & 0x7f) == 0x7f) v = 0;
            const int sg = v >> 7, ex = (v >> 3) & 15, mt = v & 7;
            float ref = ex ? ldexpf(1.0f + mt / 8.0f, ex - 7) : ldexpf(mt / 8.0f, -6);
            if (sg) ref = -ref;
            const float got = h[m * 16 + n];
            if (got != ref) {
                if (bad < 8) std::printf("  subtest: e4m3 byte %02x -> %g, want %g\n", v, got, ref);
                ++bad;
            }
        }
    return bad;
}
