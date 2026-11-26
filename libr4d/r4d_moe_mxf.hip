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
//
// Round 2 (branch kt-mxf2-1126, "MXF2"; build-r2.md): the same body plus
//   - FUSE: gate_up writes h = the served swiglu_clamped_quant's E4M3 codes + (row, 128) scales from its own accumulators (a block =
//     128 h channels = 8 gate + 8 up tiles; LDS h rows; one barrier) -- the down call's input, byte-identical to gate_up + that op;
//   - mxf_qi_kernel: r4d_quant_act_fp8's body + the work list in one launch;
//   - bundle-major code records (r4d_mxf_pack db3 | 2), a lossless re-layout;
//   - mxf_chain_kernel: the decode chain (quant + items, fused gate_up, down) in ONE launch, ordered by device counters;
//   - measured and not in the rule: 128-row items (two 2 x 8 passes), activations through LDS (XL).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

#include "r4d_common.h"   // f32_to_bf16, bf16_to_f32, r4d_wave_max (round 2: the fused SwiGLU + quant epilogue, the quant + items launch)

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
                                int K, uint8_t* __restrict__ out, int d8, int bmaj) {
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
    const long rec = bmaj ? (long)b * (N >> 4) + t : tb;   // round 2: bundle-major record order on request
    *(mxf_u4*)(out + (size_t)rec * 512 + 16 * l) = w;   // v2: codes plane, 512-byte records (cache-line aligned)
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
    // round 2 FUSE: the gate_up epilogue writes h = swiglu_clamped(gate, up) as the served quantiser's E4M3 codes + (row, 128) scales
    uint8_t* Hq; float* Hs; long ldq; int sldq; float limit;
    int bmaj;   // round 2: code records bundle-major ([bundle][tile]) instead of tile-major ([tile][bundle]); the d plane stays tile-major
};
constexpr int kHS = 136;   // FUSE: LDS h row stride (bf16), 128 + 8 so the 16 token lanes of a tile spread over the banks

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
// Round 2: the wave's NW tiles come as a list tl (not necessarily consecutive); FUSE 1 = gate_up with tiles tl[j] (gate) and
// tl[j + NW / 2] (the up tile of the same h channels): the epilogue writes h (bf16, the served swiglu_clamped expression on the
// bf16-rounded gate / up values this kernel would store) to the block's LDS rows `hb`; the kernel quantises them after a barrier.
// XL 1 (round 2, 4 waves, TT <= 4): the activation operand through LDS -- the block's 16 TT rows of each 128-K chunk are copied
// once (two threads a row, 64 B each, one chunk ahead in VGPRs) into a double buffer `xs` and every wave reads its B fragments
// there (ds_read_b64 a token tile a K16 step), one barrier a chunk; the 4 waves of a block share the rows, so a block issues a
// quarter of the global activation loads. The per-element sequence is unchanged.
constexpr int kXR = 144, kXB = 64 * kXR;   // XL: LDS row stride (128 B + 16), one chunk buffer
// XCOH (round 2, the one-launch chain): the activation and scale loads at device scope (gfx12 CPol SCOPE_DEV = 2 << 3), so they read
// the L2 copy another block of the same launch wrote, with no L0 invalidate (agent acquire fence) a block.
template <int TT, int NW, int PF, int WPOL, int XPF, int MODE, int DB3, int EPI, int FUSE, int XL = 0, int XCOH = 0>
__device__ __forceinline__ void mxf_body(const MxfArgs& p, const uint2* __restrict__ tab, uint4* __restrict__ stg, uint16_t* __restrict__ hb,
                                         uint8_t* __restrict__ xs, int e, int r0, int rows, int base, int N, int K, const int (&tl)[NW], int lane) {
    const int t0 = tl[0];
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
    // XL staging role: thread t copies row t / 2, bytes 64 (t & 1) .. + 63 of each chunk
    unsigned sto = 0; int sdst = 0; bool son = false;
    if constexpr (XL) {
        const int tid = (int)threadIdx.x, r = tid >> 1, hh = tid & 1;
        son = r < 16 * TT;
        const int rl = r < rows ? r : rows - 1;
        const int pos = base + r0 + rl;
        int arow = pos;
        if (p.gather) { const int sv = p.sorted[pos]; arow = (sv < 0 ? 0 : sv) / p.topk; }
        sto = (unsigned)arow * (unsigned)p.lda + 64u * (unsigned)hh;
        sdst = r * kXR + 64 * hh;
    }
    const int kpb = K >> 6, ntile = N >> 4, nch = K >> 7;
    const uint8_t* We = mxf_up(p.W[e]);
    const __amdgpu_buffer_rsrc_t wr = mxf_rsrc(We);
    const unsigned tbytes = (unsigned)kpb * 512u, dplane = (unsigned)ntile * tbytes;
    const unsigned nq = (unsigned)(kpb + 9) / 10u;   // DB3: d dwords a lane a tile
    const unsigned dbytes = DB3 ? (unsigned)ntile * nq * 128u : (unsigned)ntile * (unsigned)kpb * 32u;
    unsigned wtile[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) wtile[j] = (unsigned)min(tl[j], ntile - 1);
    const unsigned vw = 16u * (unsigned)lane, vd = (unsigned)lane;
    mxf_v8f acc[NW][TT];
#pragma unroll
    for (int j = 0; j < NW; ++j)
#pragma unroll
        for (int i = 0; i < TT; ++i) acc[j][i] = (mxf_v8f)(0.f);
    float sprev[TT], snext[TT];
#pragma unroll
    for (int i = 0; i < TT; ++i) {
        sprev[i] = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(sr, soff[i], 0, XCOH ? 16 : 0));
        snext[i] = nch > 1 ? __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(sr, soff[i], 4, XCOH ? 16 : 0)) : 1.f;
    }
    if constexpr (MODE != 6) {
        // K loop v6: one iteration = one 128-K chunk = two 64-K bundles (buffers 0 / 1, static), the carry once at the chunk start.
        // Weights PF = 2 bundles ahead (bundle 2c + 2 + f is issued right after bundle 2c + f is consumed); activations XPF 1: one
        // bundle ahead, 0: at the bundle start.
        mxf_u4 wq[2][NW];
        unsigned dq[2][NW];
        unsigned d3c[NW], d3n[NW];   // DB3: the lane's current / next ten-bundle d dword a tile
        const unsigned tstr = p.bmaj ? 512u : tbytes, bstr = p.bmaj ? (unsigned)ntile * 512u : 512u;   // record (tile, bundle) strides
        auto ldwb = [&](int f, int kb) {
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                wq[f][j] = __builtin_amdgcn_raw_buffer_load_b128(wr, vw, (int)(wtile[j] * tstr + (unsigned)kb * bstr), WPOL);
                if constexpr (!DB3) dq[f][j] = __builtin_amdgcn_raw_buffer_load_b8(wr, vd, (int)(dplane + (wtile[j] * (unsigned)kpb + (unsigned)kb) * 32u), 0);
            }
        };
        auto ldd3 = [&](unsigned* dst, int q) {
#pragma unroll
            for (int j = 0; j < NW; ++j) dst[j] = __builtin_amdgcn_raw_buffer_load_b32(wr, 4u * (unsigned)lane, (int)(dplane + (wtile[j] * nq + (unsigned)q) * 128u), 0);
        };
        mxf_u4 xq[XL ? 1 : 2][XL ? 1 : TT][2];
        mxf_u4 stv[XL ? 4 : 1];
        auto stage_ld = [&](int c) {
            if constexpr (XL) {
                if (son) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) stv[q] = __builtin_amdgcn_raw_buffer_load_b128(ar, sto, c * 128 + 16 * q, 0);
                }
            }
        };
        auto stage_st = [&](int c) {
            if constexpr (XL) {
                if (son) {
                    uint8_t* d = xs + (c & 1) * kXB + sdst;
#pragma unroll
                    for (int q = 0; q < 4; ++q) *(mxf_u4*)(d + 16 * q) = stv[q];
                }
            }
        };
        auto ldx = [&](int f, int kb) {
          if constexpr (!XL) {
#pragma unroll
            for (int i = 0; i < TT; ++i) {
                xq[f][i][0] = __builtin_amdgcn_raw_buffer_load_b128(ar, aoff[i], kb * 64, XCOH ? 16 : 0);
                xq[f][i][1] = __builtin_amdgcn_raw_buffer_load_b128(ar, aoff[i], kb * 64 + 16, XCOH ? 16 : 0);
            }
          }
        };
        auto bundle = [&](int f, int kb) {
            if constexpr (XL) {
            } else if constexpr (MODE == 5) {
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
                mxf_v2i bx[XL ? TT : 1];
                if constexpr (XL) {
                    const uint8_t* xb = xs + ((kb >> 1) & 1) * kXB + c16 * kXR + 64 * (kb & 1) + 32 * h + 8 * s;
#pragma unroll
                    for (int i = 0; i < TT; ++i) {
                        if constexpr (MODE == 5) { const unsigned hh = (unsigned)kb * 0x9E3779B9u ^ (unsigned)lane ^ (unsigned)(s + 4 * i); bx[i][0] = (int)(hh & 0x3f3f3f3fu); bx[i][1] = (int)((hh * 3u) & 0x3f3f3f3fu); }
                        else bx[i] = *(const mxf_v2i*)(xb + 16 * i * kXR);
                    }
                }
#pragma unroll
                for (int j = 0; j < NW; ++j) {
                    const mxf_v2i a = mxf_dec(wq[f][j][s], tb[j].x, tb[j].y);
#pragma unroll
                    for (int i = 0; i < TT; ++i) {
                        mxf_v2i b;
                        if constexpr (XL) b = bx[i];
                        else {
                            const mxf_u4& xv = xq[XL ? 0 : f][XL ? 0 : i][s >> 1];
                            b[0] = (int)xv[2 * (s & 1)];
                            b[1] = (int)xv[2 * (s & 1) + 1];
                        }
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
        if constexpr (MODE != 5 && XPF && !XL) ldx(0, 0);
        if constexpr (XL && MODE != 5) { stage_ld(0); stage_st(0); __syncthreads(); }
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
                    if (c + 1 < nch) snext[i] = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(sr, soff[i], (c + 1) * 4, XCOH ? 16 : 0));
#pragma unroll
                    for (int j = 0; j < NW; ++j) acc[j][i] *= q;
                }
            }
            if constexpr (XL && MODE != 5) { if (c + 1 < nch) stage_ld(c + 1); }
            if constexpr (MODE != 5 && XPF && !XL) ldx(1, kb + 1);
            bundle(0, kb);
            if constexpr (MODE != 3) { if (kb + 2 < kpb) ldwb(0, kb + 2); }
            if constexpr (MODE != 5 && XPF && !XL) { if (kb + 2 < kpb) ldx(0, kb + 2); }
            bundle(1, kb + 1);
            if constexpr (MODE != 3) { if (kb + 3 < kpb) ldwb(1, kb + 3); }
            if constexpr (XL && MODE != 5) { if (c + 1 < nch) stage_st(c + 1); __syncthreads(); }
        }
    }
    // store: (acc * s_last) * cscale -> bf16, 16 B a (tile, token); EPI 1: through the wave's LDS slice, full NW x 32-byte row
    // segments (a row's NW tiles in one store instruction a lane group)
    const float* cs = (const float*)(We + (size_t)dplane + dbytes);
    if constexpr (FUSE) {
        constexpr int NP = NW / 2;
        const float lim = p.limit;
#pragma unroll
        for (int j = 0; j < NP; ++j) {
            const int chg = 16 * tl[j] + 8 * h, chu = 16 * tl[j + NP] + 8 * h;
            const float4 ga = *(const float4*)(cs + chg), gb = *(const float4*)(cs + chg + 4);
            const float4 ua = *(const float4*)(cs + chu), ub = *(const float4*)(cs + chu + 4);
            const float cg8[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
            const float cu8[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
            const int hcol = 16 * (tl[j] & 7) + 8 * h;   // within the block's 128 h channels (gate tiles 8 bx .. 8 bx + 7)
#pragma unroll
            for (int i = 0; i < TT; ++i) {
                unsigned o[4];
#pragma unroll
                for (int r = 0; r < 8; r += 2) {
                    unsigned hv[2];
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        // the bf16 bytes this kernel stores for gate / up (the unfused store's expression), read back as the served
                        // swiglu_clamped_quant reads them; then its expression, rounded to bf16 (r4d_glm.hip swiglu_clamped_quant_kernel)
                        const unsigned ug = __float_as_uint((acc[j][i][r + q] * sprev[i]) * cg8[r + q]);
                        const unsigned uu = __float_as_uint((acc[j + NP][i][r + q] * sprev[i]) * cu8[r + q]);
                        const float g = fminf(__uint_as_float(((ug + 0x7fffu + ((ug >> 16) & 1u)) >> 16) << 16), lim);
                        const float u = fminf(fmaxf(__uint_as_float(((uu + 0x7fffu + ((uu >> 16) & 1u)) >> 16) << 16), -lim), lim);
                        hv[q] = (unsigned)f32_to_bf16((g / (1.0f + expf(-g))) * u);
                    }
                    o[r >> 1] = hv[0] | (hv[1] << 16);
                }
                *(uint4*)(hb + (16 * i + c16) * kHS + hcol) = uint4{o[0], o[1], o[2], o[3]};
            }
        }
        return;
    }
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
        const int t = tl[j];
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

// Round 2 kernel: WAVES waves a block (4 or 8), each NW tiles. FUSE 0: a block = WAVES x NW consecutive 16-channel tiles. FUSE 1
// (gate_up): a block = 128 h channels = 8 gate tiles + their 8 up tiles (gate tiles 8 bx .. 8 bx + 7, up tiles W / 16 + the same;
// W = N / 2 of the expert's class), a wave NW / 2 gate tiles + their up tiles; after the K loops the block's h rows (LDS, bf16) are
// quantised exactly as r4d_glm.hip swiglu_clamped_quant_kernel does (a wave a row, a lane four columns, amax / 448, the clamp,
// v_cvt_pk_fp8_f32) into p.Hq / p.Hs at the slot's position: the down call's activation codes and scales, so no separate
// SwiGLU / quant launch.
// TTMAX 8 (128-row work items, round 2): NW must be 4. Up to 64 rows a wave runs one 4 x tt body; 65-128 rows two passes of a
// 2 x tt body (tt rounded up to 6 or 8), each over 2 of the wave's tiles (FUSE: one gate tile + its up tile a pass), so the expert's
// weights are read and decoded once a 128-row item instead of once a 64-row item. Every body has the same per-element sequence.
// The items are read with relaxed agent-scope atomic loads (vector memory): the one-launch decode chain (mxf_chain_kernel) writes
// them in the same launch, and a scalar-cache line of an earlier call's list must not be read.
__device__ __forceinline__ int mxf_ldi(const int* q) { return __builtin_amdgcn_readfirstlane(__hip_atomic_load(q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)); }
template <int TTMAX, int FUSE, int XL>
constexpr int mxf_lds_bytes() {
    constexpr int kLdsH = FUSE ? 16 * TTMAX * kHS * 2 : 0, kLdsX = XL ? 2 * kXB : 0;
    return (kLdsH > kLdsX ? kLdsH : kLdsX) > 0 ? (kLdsH > kLdsX ? kLdsH : kLdsX) : 16;
}
// One block's work (item by, channel group bx); false when the block has nothing to do (block-uniform). Every thread of the
// block calls it (FUSE / XL take barriers).
template <int TTMAX, int NW, int PF, int WPOL, int XPF, int MODE, int DB3, int EPI, int FUSE, int WAVES, int XL, int XCOH = 0>
__device__ __forceinline__ bool mxf_gemm_block(const MxfArgs& p, int bx, int by, uint8_t* ldsall, uint2* tab, uint4* stgall) {
    static_assert(!XL || (WAVES == 4 && TTMAX == 4 && NW == 4), "XL: the 4 x 4 form, 64-row items");
    static_assert(TTMAX != 8 || NW == 4 || NW == 2, "the 128-row form runs 4 tiles a wave (two passes above 64 rows) or 2 (one pass)");
    static_assert(!FUSE || WAVES * NW == 16, "a fused block covers 16 tiles = 128 h channels");
    // FUSE h rows and the XL activation buffers share the LDS (h is written after the last chunk's barrier)
    uint16_t* const hball = (uint16_t*)ldsall;
    uint8_t* const xs = ldsall;
    if (by >= mxf_ldi(p.items)) return false;
    const int e = mxf_ldi(p.items + 2 + 2 * by), r0 = mxf_ldi(p.items + 3 + 2 * by);
    const int cls = e & 1, N = cls ? p.N1 : p.N0, K = cls ? p.K1 : p.K0;
    if constexpr (FUSE) { if (bx * 256 >= N) return false; }   // whole block past this expert's h width
    else { if (bx * WAVES * NW * 16 >= N) return false; }
    const int base = mxf_u(p.off[e]), ne = mxf_u(p.off[e + 1]) - base;
    const int rows = min(16 * TTMAX, ne - r0);
    if (rows <= 0) return false;   // block-uniform
    if (threadIdx.x < 16) tab[threadIdx.x] = uint2{kMxfMag[threadIdx.x][0], kMxfMag[threadIdx.x][1]};
    __syncthreads();
    const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    int tl[NW];
    if constexpr (FUSE) {
        const int g0 = 8 * bx + wave * (NW / 2), wt = N >> 5;
#pragma unroll
        for (int j = 0; j < NW / 2; ++j) { tl[j] = g0 + j; tl[j + NW / 2] = wt + g0 + j; }
    } else {
        const int t0 = (bx * WAVES + wave) * NW;
        if (!XL && t0 >= (N >> 4)) return true;   // XL: every wave takes the barriers (its stores skip tiles past the width)
#pragma unroll
        for (int j = 0; j < NW; ++j) tl[j] = t0 + j;
    }
    uint4* stg = stgall + (EPI ? wave * 16 * 2 * NW : 0);
    uint16_t* hb = hball;
#define MXF_B(TTv, NWv, TLv) mxf_body<TTv, NWv, PF, WPOL, XPF, MODE, DB3, EPI, FUSE, XL, XCOH>(p, tab, stg, hb, xs, e, r0, rows, base, N, K, TLv, lane)
    if constexpr (TTMAX == 1) MXF_B(1, NW, tl);
    else if constexpr (TTMAX == 8 && NW == 2) {   // one pass of 2 x tt (tt 5-6 -> 6, 7-8 -> 8)
        const int tt = (rows + 15) >> 4;
        if (tt == 1) MXF_B(1, 2, tl);
        else if (tt == 2) MXF_B(2, 2, tl);
        else if (tt == 3) MXF_B(3, 2, tl);
        else if (tt == 4) MXF_B(4, 2, tl);
        else if (tt <= 6) MXF_B(6, 2, tl);
        else MXF_B(8, 2, tl);
    } else if constexpr (TTMAX == 8) {
        const int tt = (rows + 15) >> 4;
        if (tt == 1) MXF_B(1, 4, tl);
        else if (tt == 2) MXF_B(2, 4, tl);
        else if (tt == 3) MXF_B(3, 4, tl);
        else if (tt == 4) MXF_B(4, 4, tl);
        else {
            int ta[2], tb[2];
            if constexpr (FUSE) { ta[0] = tl[0]; ta[1] = tl[2]; tb[0] = tl[1]; tb[1] = tl[3]; }
            else { ta[0] = tl[0]; ta[1] = tl[1]; tb[0] = tl[2]; tb[1] = tl[3]; }
            if (tt <= 6) { MXF_B(6, 2, ta); MXF_B(6, 2, tb); }
            else { MXF_B(8, 2, ta); MXF_B(8, 2, tb); }
        }
    } else {
        const int tt = (rows + 15) >> 4;
        if (tt == 1) MXF_B(1, NW, tl);
        else if (tt == 2) MXF_B(2, NW, tl);
        else if (TTMAX >= 3 && tt == 3) MXF_B((TTMAX >= 3 ? 3 : 1), NW, tl);
        else MXF_B(TTMAX, NW, tl);
    }
#undef MXF_B
    if constexpr (FUSE) {   // the block's h rows -> E4M3 + (row, 128) scale, swiglu_clamped_quant_kernel's group code
        __syncthreads();
        uint8_t* hq = p.Hq + (size_t)(base + r0) * (size_t)p.ldq + 128 * bx;
        float* hs = p.Hs + (size_t)(base + r0) * (size_t)p.sldq + bx;
        for (int rr = wave; rr < rows; rr += WAVES) {
            const uint2 w = *(const uint2*)(hb + rr * kHS + 4 * lane);
            float v[4] = {bf16_to_f32((uint16_t)(w.x & 0xffffu)), bf16_to_f32((uint16_t)(w.x >> 16)), bf16_to_f32((uint16_t)(w.y & 0xffffu)),
                          bf16_to_f32((uint16_t)(w.y >> 16))};
            float m = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
            m = r4d_wave_max(m);
            const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
            if (!lane) hs[(size_t)rr * p.sldq] = sc;
            const float inv = 1.0f / sc;
            int pk = 0;
            pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f), fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk, false);
            pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f), fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk, true);
            *(uint32_t*)(hq + (size_t)rr * p.ldq + 4 * lane) = (uint32_t)pk;
        }
    }
    return true;
}
template <int TTMAX, int NW, int PF, int WPOL, int XPF, int MODE, int DB3 = 0, int EPI = 0, int FUSE = 0, int WAVES = 4, int XL = 0>
__global__ __launch_bounds__(32 * WAVES) void mxf_gemm_kernel(MxfArgs p) {
    __shared__ uint2 tab[16];
    __shared__ uint4 stgall[EPI ? WAVES * 16 * 2 * NW : 1];
    __shared__ __attribute__((aligned(16))) uint8_t ldsall[mxf_lds_bytes<TTMAX, FUSE, XL>()];
    mxf_gemm_block<TTMAX, NW, PF, WPOL, XPF, MODE, DB3, EPI, FUSE, WAVES, XL>(p, (int)blockIdx.x, (int)blockIdx.y, ldsall, tab, stgall);
}

// ---- round 2: the served quantiser (r4d_quant_act_fp8.hip quant_act_fp8_body<false, false, false>, verbatim) and the work list in
// ONE launch: blocks 0 .. M - 1 quantise a row each (256 threads, a wave a 128-group), block M builds the items (as
// mxf_items_kernel, two experts a thread). Same codes and scales as r4d_quant_act_fp8 (same expression, same compiler).
__device__ __forceinline__ void mxf_items_block(const int* __restrict__ off, int nE, int RB, int* __restrict__ items, int cap, int* sc) {
        const int t = threadIdx.x;
        const int e0 = 2 * t, e1 = 2 * t + 1;
        const int n0 = e0 < nE ? (off[e0 + 1] - off[e0] + RB - 1) / RB : 0, n1 = e1 < nE ? (off[e1 + 1] - off[e1] + RB - 1) / RB : 0;
        sc[t] = n0 + n1;
        __syncthreads();
        for (int d = 1; d < 256; d <<= 1) {
            const int v = t >= d ? sc[t - d] : 0;
            __syncthreads();
            sc[t] += v;
            __syncthreads();
        }
        const int start = sc[t] - n0 - n1;
        for (int i = 0; i < n0; ++i)
            if (start + i < cap) { items[2 + 2 * (start + i)] = e0; items[3 + 2 * (start + i)] = i * RB; }
        for (int i = 0; i < n1; ++i)
            if (start + n0 + i < cap) { items[2 + 2 * (start + n0 + i)] = e1; items[3 + 2 * (start + n0 + i)] = i * RB; }
        if (t == 255) items[0] = sc[255] < cap ? sc[255] : cap;
}
__device__ __forceinline__ void mxf_quant_row(const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s, uint32_t K,
                                              uint32_t nkb, uint32_t row) {
    constexpr uint32_t kWave = 32, kWaves = 8, kGroup = 128;
    const uint32_t x_ld = K, q_ld = K, s_ld = nkb;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const size_t xrow = (size_t)row * x_ld;
    const size_t qrow = (size_t)row * q_ld;
    for (uint32_t kb = wave; kb < nkb; kb += kWaves) {
        const uint32_t c0 = kb * kGroup + lane * 4u;
        float v[4];
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t c = c0 + (uint32_t)j;
            v[j] = c < K ? __uint_as_float((uint32_t)x[xrow + c] << 16) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
        m = r4d_wave_max(m);
        constexpr float kTop = 448.0f;
        const float sc = m > 0.0f ? m * (1.0f / kTop) : 1.0f;
        if (lane == 0) s[(size_t)row * s_ld + kb] = sc;
        const float inv = 1.0f / sc;
        int pk = 0;
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f), fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk, false);
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f), fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk, true);
        if (c0 < K) *(uint32_t*)(q + qrow + c0) = (uint32_t)pk;
    }
}
__global__ __launch_bounds__(256) void mxf_qi_kernel(const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s, uint32_t K,
                                                     uint32_t nkb, int M, const int* __restrict__ off, int nE, int RB, int* __restrict__ items,
                                                     int cap) {
    __shared__ int sc[256];
    if ((int)blockIdx.x == M) mxf_items_block(off, nE, RB, items, cap, sc);
    else mxf_quant_row(x, q, s, K, nkb, blockIdx.x);
}

// ---- round 2: the decode chain in ONE launch (quant + items, gate_up with the fused SwiGLU + quant epilogue, down). Blocks in launch
// order: M quant rows, 1 items block, ngu gate_up blocks (item-major, cgg channel groups an item), nd down blocks (cgd an item);
// 256 threads (gate_up: 8 waves x 1 gate + 1 up tile; down: 8 waves x 2 tiles). Ordering by device counters in `sync` (zero
// before and after a launch): sync[0] counts finished quant / items blocks, every gate_up / down block waits for M + 1 (acquire)
// and the last of them to pass resets it (sync[3] counts the passes); cnt[item] counts the item's finished gate_up blocks, its
// down blocks wait for all of them; the last down block of an item resets cnt / dpass. v2: no pass counter -- the last quant /
// items block resets sync[0] and stores the launch's epoch (host-incremented, never repeated) in sync[1], which the others await. A block only waits on blocks with a lower
// id, which the hardware dispatched earlier (in-order workgroup dispatch), so the waits cannot deadlock. The arithmetic of every
// output element is the two-launch decode form's (same bodies), so the bits are the same.
template <int DB3, int XC>
__global__ __launch_bounds__(256) void mxf_chain_kernel(MxfArgs g, MxfArgs d, const uint16_t* __restrict__ x, int M, int K, int nE, int RB, int cap,
                                                        int cgg, int cgd, int ngu, int nd, int* __restrict__ sync, int epoch) {
    __shared__ uint2 tab[16];
    __shared__ uint4 stgall[1];
    __shared__ __attribute__((aligned(16))) uint8_t ldsall[mxf_lds_bytes<4, 1, 0>()];
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x;
    int* cnt = sync + 4;
    int* dpass = cnt + cap;
    if (b <= M) {
        if (b == M) mxf_items_block(d.off, nE, RB, (int*)g.items, cap, (int*)ldsall);
        else mxf_quant_row(x, (uint8_t*)g.A, (float*)g.As, (uint32_t)K, (uint32_t)(K / 128), (uint32_t)b);
        __threadfence();
        __syncthreads();
        if (!tid && atomicAdd(&sync[0], 1) == M) {   // the last quant / items block: reset the count, publish this launch's epoch
            atomicExch(&sync[0], 0);
            __threadfence();
            atomicExch(&sync[1], epoch);
        }
        return;
    }
    if (!tid) while (__hip_atomic_load(&sync[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != epoch) __builtin_amdgcn_s_sleep(2);
    __syncthreads();
    if constexpr (!XC) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const int j = b - M - 1;
    if (j < ngu) {
        const int by = j / cgg;
        const bool ok = mxf_gemm_block<4, 2, 2, 1, 1, 0, DB3, 0, 1, 8, 0, XC>(g, j % cgg, by, ldsall, tab, stgall);
        if (ok) {
            __threadfence();
            __syncthreads();
            if (!tid) atomicAdd(&cnt[by], 1);
        }
        return;
    }
    const int j2 = j - ngu, by = j2 / cgd;
    if (by >= mxf_ldi(g.items)) return;
    {
        const int e = mxf_ldi(g.items + 2 + 2 * by);
        const int Ng = (e & 1) ? g.N1 : g.N0, need = (Ng + 255) / 256;
        if (!tid) while (__hip_atomic_load(&cnt[by], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < need) __builtin_amdgcn_s_sleep(1);
        __syncthreads();
        if constexpr (!XC) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    mxf_gemm_block<4, 2, 2, 1, 1, 0, DB3, 0, 0, 8, 0, XC>(d, j2 % cgd, by, ldsall, tab, stgall);
    __syncthreads();
    if (!tid && atomicAdd(&dpass[by], 1) == cgd - 1) { atomicExch(&cnt[by], 0); atomicExch(&dpass[by], 0); }
}

// ---- round 2 bench reference: r4d_glm.hip swiglu_clamped_quant_kernel (the served gated quantiser after the a8 gate_up), verbatim
// but for R4D_IKA_ENTRY, so the unfused chains (--swq) run the engine's SwiGLU + quant op on their own gate_up output.
__global__ void __launch_bounds__(256)
    mxf_swq_ref_kernel(const uint16_t* gu, uint16_t* y, uint8_t* q, float* s, long gp, long yp, long qp, long sp, int n, int nkb, float limit) {
    const long r = blockIdx.x;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (int kb = wave; kb < nkb; kb += (int)(blockDim.x >> 5)) {
        const int c0 = kb * 128 + lane * 4;
        float v[4], m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + j;
            v[j] = 0.0f;
            if (c < n) {
                const float g = fminf(bf16_to_f32(gu[r * gp + c]), limit);
                const float u = fminf(fmaxf(bf16_to_f32(gu[r * gp + n + c]), -limit), limit);
                const uint16_t h = f32_to_bf16((g / (1.0f + expf(-g))) * u);
                if (y) y[r * yp + c] = h;
                v[j] = bf16_to_f32(h);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
        if (!lane) s[r * sp + kb] = sc;
        const float inv = 1.0f / sc;
        int pk = 0;
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f), fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk, false);
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f), fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk, true);
        if (c0 < n) *(uint32_t*)(q + r * qp + c0) = (uint32_t)pk;
    }
}

typedef void (*MxfFn)(MxfArgs);
#define MXF_KF(T, W, P, L, X, M, D, F, V) \
    if (ttmax == T && nw == W && pf == P && wpol == L && xpf == X && mode == M && db3 == D && !epi && fuse == F && waves == V && !xl) \
        return mxf_gemm_kernel<T, W, P, L, X, M, D, 0, F, V>;
#define MXF_KX(M, D, F) \
    if (ttmax == 4 && nw == 4 && pf == 2 && wpol == 0 && xpf == 0 && mode == M && db3 == D && !epi && fuse == F && waves == 4 && xl) \
        return mxf_gemm_kernel<4, 4, 2, 0, 0, M, D, 0, F, 4, 1>;
#define MXF_M4(T, W, P, L, X, D, F, V) MXF_KF(T, W, P, L, X, 0, D, F, V) MXF_KF(T, W, P, L, X, 3, D, F, V) MXF_KF(T, W, P, L, X, 5, D, F, V) MXF_KF(T, W, P, L, X, 6, D, F, V)
MxfFn mxf_pick(int ttmax, int nw, int pf, int wpol, int xpf, int mode, int db3, int epi, int fuse, int waves, int xl) {
    // round 2: the 64-row prefill form with the activations through LDS (XL), unfused (down) and fused (gate_up); 3-bit and 8-bit d
    MXF_KX(0, 1, 0) MXF_KX(3, 1, 0) MXF_KX(5, 1, 0) MXF_KX(6, 1, 0) MXF_KX(0, 1, 1) MXF_KX(3, 1, 1) MXF_KX(5, 1, 1) MXF_KX(6, 1, 1)
    MXF_KX(0, 0, 0) MXF_KX(0, 0, 1)
    // round 1's rule forms (8-bit / 3-bit d), unfused, 4 waves
    MXF_M4(4, 4, 2, 0, 0, 0, 0, 4) MXF_M4(4, 2, 2, 1, 1, 0, 0, 4) MXF_M4(4, 4, 2, 0, 0, 1, 0, 4) MXF_M4(4, 2, 2, 1, 1, 1, 0, 4)
    // round 2: the decode form unfused on 8 waves (the one-launch chain's down shape, for the A / B)
    MXF_KF(4, 2, 2, 1, 1, 0, 1, 0, 8)
    // round 2: the decode form's gate_up fused, 8 waves (1 gate + 1 up tile a wave)
    MXF_M4(4, 2, 2, 1, 1, 1, 1, 8) MXF_KF(4, 2, 2, 1, 1, 0, 0, 1, 8)
    // round 2: the 64-row prefill form's gate_up fused (4 waves x 2 gate + 2 up tiles)
    MXF_M4(4, 4, 2, 0, 0, 1, 1, 4) MXF_KF(4, 4, 2, 0, 0, 0, 0, 1, 4)
    // round 2: 128-row items, unfused (down; gate_up for the ablation) and fused (gate_up)
    MXF_M4(8, 4, 2, 0, 0, 1, 0, 4) MXF_M4(8, 4, 2, 0, 0, 1, 1, 4) MXF_KF(8, 4, 2, 0, 0, 0, 0, 0, 4) MXF_KF(8, 4, 2, 0, 0, 0, 0, 1, 4)
    // round 2: 128-row items, gate_up fused on 8 waves x (1 gate + 1 up tile), one pass
    MXF_M4(8, 2, 2, 0, 0, 1, 1, 8) MXF_KF(8, 2, 2, 0, 0, 0, 0, 1, 8)
    return nullptr;
}
#undef MXF_KF
#undef MXF_KX
#undef MXF_M4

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
    float* cs = (float*)((uint8_t*)out + (size_t)(N >> 4) * (K >> 6) * 512 + mxf_dbytes(N, K, db3 & 1));
    if (hipMemsetAsync(bad, 0, 4, s) != hipSuccess) return 1;
    hipLaunchKernelGGL(mxf_rowref, dim3((N + 255) / 256), dim3(256), 0, s, (const uint8_t*)e8, N, K, wref, cs);
    const long total = (long)(N >> 4) * (K >> 6) * 32;
    const int bmaj = (db3 >> 1) & 1;   // round 2: db3 | 2 = bundle-major code records
    db3 &= 1;
    hipLaunchKernelGGL(mxf_pack_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, s, (const uint8_t*)codes, (const uint8_t*)e8,
                       (const uint8_t*)wref, N, K, (uint8_t*)out, db3 ? 0 : 1, bmaj);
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
// Round 2: fuse 1 (gate_up only, parts 2) writes the down call's activations instead of Y: E4M3 codes Hq [rows][ldq] and scales Hs
// [rows][sldq] of h = swiglu_clamped(gate, up; limit), the served swiglu_clamped_quant_fp8's bytes; waves 4 or 8.
extern "C" int r4d_mxf_gemm2(const void* A, const float* As, long lda, int sld, const void* const* W, const int* sorted, const int* off,
                             const int* items, int cap, void* Y, long ldy, int N0, int N1, int K0, int K1, int topk, int gather, int parts,
                             int ttmax, int nw, int pf, int wpol, int xpf, int mode, int db3, int epi, int fuse, int waves, void* Hq, float* Hs,
                             long ldq, int sldq, float limit, long stream) {
    MxfArgs p;
    p.A = (const uint8_t*)A; p.As = As; p.lda = lda; p.sld = sld; p.W = (const uint8_t* const*)W;
    p.sorted = sorted; p.off = off; p.items = items; p.Y = (uint16_t*)Y; p.ldy = ldy;
    p.N0 = N0; p.N1 = N1; p.K0 = K0; p.K1 = K1; p.Nmax = N0 > N1 ? N0 : N1; p.topk = topk; p.gather = gather; p.parts = parts;
    p.Hq = (uint8_t*)Hq; p.Hs = Hs; p.ldq = ldq; p.sldq = sldq; p.limit = limit;
    p.bmaj = (db3 >> 1) & 1;   // round 2: db3 | 2 = bundle-major code records
    db3 &= 1;
    if (fuse && (parts != 2 || (N0 % 256) || (N1 % 256) || !Hq || !Hs)) return 2;
    const int cg = fuse ? (p.Nmax / 2 + 127) / 128 : (p.Nmax / 16 + (waves & 255) * nw - 1) / ((waves & 255) * nw);
    const int xl = (waves >> 8) & 1;   // round 2: waves | 256 = XL (the activations through LDS)
    waves &= 255;
    const MxfFn fn = mxf_pick(ttmax, nw, pf, wpol, xpf, mode, db3, epi, fuse, waves, xl);
    if (!fn) { std::fprintf(stderr, "r4d_mxf_gemm2: form t%d n%d p%d pol%d x%d mode %d d3 %d epi %d fuse %d waves %d xl %d not instantiated\n", ttmax, nw, pf, wpol, xpf, mode, db3, epi, fuse, waves, xl); return 3; }
    hipLaunchKernelGGL(fn, dim3((unsigned)cg, (unsigned)cap), dim3(32 * waves), 0, (hipStream_t)stream, p);
    return hipGetLastError() == hipSuccess ? 0 : 1;
}
extern "C" int r4d_mxf_gemm(const void* A, const float* As, long lda, int sld, const void* const* W, const int* sorted, const int* off,
                            const int* items, int cap, void* Y, long ldy, int N0, int N1, int K0, int K1, int topk, int gather, int parts,
                            int ttmax, int nw, int pf, int wpol, int xpf, int mode, int db3, int epi, long stream) {
    return r4d_mxf_gemm2(A, As, lda, sld, W, sorted, off, items, cap, Y, ldy, N0, N1, K0, K1, topk, gather, parts, ttmax, nw, pf, wpol, xpf, mode,
                         db3, epi, 0, 4, nullptr, nullptr, 0, 0, 0.0f, stream);
}
// Round 2: the served fp8 quantiser + the work list in one launch (x bf16 [M][K] -> q E4M3 [M][K], s f32 [M][K / 128]).
extern "C" int r4d_mxf_quant_items(const void* x, void* q, float* s, int M, int K, const int* off, int nE, int RB, int* items, int cap, long stream) {
    if (nE > 512 || K % 4) return 2;
    hipLaunchKernelGGL(mxf_qi_kernel, dim3((unsigned)M + 1), dim3(256), 0, (hipStream_t)stream, (const uint16_t*)x, (uint8_t*)q, s, (uint32_t)K,
                       (uint32_t)((K + 127) / 128), M, off, nE, RB, items, cap);
    return hipGetLastError() == hipSuccess ? 0 : 1;
}
// Round 2: the decode chain in one launch. x bf16 [M][K] -> aq / as (the gate_up's fp8 activations), items, gate_up (Wg, parts 2,
// widths N0g / N1g, fused: h -> Hq [rows][ldq] / Hs [rows][sldq]), down (Wd, N = Nd, K0d / K1d) -> Y [rows][ldy]. db3 as
// r4d_mxf_gemm2 (| 2 bundle-major). sync: >= 4 + 2 cap ints, zero before the first call (each call leaves it zero).
extern "C" int r4d_mxf_chain_dec(const void* x, int M, int K, void* aq, float* as, const void* const* Wg, const void* const* Wd, const int* sorted,
                                 const int* off, int nE, int topk, int* items, int cap, void* Hq, float* Hs, long ldq, int sldq, void* Y, long ldy,
                                 int N0g, int N1g, int K0d, int K1d, int Nd, int db3, float limit, int* sync, int epoch, long stream) {
    MxfArgs g, d;
    g.A = (const uint8_t*)aq; g.As = as; g.lda = K; g.sld = K / 128; g.W = (const uint8_t* const*)Wg; g.sorted = sorted; g.off = off; g.items = items;
    g.Y = nullptr; g.ldy = 0; g.N0 = N0g; g.N1 = N1g; g.K0 = K; g.K1 = K; g.Nmax = N0g > N1g ? N0g : N1g; g.topk = topk; g.gather = 1; g.parts = 2;
    g.Hq = (uint8_t*)Hq; g.Hs = Hs; g.ldq = ldq; g.sldq = sldq; g.limit = limit; g.bmaj = (db3 >> 1) & 1;
    d.A = (const uint8_t*)Hq; d.As = Hs; d.lda = ldq; d.sld = sldq; d.W = (const uint8_t* const*)Wd; d.sorted = sorted; d.off = off; d.items = items;
    d.Y = (uint16_t*)Y; d.ldy = ldy; d.N0 = Nd; d.N1 = Nd; d.K0 = K0d; d.K1 = K1d; d.Nmax = Nd; d.topk = topk; d.gather = 0; d.parts = 1;
    d.Hq = nullptr; d.Hs = nullptr; d.ldq = 0; d.sldq = 0; d.limit = limit; d.bmaj = (db3 >> 1) & 1;
    if ((N0g % 256) || (N1g % 256) || (Nd % 256) || nE > 512) return 2;
    const int cgg = (g.Nmax / 2 + 127) / 128, cgd = Nd / 256, ngu = cap * cgg, nd = cap * cgd;
    const unsigned grid = (unsigned)(M + 1 + ngu + nd);
    const int xc = (db3 >> 2) & 1;   // db3 | 4: device-scope activation loads, no acquire fence a block (XCOH)
    if (xc && (db3 & 1)) hipLaunchKernelGGL((mxf_chain_kernel<1, 1>), dim3(grid), dim3(256), 0, (hipStream_t)stream, g, d, (const uint16_t*)x, M, K, nE, 64, cap, cgg, cgd, ngu, nd, sync, epoch);
    else if (xc) hipLaunchKernelGGL((mxf_chain_kernel<0, 1>), dim3(grid), dim3(256), 0, (hipStream_t)stream, g, d, (const uint16_t*)x, M, K, nE, 64, cap, cgg, cgd, ngu, nd, sync, epoch);
    else if (db3 & 1) hipLaunchKernelGGL((mxf_chain_kernel<1, 0>), dim3(grid), dim3(256), 0, (hipStream_t)stream, g, d, (const uint16_t*)x, M, K, nE, 64, cap, cgg, cgd, ngu, nd, sync, epoch);
    else hipLaunchKernelGGL((mxf_chain_kernel<0, 0>), dim3(grid), dim3(256), 0, (hipStream_t)stream, g, d, (const uint16_t*)x, M, K, nE, 64, cap, cgg, cgd, ngu, nd, sync, epoch);
    return hipGetLastError() == hipSuccess ? 0 : 1;
}
// Round 2 bench: the served swiglu_clamped_quant_fp8 (gate_up [M][2n] bf16, row pitch gp -> q [M][qp] E4M3, s [M][sp]).
extern "C" int r4d_mxf_swq_ref(const void* gu, long gp, int M, int n, void* q, long qp, float* s, long sp, float limit, long stream) {
    const int nkb = (n + 127) / 128;
    const unsigned thr = (unsigned)(nkb < 8 ? nkb : 8) * 32u;
    hipLaunchKernelGGL(mxf_swq_ref_kernel, dim3((unsigned)M), dim3(thr), 0, (hipStream_t)stream, (const uint16_t*)gu, (uint16_t*)nullptr, (uint8_t*)q, s, gp,
                       0L, qp, sp, n, nkb, limit);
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
