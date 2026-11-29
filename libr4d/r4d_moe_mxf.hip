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
    // MXF ENGINE (mxfi-lib 26.11.): tab 1 = the engine's weight tables -- per parity class a device array of code-record pointers
    // (Wt) and one of d-plane pointers (Dt), expert e at entry e >> 1 of class e & 1 (moe_gemm_q's two tables); a null code entry =
    // the expert is skipped, its rows left as they are (lever XO's split issue). The d plane is its own weight (the release's E8M0
    // plane relaid in place, the same bytes), and the channel scale 2^(Wref - 127) is NOT stored as f32: Wref's 8 bits ride the d
    // bytes' unused low bits (the K loop reads d >> 3), see mxf_cs8. tab 0 = the bench's form (W[e], d plane + f32 cscale after the
    // records), unchanged.
    const void* const* Wt[2];
    const void* const* Dt[2];
    int tab;
};
// MXF ENGINE: the 8 channel scales of channels ch0 .. ch0 + 7 (ch0 a multiple of 8) from an engine d plane: Wref of channel
// c = 16 t + i (tile t, i = c & 15) is (d byte (t, bundle 0, lane i) & 7) | (d byte (t, 0, lane 16 + i) & 7) << 3 |
// (d byte (t, 1, lane i) & 3) << 6; cscale = 2^(Wref - 127) exactly as mxf_rowref writes it.
// The block computes its channels' scales once into LDS (`csl`, before the block's existing first barrier) and the epilogues read
// them there as the bench reads its f32 plane, so the registers stay the bench's.
__device__ __forceinline__ float mxf_cs1(const uint8_t* __restrict__ D, int kpb, int ch) {
    const uint8_t* b0 = D + (size_t)(ch >> 4) * (size_t)kpb * 32u;
    const int c = ch & 15;
    const unsigned rm = ((unsigned)b0[c] & 7u) | (((unsigned)b0[16 + c] & 7u) << 3) | (((unsigned)b0[32 + c] & 3u) << 6);
    return rm == 0 ? __uint_as_float(0x00400000u) : __uint_as_float(rm << 23);
}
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
template <int TT, int NW, int PF, int WPOL, int XPF, int MODE, int DB3, int EPI, int FUSE, int XL = 0, int XCOH = 0, int ENG = 0>
__device__ __forceinline__ void mxf_body(const MxfArgs& p, const uint2* __restrict__ tab, uint4* __restrict__ stg, uint16_t* __restrict__ hb,
                                         uint8_t* __restrict__ xs, int e, int r0, int rows, int base, int N, int K, const int (&tl)[NW], int lane,
                                         const uint8_t* Wsel, const uint8_t* Dsel, const float* __restrict__ csl, int cbase) {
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
    const uint8_t* We = mxf_up(Wsel);
    const __amdgpu_buffer_rsrc_t wr = mxf_rsrc(We);
    const unsigned tbytes = (unsigned)kpb * 512u, dplane = (unsigned)ntile * tbytes;
    const unsigned nq = (unsigned)(kpb + 9) / 10u;   // DB3: d dwords a lane a tile
    const unsigned dbytes = DB3 ? (unsigned)ntile * nq * 128u : (unsigned)ntile * (unsigned)kpb * 32u;
    // MXF ENGINE: the d plane's resource and base (the bench: the record buffer past the codes; the engine: its own weight at 0)
    // ENG (a template constant, so the bench instantiations keep their code): the d plane is the unit's second weight
    const uint8_t* Dd = ENG ? mxf_up(Dsel) : We;
    const __amdgpu_buffer_rsrc_t dr = mxf_rsrc(Dd);
    const unsigned dbase = ENG ? 0u : dplane;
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
                if constexpr (!DB3) dq[f][j] = __builtin_amdgcn_raw_buffer_load_b8(dr, vd, (int)(dbase + (wtile[j] * (unsigned)kpb + (unsigned)kb) * 32u), 0);
            }
        };
        auto ldd3 = [&](unsigned* dst, int q) {
#pragma unroll
            for (int j = 0; j < NW; ++j) dst[j] = __builtin_amdgcn_raw_buffer_load_b32(dr, 4u * (unsigned)lane, (int)(dbase + (wtile[j] * nq + (unsigned)q) * 128u), 0);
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
    // MXF ENGINE: 8 channel scales from the f32 plane (bench) or the engine d plane's low bits (the same values)
    // ENG: `ch0` is the channel's place in the block's LDS scale row (csl)
    auto cs8 = [&](int ch0, float (&c8)[8]) {
        const float* src = ENG ? csl : cs;
        const float4 ca = *(const float4*)(src + ch0), cb = *(const float4*)(src + ch0 + 4);
        c8[0] = ca.x; c8[1] = ca.y; c8[2] = ca.z; c8[3] = ca.w; c8[4] = cb.x; c8[5] = cb.y; c8[6] = cb.z; c8[7] = cb.w;
    };
    if constexpr (FUSE) {
        constexpr int NP = NW / 2;
        const float lim = p.limit;
#pragma unroll
        for (int j = 0; j < NP; ++j) {
            const int chg = 16 * tl[j] + 8 * h, chu = 16 * tl[j + NP] + 8 * h;
            float cg8[8], cu8[8];
            cs8(ENG ? chg - cbase : chg, cg8);
            cs8(ENG ? 128 + (chu - (N >> 1) - cbase) : chu, cu8);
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
            for (int j = 0; j < NW; ++j) cs8(16 * (t0 + j) + 8 * h, c8[j]);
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
        float c8[8];
        cs8(ENG ? ch0 - cbase : ch0, c8);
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
// lever XSP (DRAFTER round 284): the library's own staging plan, see mxf_xsp_copy below
constexpr int kXspMaxR = 4, kXspMaxS = 16, kXspTab = 256;   // ranges; slots; table entries a class (n_expert <= 512)
struct XspArgs {
    uint64_t lo[kXspMaxR], hi[kXspMaxR];
    uint8_t* ring; uint64_t sb;   // S slots of sb bytes (VRAM, the library's)
    void** stab;                  // this part's slot tables: [codes even | codes odd | d even | d odd] x kXspTab entries
    int32_t* plan;                // this part's plan: [0] n, [1 + s] expert, [1 + kXspMaxS + s] first item, [1 + 2 kXspMaxS + s] items
    uint32_t cb[2], db[2];        // a unit's code-record / d-plane bytes by class
    int nr, S, xb, ne, ipe;
};
__device__ __forceinline__ bool xsp_in(const XspArgs& x, uint64_t v) {
    bool r = false;
#pragma unroll
    for (int i = 0; i < kXspMaxR; ++i) r |= (i < x.nr) & (v >= x.lo[i]) & (v < x.hi[i]);
    return r;
}
__device__ __forceinline__ uint64_t xsp_al(uint64_t v) { return (v + 255) & ~(uint64_t)255; }
// expert e is a staging candidate (the same answer in every block of the call); w = its code entry
__device__ __forceinline__ bool xsp_cand_w(const XspArgs& x, int e, int cnt, uint64_t w) {
    if (e < 0 || e >= x.ne || cnt <= 0 || !w || !xsp_in(x, w)) return false;
    return xsp_al(x.cb[e & 1]) + x.db[e & 1] <= x.sb;
}
__device__ __forceinline__ bool xsp_cand(const MxfArgs& p, const XspArgs& x, int e) {
    if (e < 0 || e >= x.ne) return false;
    return xsp_cand_w(x, e, p.off[e + 1] - p.off[e], (uint64_t)((e & 1) ? p.Wt[1] : p.Wt[0])[e >> 1]);
}
__device__ __forceinline__ int xsp_bsum(int v, int* red) {   // a block-wide sum (wave32), every thread gets it
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    const int nw = ((int)blockDim.x + 31) >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    int s = 0;
    for (int i = 0; i < nw; ++i) s += red[i];
    __syncthreads();   // the scratch (launch A: the block's LUT words, filled right after) is free again
    return s;
}
// a GEMM block's question for its (block-uniform) expert e, a candidate: is e among the first S candidates in expert order?
__device__ __forceinline__ bool xsp_planned(const MxfArgs& p, const XspArgs& x, int e, int* red) {
    int c = 0;
    for (int u = (int)threadIdx.x; u < e; u += (int)blockDim.x) c += xsp_cand(p, x, u) ? 1 : 0;
    return xsp_bsum(c, red) < x.S;
}
// One block's work (item by, channel group bx); false when the block has nothing to do (block-uniform). Every thread of the
// block calls it (FUSE / XL take barriers).
// lever GW8 (DRAFTER round 279): RBI 1 = a per-item row bound -- bit 30 of an item's r0 word marks a 128-row item, else the item spans
// 64 rows; rows = min(bound, ne - r0). GW8 runs the TTMAX 8 body over the SERVED 64-row list (no bit set), so its rows are the served ones.
// XSPC 1 (lever XSP's launch A): after the block's own table load, an item of a PLANNED pooled expert returns (launch B runs it).
template <int TTMAX, int NW, int PF, int WPOL, int XPF, int MODE, int DB3, int EPI, int FUSE, int WAVES, int XL, int XCOH = 0, int ENG = 0, int RBI = 0, int XSPC = 0>
__device__ __forceinline__ bool mxf_gemm_block(const MxfArgs& p, int bx, int by, uint8_t* ldsall, uint2* tab, uint4* stgall, float* csl = nullptr,
                                               const XspArgs* xsp = nullptr) {
    static_assert(!XL || (WAVES == 4 && TTMAX == 4 && NW == 4), "XL: the 4 x 4 form, 64-row items");
    static_assert(TTMAX != 8 || NW == 4 || NW == 2, "the 128-row form runs 4 tiles a wave (two passes above 64 rows) or 2 (one pass)");
    static_assert(!FUSE || WAVES * NW == 16, "a fused block covers 16 tiles = 128 h channels");
    // FUSE h rows and the XL activation buffers share the LDS (h is written after the last chunk's barrier)
    uint16_t* const hball = (uint16_t*)ldsall;
    uint8_t* const xs = ldsall;
    if (by >= mxf_ldi(p.items)) return false;
    const int e = mxf_ldi(p.items + 2 + 2 * by), r0w = mxf_ldi(p.items + 3 + 2 * by);
    const int r0 = RBI ? (r0w & 0x3fffffff) : r0w;
    const int cls = e & 1, N = cls ? p.N1 : p.N0, K = cls ? p.K1 : p.K0;
    // MXF ENGINE: the expert's code records and d plane from the class tables; a null code entry skips the expert (block-uniform)
    // (ENG: the entries read into SGPRs at once, so the null test is a uniform branch and the pointers stay scalar, as the bench's p.W[e])
    const uint8_t* Wsel = ENG ? mxf_up((const uint8_t*)(cls ? p.Wt[1] : p.Wt[0])[e >> 1]) : p.W[e];
    const uint8_t* Dsel = ENG ? mxf_up((const uint8_t*)(cls ? p.Dt[1] : p.Dt[0])[e >> 1]) : nullptr;
    if (ENG && (!Wsel || !Dsel)) return false;
    if constexpr (XSPC) {   // block-uniform: e, Wsel and the offsets are the block's
        if (xsp_in(*xsp, (uint64_t)Wsel) && xsp_cand_w(*xsp, e, mxf_u(p.off[e + 1]) - mxf_u(p.off[e]), (uint64_t)Wsel) &&
            xsp_planned(p, *xsp, e, (int*)tab))
            return false;
    }
    if constexpr (FUSE) { if (bx * 256 >= N) return false; }   // whole block past this expert's h width
    else { if (bx * WAVES * NW * 16 >= N) return false; }
    const int base = mxf_u(p.off[e]), ne = mxf_u(p.off[e + 1]) - base;
    const int rows = min(RBI ? ((r0w >> 30) ? 128 : 64) : 16 * TTMAX, ne - r0);
    if (rows <= 0) return false;   // block-uniform
    if (threadIdx.x < 16) tab[threadIdx.x] = uint2{kMxfMag[threadIdx.x][0], kMxfMag[threadIdx.x][1]};
    // MXF ENGINE: this block's channel scales into LDS (FUSE: its 128 gate + 128 up channels; else its WAVES x NW tiles)
    const int cbase = FUSE ? 128 * bx : 16 * bx * WAVES * NW;
    if constexpr (ENG) {
        const int kpbe = K >> 6, ncl = FUSE ? 256 : 16 * WAVES * NW;
        for (int t = (int)threadIdx.x; t < ncl; t += 32 * WAVES) {
            const int ch = FUSE ? (t < 128 ? cbase + t : (N >> 1) + cbase + (t - 128)) : cbase + t;
            if (ch < N) {
                if constexpr (DB3) csl[t] = ((const float*)(Dsel + (size_t)(N >> 4) * (size_t)((kpbe + 9) / 10) * 128u))[ch];
                else csl[t] = mxf_cs1(Dsel, kpbe, ch);
            }
        }
    }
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
#define MXF_B(TTv, NWv, TLv) mxf_body<TTv, NWv, PF, WPOL, XPF, MODE, DB3, EPI, FUSE, XL, XCOH, ENG>(p, tab, stg, hb, xs, e, r0, rows, base, N, K, TLv, lane, Wsel, Dsel, csl, cbase)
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
template <int TTMAX, int NW, int PF, int WPOL, int XPF, int MODE, int DB3 = 0, int EPI = 0, int FUSE = 0, int WAVES = 4, int XL = 0, int ENG = 0>
__global__ __launch_bounds__(32 * WAVES) void mxf_gemm_kernel(MxfArgs p) {
    __shared__ uint2 tab[16];
    __shared__ uint4 stgall[EPI ? WAVES * 16 * 2 * NW : 1];
    __shared__ __attribute__((aligned(16))) uint8_t ldsall[mxf_lds_bytes<TTMAX, FUSE, XL>()];
    __shared__ __attribute__((aligned(16))) float csl[ENG ? 256 : 4];   // MXF ENGINE: the block's channel scales
    mxf_gemm_block<TTMAX, NW, PF, WPOL, XPF, MODE, DB3, EPI, FUSE, WAVES, XL, 0, ENG>(p, (int)blockIdx.x, (int)blockIdx.y, ldsall, tab, stgall, csl);
}

// lever GW8 (DRAFTER round 279, PREFILL ASK 01:52 / QUEUE P167 step 2; Xeon bench kit/r279, arm T8w64): the non-decode FUSED gate_up as
// 8 waves x (1 gate + 1 up tile) a block in the TTMAX 8 instance (256 VGPRs, 35,968 B LDS a block -> 3 blocks = 24 waves a WGP, half
// the served form's 6 blocks x 4 waves) over the SERVED 64-row work list (RBI with no bit set: rows = the served ones, so every
// item runs the served MXF_B(tt <= 4, ...) per-element sequence -> the same bytes, rule A). Fewer work items in flight a WGP read
// host-pooled units (in place over the link) faster: on the Xeon one card, ETP=1 rank 0 shapes, real L3 routing, a layer-chain
// -10 % at 3,009 rows with 30 % of the live experts pooled, -28 % when the pooled ones are the most-loaded; resident-only calls
// -2.4..-4.4 % up to 1,312 rows, +2..+3.5 % at 2,625-3,009, +7 / +14 % at 4,096 / 5,120. Launched only when R4D_MXF_GW8 > 0 and
// the call's rows (TR / top_k) <= R4D_MXF_GW8 (mxf_gemm_launch); unset = the served launch.
template <int DB3>
__global__ __launch_bounds__(256) void mxf_gemm_kernel_gw8(MxfArgs p) {
    __shared__ uint2 tab[16];
    __shared__ uint4 stgall[1];
    __shared__ __attribute__((aligned(16))) uint8_t ldsall[mxf_lds_bytes<8, 1, 0>()];
    __shared__ __attribute__((aligned(16))) float csl[256];
    mxf_gemm_block<8, 2, 2, 0, 0, 0, DB3, 0, 1, 8, 0, 0, 1, 1>(p, (int)blockIdx.x, (int)blockIdx.y, ldsall, tab, stgall, csl);
}

// lever XOD (DRAFTER round 280; FINDINGS DRAFTER NOTE 03:38 / READ 03:49): lever XO's in-layer staging WITHOUT its host serve thread
// and SDMA. Host loads queued beyond the link's need stall every concurrent VRAM read on the card (Xeon: the resident MXF chain x2.4 /
// x6.2 beside 256 / 512 KiB in flight; the pair x1.5 / x3.6), and the served kernels read a pooled unit in place with far more in
// flight; XO's SDMA copies are the costliest concurrent reader and its host thread lands half of them late. Under XOD the served
// launches carry XB copy blocks in FRONT of their GEMM blocks (block rows 0 .. XB - 1, column block 0; the GEMM blocks run the same
// mxf_gemm_block instance with their item row shifted by XB = the same bytes, rule A): the first FUSED launch after XO's plan
// (xo_begin) for a plan number copies the plan's gate_up jobs [0, nrec), the first DOWN launch its down jobs [nrec, n), 64-KiB chunks
// round robin, DEPTH 4 uint4 a thread (<= 16 KiB a 256-thread block in flight), and the launch's last copy block writes the jobs' done
// words (= the plan number, what XO's splits read as 'landed') and the part's claim word, so the later launches of the same plan (the
// pooled gate_up / down) copy nothing. Bound by the core per card (r4d_mxf_xod_bind: XO's mailbox, its planned-unit count and done
// words); on with R4D_MXF_XOD=XB (1..32) and a bound card, else the served launches. Bench (drafter/kit/r280, XP form): routed
// layer-chain -26.6 / -31.1 % at 64 rows 2 / 4 pooled on the Xeon, -3.6 / -26.7 % on a pair card, -9..-25 % at 1,312 rows.
struct XodJob { uint64_t src, dst, bytes, tag; };               // = rad::XpJob (core/runtime/xprefetch.h)
struct XodBox { XodJob jobs[16]; int32_t n; uint32_t seq; };     // = rad::XpBox (kXpSlotsMax 16)
struct XodArgs { const XodBox* box; const int32_t* nrec; uint32_t* done; uint32_t* cf; int part; int xb; };   // cf: claim[2], fin[2]
__device__ __forceinline__ void mxf_xod_copy(const XodArgs& x, int r) {
    __shared__ uint64_t s_src[16], s_dst[16], s_len[16];
    __shared__ uint32_t s_seq;
    __shared__ int s_lo, s_hi, s_go;
    // the plan number first (one host read) against the part's claim (device): a launch with nothing new to copy leaves at once
    if (threadIdx.x == 0) {
        const uint32_t seq = __hip_atomic_load(&x.box->seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        s_seq = seq; s_go = __hip_atomic_load(&x.cf[x.part], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != seq;
        if (s_go) {
            const int nj = __hip_atomic_load(&x.box->n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const int nr = __hip_atomic_load(x.nrec, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            int lo = x.part ? nr : 0, hi = x.part ? nj : nr;
            lo = lo < 0 ? 0 : lo > 16 ? 16 : lo; hi = hi < lo ? lo : hi > 16 ? 16 : hi;
            s_lo = lo; s_hi = hi; s_go = hi > lo;
        }
    }
    __syncthreads();
    if (!s_go) return;
    if ((int)threadIdx.x >= s_lo && (int)threadIdx.x < s_hi) {   // a thread a job: the job words in one round trip
        const int j = (int)threadIdx.x;
        const uint64_t tg = __hip_atomic_load(&x.box->jobs[j].tag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        s_src[j] = __hip_atomic_load(&x.box->jobs[j].src, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        s_dst[j] = __hip_atomic_load(&x.box->jobs[j].dst, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        s_len[j] = tg == (uint64_t)s_seq ? __hip_atomic_load(&x.box->jobs[j].bytes, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) : 0;
    }
    __syncthreads();
    const uint32_t bd = blockDim.x;
    int c = 0;
    for (int j = s_lo; j < s_hi; ++j) {
        const uint64_t len = s_len[j];
        for (uint64_t o = 0; o < len; o += 65536, ++c) {
            if (c % x.xb != r) continue;
            const uint64_t nb = len - o < 65536 ? len - o : 65536;
            const uint4* __restrict__ ps = (const uint4*)(uintptr_t)(s_src[j] + o);
            uint4* __restrict__ q = (uint4*)(uintptr_t)(s_dst[j] + o);
            const uint32_t n16 = (uint32_t)(nb / 16);
            uint32_t i = threadIdx.x;
            for (; i + 3 * bd < n16; i += 4 * bd) {
                const uint4 v0 = ps[i], v1 = ps[i + bd], v2 = ps[i + 2 * bd], v3 = ps[i + 3 * bd];
                q[i] = v0; q[i + bd] = v1; q[i + 2 * bd] = v2; q[i + 3 * bd] = v3;
            }
            for (; i < n16; i += bd) q[i] = ps[i];
            const uint32_t tb = (uint32_t)(nb & 15u);
            if (threadIdx.x < tb) ((uint8_t*)q)[(size_t)n16 * 16 + threadIdx.x] = ((const uint8_t*)ps)[(size_t)n16 * 16 + threadIdx.x];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const uint32_t k = atomicAdd(&x.cf[2 + x.part], 1u);
        if (k + 1 == (uint32_t)x.xb) {   // the launch's last copy block: every chunk of the part has landed
            __threadfence_system();
            for (int j = s_lo; j < s_hi; ++j)
                if (s_len[j]) __hip_atomic_store(&x.done[j], s_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&x.cf[2 + x.part], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&x.cf[x.part], s_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}
template <int TTMAX, int NW, int PF, int WPOL, int XPF, int MODE, int DB3 = 0, int EPI = 0, int FUSE = 0, int WAVES = 4, int XL = 0, int ENG = 0>
__global__ __launch_bounds__(32 * WAVES) void mxf_gemm_kernel_xod(MxfArgs p, XodArgs x) {
    __shared__ uint2 tab[16];
    __shared__ uint4 stgall[EPI ? WAVES * 16 * 2 * NW : 1];
    __shared__ __attribute__((aligned(16))) uint8_t ldsall[mxf_lds_bytes<TTMAX, FUSE, XL>()];
    __shared__ __attribute__((aligned(16))) float csl[ENG ? 256 : 4];
    if ((int)blockIdx.y < x.xb) { if (blockIdx.x == 0) mxf_xod_copy(x, (int)blockIdx.y); return; }
    mxf_gemm_block<TTMAX, NW, PF, WPOL, XPF, MODE, DB3, EPI, FUSE, WAVES, XL, 0, ENG>(p, (int)blockIdx.x, (int)blockIdx.y - x.xb, ldsall, tab, stgall, csl);
}
template <int DB3>
__global__ __launch_bounds__(256) void mxf_gemm_kernel_gw8_xod(MxfArgs p, XodArgs x) {   // lever GW8's instance + XOD's copy blocks
    __shared__ uint2 tab[16];
    __shared__ uint4 stgall[1];
    __shared__ __attribute__((aligned(16))) uint8_t ldsall[mxf_lds_bytes<8, 1, 0>()];
    __shared__ __attribute__((aligned(16))) float csl[256];
    if ((int)blockIdx.y < x.xb) { if (blockIdx.x == 0) mxf_xod_copy(x, (int)blockIdx.y); return; }
    mxf_gemm_block<8, 2, 2, 0, 0, 0, DB3, 0, 1, 8, 0, 0, 1, 1>(p, (int)blockIdx.x, (int)blockIdx.y - x.xb, ldsall, tab, stgall, csl);
}

// lever XSP (DRAFTER round 284, after mx193-xod): XOD's in-launch staging PLANNED BY THE LIBRARY ITSELF, without lever XO (no
// xo_begin / split kernels, no table rewrites, no tape host step, no serve thread, no SDMA). The core binds a card once with its
// pinned host pools' ranges (r4d_mxf_xsp_bind: the same lo / hi / stride xp_open gets); the library owns a VRAM ring of S slots.
// With R4D_MXF_XSP=S on a bound card, an MXF call of >= R4D_MXF_XSP_ROWS tokens issues TWO launches instead of one:
//   A = the served launch with XB copy blocks in front (block rows 0 .. XB - 1, column 0) -- the plan = the first S CANDIDATES in
//       expert order (routed rows, a code entry inside a pooled range, codes + d plane fit a slot), computed identically by every
//       block that needs it from the call's own tables and offsets (the tables are patched in stream order, wtab.h, so they are
//       constant during a launch); the copy blocks stage each planned unit's code records (and its d plane when that is pooled)
//       into its slot, 64-KiB chunks round robin, 4 uint4 a thread in flight (XOD's loop); copy block 0 writes this part's slot
//       tables (null except the planned experts) and the plan (experts, first item, items). A GEMM block of a PLANNED expert
//       returns at once; every other item runs the served block (resident, or pooled beyond S read in place, as today).
//   B = the same kernel instance over the planned experts' items only (grid S x items-an-expert), reading the slot tables.
// Every item is computed exactly once, by the served mxf_gemm_block instance, on the same bytes (rule A); the down's rows and h
// rows are per (token, slot), so no sum changes order. Unset / unbound / below the row gate = the served launch.
// (XspArgs and the plan helpers sit above mxf_gemm_block: launch A asks its question inside the served block, after the block's own
// table load)
// the copy blocks: the plan (the first S candidates in expert order, a thread a contiguous run of experts + an exclusive scan),
// the chunks of this block (round robin over XB), and from copy block 0 the slot tables + the plan for launch B
__device__ __forceinline__ void mxf_xsp_copy(const MxfArgs& p, const XspArgs& x, int r) {
    __shared__ int s_sel[kXspMaxS], s_i0[kXspMaxS], s_ni[kXspMaxS], s_red[8];
    __shared__ int s_ns;
    const int bd = (int)blockDim.x, per = (x.ne + bd - 1) / bd, u0 = (int)threadIdx.x * per, lane = (int)threadIdx.x & 31, w = (int)threadIdx.x >> 5;
    int c = 0;
    for (int k = 0; k < per; ++k) c += xsp_cand(p, x, u0 + k) ? 1 : 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up(inc, o, 32); if (lane >= o) inc += t; }
    if (threadIdx.x < kXspMaxS) { s_i0[threadIdx.x] = 0x7fffffff; s_ni[threadIdx.x] = 0; }
    __syncthreads();
    if (lane == 31) s_red[w] = inc;
    __syncthreads();
    int wo = 0, tot = 0;
    for (int i = 0; i < (bd >> 5); ++i) { if (i < w) wo += s_red[i]; tot += s_red[i]; }
    int pos = wo + inc - c;
    for (int k = 0; k < per && pos < x.S; ++k)
        if (xsp_cand(p, x, u0 + k)) s_sel[pos++] = u0 + k;
    if (threadIdx.x == 0) s_ns = tot < x.S ? tot : x.S;
    __syncthreads();
    const int ns = s_ns;
    if (ns == 0) {
        if (r == 0 && threadIdx.x == 0) __hip_atomic_store(&x.plan[0], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }
    const uint32_t ubd = (uint32_t)bd;
    int ch = 0;
    for (int s = 0; s < ns; ++s) {
        const int e = s_sel[s], cls = e & 1;
        const uint8_t* wq = (const uint8_t*)(cls ? p.Wt[1] : p.Wt[0])[e >> 1];
        const uint8_t* dq = (const uint8_t*)(cls ? p.Dt[1] : p.Dt[0])[e >> 1];
        uint8_t* dst = x.ring + (uint64_t)s * x.sb;
        for (int j = 0; j < 2; ++j) {
            if (j && (!dq || !xsp_in(x, (uint64_t)dq))) continue;   // a resident d plane is read where it is
            const uint8_t* src = j ? dq : wq;
            uint8_t* qd = j ? dst + xsp_al(x.cb[cls]) : dst;
            const uint64_t len = j ? x.db[cls] : x.cb[cls];
            for (uint64_t o = 0; o < len; o += 65536, ++ch) {
                if (ch % x.xb != r) continue;
                const uint64_t nb = len - o < 65536 ? len - o : 65536;
                const uint4* __restrict__ ps = (const uint4*)(src + o);
                uint4* __restrict__ q = (uint4*)(qd + o);
                const uint32_t n16 = (uint32_t)(nb / 16);
                uint32_t i = threadIdx.x;
                for (; i + 3 * ubd < n16; i += 4 * ubd) {
                    const uint4 v0 = ps[i], v1 = ps[i + ubd], v2 = ps[i + 2 * ubd], v3 = ps[i + 3 * ubd];
                    q[i] = v0; q[i + ubd] = v1; q[i + 2 * ubd] = v2; q[i + 3 * ubd] = v3;
                }
                for (; i < n16; i += ubd) q[i] = ps[i];
                const uint32_t tb = (uint32_t)(nb & 15u);
                if (threadIdx.x < tb) ((uint8_t*)q)[(size_t)n16 * 16 + threadIdx.x] = ((const uint8_t*)ps)[(size_t)n16 * 16 + threadIdx.x];
            }
        }
    }
    if (r != 0) return;
    // copy block 0: the slot tables (null except the planned experts) and launch B's plan
    for (int e = (int)threadIdx.x; e < x.ne; e += bd) {
        int s = -1;
        for (int k = 0; k < ns; ++k) s = s_sel[k] == e ? k : s;
        const int cls = e & 1;
        void* cw = nullptr; void* cd = nullptr;
        if (s >= 0) {
            uint8_t* dst = x.ring + (uint64_t)s * x.sb;
            void* dq = (void*)(cls ? p.Dt[1] : p.Dt[0])[e >> 1];
            cw = dst;
            cd = (dq && xsp_in(x, (uint64_t)dq)) ? (void*)(dst + xsp_al(x.cb[cls])) : dq;
        }
        x.stab[cls * kXspTab + (e >> 1)] = cw;
        x.stab[(2 + cls) * kXspTab + (e >> 1)] = cd;
    }
    const int ni = __hip_atomic_load(p.items, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    for (int i = (int)threadIdx.x; i < ni; i += bd) {
        const int e = __hip_atomic_load(p.items + 2 + 2 * i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        int s = -1;
        for (int k = 0; k < ns; ++k) s = s_sel[k] == e ? k : s;
        if (s >= 0) { atomicMin(&s_i0[s], i); atomicAdd(&s_ni[s], 1); }
    }
    __syncthreads();
    if (threadIdx.x < (unsigned)ns) {
        x.plan[1 + threadIdx.x] = s_sel[threadIdx.x];
        x.plan[1 + kXspMaxS + threadIdx.x] = s_i0[threadIdx.x];
        x.plan[1 + 2 * kXspMaxS + threadIdx.x] = s_ni[threadIdx.x];
    }
    if (threadIdx.x == 0) x.plan[0] = ns;
}
// launch A: XB copy blocks, then the served blocks minus the planned experts' items
template <int TTMAX, int NW, int PF, int WPOL, int XPF, int MODE, int DB3 = 0, int EPI = 0, int FUSE = 0, int WAVES = 4, int XL = 0, int ENG = 0>
__global__ __launch_bounds__(32 * WAVES) void mxf_gemm_kernel_xsp(MxfArgs p, XspArgs x) {
    __shared__ uint2 tab[16];
    __shared__ uint4 stgall[EPI ? WAVES * 16 * 2 * NW : 1];
    __shared__ __attribute__((aligned(16))) uint8_t ldsall[mxf_lds_bytes<TTMAX, FUSE, XL>()];
    __shared__ __attribute__((aligned(16))) float csl[ENG ? 256 : 4];
    if ((int)blockIdx.y < x.xb) { if (blockIdx.x == 0) mxf_xsp_copy(p, x, (int)blockIdx.y); return; }
    mxf_gemm_block<TTMAX, NW, PF, WPOL, XPF, MODE, DB3, EPI, FUSE, WAVES, XL, 0, ENG, 0, 1>(p, (int)blockIdx.x, (int)blockIdx.y - x.xb, ldsall, tab, stgall,
                                                                                    csl, &x);   // a planned expert's items return (launch B)
}
// launch B: the planned experts' items (block row y = slot y / ipe, its (y % ipe)-th item); p's tables = the slot tables
template <int TTMAX, int NW, int PF, int WPOL, int XPF, int MODE, int DB3 = 0, int EPI = 0, int FUSE = 0, int WAVES = 4, int XL = 0, int ENG = 0>
__global__ __launch_bounds__(32 * WAVES) void mxf_gemm_kernel_xspb(MxfArgs p, XspArgs x) {
    __shared__ uint2 tab[16];
    __shared__ uint4 stgall[EPI ? WAVES * 16 * 2 * NW : 1];
    __shared__ __attribute__((aligned(16))) uint8_t ldsall[mxf_lds_bytes<TTMAX, FUSE, XL>()];
    __shared__ __attribute__((aligned(16))) float csl[ENG ? 256 : 4];
    const int s = (int)blockIdx.y / x.ipe, j = (int)blockIdx.y % x.ipe;
    if (s >= mxf_ldi(x.plan)) return;
    if (j >= mxf_ldi(x.plan + 1 + 2 * kXspMaxS + s)) return;
    mxf_gemm_block<TTMAX, NW, PF, WPOL, XPF, MODE, DB3, EPI, FUSE, WAVES, XL, 0, ENG>(p, (int)blockIdx.x, mxf_ldi(x.plan + 1 + kXspMaxS + s) + j, ldsall, tab, stgall, csl);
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
// MXF ENGINE: the row pitches as arguments (the engine's planes may be wider than K); the bench passes K, K, nkb (dense, as before)
__device__ __forceinline__ void mxf_quant_row(const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s, uint32_t K,
                                              uint32_t nkb, uint32_t row, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld) {
    constexpr uint32_t kWave = 32, kWaves = 8, kGroup = 128;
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
                                                     int cap, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld) {
    __shared__ int sc[256];
    if ((int)blockIdx.x == M) mxf_items_block(off, nE, RB, items, cap, sc);
    else mxf_quant_row(x, q, s, K, nkb, blockIdx.x, x_ld, q_ld, s_ld);
}

#ifdef R4D_MXF_BENCH   // MXF ENGINE: the bench-only kernels and entry points (ktb builds with -DR4D_MXF_BENCH)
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
        else mxf_quant_row(x, (uint8_t*)g.A, (float*)g.As, (uint32_t)K, (uint32_t)(K / 128), (uint32_t)b, (uint32_t)K, (uint32_t)K, (uint32_t)(K / 128));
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

#endif  // R4D_MXF_BENCH
}  // namespace

#ifdef R4D_MXF_BENCH   // MXF ENGINE: the bench entry points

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
    p.tab = 0; p.Wt[0] = p.Wt[1] = p.Dt[0] = p.Dt[1] = nullptr;   // MXF ENGINE: the bench's form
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
                       (uint32_t)((K + 127) / 128), M, off, nE, RB, items, cap, (uint32_t)K, (uint32_t)K, (uint32_t)((K + 127) / 128));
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
    g.tab = d.tab = 0; g.Wt[0] = g.Wt[1] = g.Dt[0] = g.Dt[1] = d.Wt[0] = d.Wt[1] = d.Dt[0] = d.Dt[1] = nullptr;   // MXF ENGINE: the bench's form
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
#endif  // R4D_MXF_BENCH

// =====================================================================================================================================
// MXF ENGINE (mxfi-lib, MXF integration 26.11.2026): MXF2's release-bytes form as three libr4d ops for deepseek41's trunk experts
// (RADIANCE_DS41_MXF=1, rad_block_moe_fp8.h Config::expert_mxf):
//   moe_mxf_quant_items  x bf16 [M, K] + expert_offset -> q E4M3 [M, K], s f32 [M, K / 128] (r4d_quant_act_fp8's body), items
//   moe_mxf_gate_up      gate_up with the SwiGLU + quant epilogue fused: -> the down's E4M3 h [M top_k, F] + (row, 128) scales
//                        (the served swiglu_clamped_quant's bytes); no bf16 gate_up plane
//   moe_mxf_down         the down projection -> y bf16 [M top_k, N] in sorted order (moe_gather reads it as today)
// Height rule = MXF2's (ktb round-2 rule, build-r2 sec. 4): routed rows <= 2 x experts (768 at ETP's 384, 128 tokens): fused gate_up on
// 8 waves (1 gate + 1 up tile a wave, nontemporal weights, activations one bundle ahead) + down 4 x 2 (nontemporal); above: fused gate_up
// 4 x 4 (4 waves, temporal) + down 4 x 4; 64-row work items at every height. The one-launch decode chain (<= 192 routed rows) is not
// here (its epoch is a host argument a replayed graph would repeat).
// Weights: the release's planes relaid ONCE at load by the loader's relayout pool (layout / relayout hooks below; the byte count of
// each plane is unchanged, so every unit keeps its size): codes [N, K/2] -> 512-byte fragment records (bundle-major unless
// R4D_MXF_BMAJ=0), E8M0 [N, K/32] -> the 8-bit d plane [N/16][K/64][32 lanes] of 8 d | Wref bits (mxf_cs8). A row whose E8M0 span
// exceeds 8 (past the decode table's exact range) is REFUSED at load, naming the weight; nothing is clamped.
// =====================================================================================================================================
#include "r4d_args.h"
#include "r4d_enc.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

namespace {
int mxf_bmaj_env() {
    static const int v = [] {
        const char* e = std::getenv("R4D_MXF_BMAJ");
        return e && e[0] == '0' && !e[1] ? 0 : 1;
    }();
    return v;
}
// R4D_MXF_D3=1: the 3-bit d plane (MXF2 proper, kernel team mxgdBCXM's records): the unit's second weight holds the 3-bit plane
// [N/16][ceil(K/640)][32] u32 + the f32 channel scales 2^(Wref - 127) [N] + zero padding to the release's E8M0 byte count (rows of
// span > 7 refused). R4D_MXF_D3=2 (MXF night item 1, the COMPACT unit): the same plane + scales and NO padding -- the stored weight is
// u8 [N, 8 ceil(K/640) + 4] (N K / 32 -> 8.5 % / 12 % of it at K 5120 / 640), so every unit is smaller (gate_up 1280 x 5120 + down
// 5120 x 640: 5,222,400 -> 5,063,680 B, -3.04 %; the odd class 4,177,920 -> 4,063,232 B, -2.75 %); the core sizes slots, pools and
// copies from the layout's bytes. The kernel reads the same bytes in both. 0 / unset: the 8-bit plane with Wref in its low bits.
// R4D_MXF_PAD4K (default 1; D3K fix 27.11.): at R4D_MXF_D3=2 the d weight's stored size rounds up to 4 KiB (zero bytes after the
// plane + scales), so every weight of an expert unit starts on 4 KiB and the unit's byte count equals its slot stride -- the two
// properties every release-bytes unit (D3=1 / d8 / a8) has and START 66's even class did not (5,063,680 B in 5,066,752 B slots,
// its down weights at non-4 KiB offsets). The stride, the placement and the capacity stay START 66's; the kernel reads the same
// bytes. 0 = START 66's layout (the negative control).
int mxf_pad4k_env() {
    static const int v = [] { const char* e = std::getenv("R4D_MXF_PAD4K"); return e && e[0] == '0' && !e[1] ? 0 : 1; }();
    return v;
}
long long mxf_d3k_bytes(long long N, long long K) {
    const long long b = N * (8 * ((K / 64 + 9) / 10) + 4);
    return mxf_pad4k_env() ? (b + 4095) & ~4095LL : b;
}
int mxf_d3_env() {
    static const int v = [] {
        const char* e = std::getenv("R4D_MXF_D3");
        return e && (e[0] == '1' || e[0] == '2') && !e[1] ? e[0] - '0' : 0;   // 2 = the compact unit (MXF night item 1)
    }();
    return v;
}
int mxf_cap(long ne, long TR) { return (int)((ne < TR ? ne : TR) + (TR + 63) / 64); }   // r4d_mxf_items_cap at RB 64
// lever GW8: R4D_MXF_GW8=R (> 0) -> a non-decode fused gate_up call of <= R rows (TR / top_k) launches mxf_gemm_kernel_gw8; unset / 0 = off
int mxf_gw8_env() {
    static const int v = [] {
        const char* e = std::getenv("R4D_MXF_GW8");
        const int n = e ? std::atoi(e) : 0;
        if (n > 0) std::fprintf(stderr, "radiance: libr4d: lever GW8: the non-decode MXF gate_up of <= %d rows runs as 8 waves x 2 tiles "
                                        "in the TTMAX 8 instance over the served work list (R4D_MXF_GW8=%d; same bytes)\n", n, n);
        return n > 0 ? n : 0;
    }();
    return v;
}
// lever XOD: R4D_MXF_XOD=XB (1..32) copy blocks a launch on a card the core bound (r4d_mxf_xod_bind); unset / 0 = off
int mxf_xod_env() {
    static const int v = [] {
        const char* e = std::getenv("R4D_MXF_XOD");
        int n = e ? std::atoi(e) : 0;
        n = n < 0 ? 0 : n > 32 ? 32 : n;
        if (n > 0) std::fprintf(stderr, "radiance: libr4d: lever XOD: a card bound by the core stages XO's planned pooled units with %d copy "
                                        "blocks in front of its MXF launches (R4D_MXF_XOD=%d; same bytes)\n", n, n);
        return n;
    }();
    return v;
}
// lever XSP: R4D_MXF_XSP=S (1..16) slots on a card the core bound (r4d_mxf_xsp_bind); R4D_MXF_XSP_XB copy blocks (1..32, default 8);
// R4D_MXF_XSP_ROWS the fewest tokens (TR / top_k) a call takes it at (default 33); unset / 0 = off
int mxf_xsp_env() {
    static const int v = [] {
        const char* e = std::getenv("R4D_MXF_XSP");
        int n = e ? std::atoi(e) : 0;
        return n < 0 ? 0 : n > kXspMaxS ? kXspMaxS : n;
    }();
    return v;
}
int mxf_xsp_xb_env() {
    static const int v = [] {
        const char* e = std::getenv("R4D_MXF_XSP_XB");
        int n = e && *e ? std::atoi(e) : 8;
        return n < 1 ? 1 : n > 32 ? 32 : n;
    }();
    return v;
}
int mxf_xsp_rows_env() {
    static const int v = [] {
        const char* e = std::getenv("R4D_MXF_XSP_ROWS");
        int n = e && *e ? std::atoi(e) : 33;
        return n < 1 ? 1 : n;
    }();
    return v;
}
struct XspBind { uint64_t lo[kXspMaxR], hi[kXspMaxR]; int nr; uint8_t* ring; uint64_t sb; void** stab; int32_t* plan; int S; int on; };
XspBind g_xsp_bind[64];
std::atomic<int> g_xsp_fn4{1};   // fn4 ds41_wmk's + 80000 bit clear (r4d_ds41_ggml.hip): 1 = XSP where bound (the start value), 0 = served
const XspBind* mxf_xsp_bound() {
    if (mxf_xsp_env() <= 0 || !g_xsp_fn4.load(std::memory_order_relaxed)) return nullptr;
    int d = -1;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 64 || !g_xsp_bind[d].on) return nullptr;
    return &g_xsp_bind[d];
}
struct XodBind { const XodBox* box; const int32_t* nrec; uint32_t* done; uint32_t* cf; int on; };
XodBind g_xod_bind[64];
const XodBind* mxf_xod_bound() {
    if (mxf_xod_env() <= 0) return nullptr;
    int d = -1;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 64 || !g_xod_bind[d].on) return nullptr;
    return &g_xod_bind[d];
}
// A weight table operand (RAD_WTAB): a device array of entry pointers (stride[0] 0), each entry [n, k] of `dtype` (or u8 for d).
bool mxf_tab(const RadTensor* t, bool d, long entries, long n, long k) {
    if (!t || !t->data || t->rank != 3 || t->stride[0] != 0 || t->shape[0] < entries || t->shape[1] != n) return false;
    if (d) return ((t->dtype == RAD_E8M0 || t->dtype == RAD_U8) && t->shape[2] == k / 32) ||
                  (t->dtype == RAD_U8 && t->shape[2] == 8 * ((k / 64 + 9) / 10) + 4);   // the compact unit (R4D_MXF_D3=2)
    return t->dtype == RAD_FP4E2M1 && t->shape[2] == k;
}
// The relayout's geometry: operands 2 / 3 (even class) at N / K, 6 / 7 (odd class) at N_odd / K_odd (moe_gemm_q's two tables).
int mxf_lay_geom(const RadParam* p, int n_p, int operand, long long* N, long long* K, bool* d) {
    if (operand != 2 && operand != 3 && operand != 6 && operand != 7) return RAD_E_UNSUPPORTED;
    long long n = rad_param_geti(p, n_p, "N", 0), k = rad_param_geti(p, n_p, "K", 0);
    if (operand >= 6) { n = rad_param_geti(p, n_p, "N_odd", n); k = rad_param_geti(p, n_p, "K_odd", k); }
    if (n <= 0 || k <= 0 || n % 16 || k % 128) return RAD_E_SHAPE;
    *N = n; *K = k; *d = operand == 3 || operand == 7;
    return RAD_OK;
}
void mxf_fill(RadLayout* o, const char* tag, uint32_t dt, long long r, long long c, long long bytes) {
    std::memset(o, 0, sizeof(*o));
    o->tag = tag; o->dtype = dt; o->rank = 2; o->shape[0] = r; o->shape[1] = c; o->align = 256; o->bytes = bytes;
}
}  // namespace
// lever XOD: the core binds the CURRENT card (call it on the rank's thread, its device current; `device` = that HIP ordinal or -1)
// to lever XO's mailbox (rad::XpBox, device-visible), its planned-unit count (int32, device) and its done words (uint32 [16],
// device-visible), once at XO's init. Returns RAD_OK; the launches take the copy form only with R4D_MXF_XOD > 0 as well.
extern "C" int r4d_mxf_xod_bind(int device, const void* box, const int32_t* nrec, uint32_t* done) {
    int d = -1;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 64) return RAD_E_DEVICE;
    if ((device >= 0 && device != d) || !box || !nrec || !done) return RAD_E_INVAL;
    uint32_t* cf = g_xod_bind[d].cf;
    if (!cf && hipMalloc((void**)&cf, 16) != hipSuccess) return RAD_E_DEVICE;
    const uint32_t init[4] = { 0xffffffffu, 0xffffffffu, 0u, 0u };   // claim[2] (no plan number yet), fin[2]
    if (hipMemcpy(cf, init, 16, hipMemcpyHostToDevice) != hipSuccess) return RAD_E_DEVICE;
    g_xod_bind[d] = XodBind{ (const XodBox*)box, nrec, done, cf, 1 };
    std::fprintf(stderr, "radiance: libr4d: lever XOD: card %d bound to XO's mailbox %p (planned %p, done %p)%s\n", d, box, (const void*)nrec,
                 (void*)done, mxf_xod_env() > 0 ? "" : "; R4D_MXF_XOD unset: the served launches");
    return RAD_OK;
}
// lever XSP: a card is bound once with its pinned host pools (the device addresses [lo, hi) the card reads them at) and a slot size;
// with R4D_MXF_XSP=S > 0 the library allocates S slots + its slot tables and plans in VRAM; unset = nothing allocated, the served
// launches. Two ways in: (1) the core's existing bringup hook rad_host_pool_ranges (fn4_switch.cpp host_pools: every loaded object
// that exports rad_fn4_switch -- libr4d does -- gets each rank's pool ranges once, its card current; lever XR's call) with the slot
// size R4D_MXF_XSP_SLOT_KIB (default 3328 KiB: the w640 ETP unit's gate_up part = 1280 x 5120 E2M1 codes 3.125 MiB + its compact
// d plane 85 KiB = 3.21 MiB fits; its down part 1.62 MiB); a call whose unit part does not fit a slot reads it in place as today
// (said once on stderr); (2) r4d_mxf_xsp_bind with the pools' unit strides (the one-card bench).
static int xsp_bind_cur(const uint64_t* lo, const uint64_t* hi, int n, uint64_t sb, const char* how) {
    int d = -1;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 64) return RAD_E_DEVICE;
    if (!lo || !hi || n < 1 || sb == 0) return RAD_E_INVAL;
    const int S = mxf_xsp_env();
    if (S <= 0) return RAD_OK;
    XspBind b;
    std::memset(&b, 0, sizeof b);
    for (int i = 0; i < n && b.nr < kXspMaxR; ++i) {
        if (hi[i] <= lo[i]) continue;
        b.lo[b.nr] = lo[i]; b.hi[b.nr] = hi[i]; ++b.nr;
    }
    if (b.nr == 0) return RAD_E_INVAL;
    sb = (sb + 4095) & ~(uint64_t)4095;
    XspBind& o = g_xsp_bind[d];
    if (o.ring && (o.sb != sb || o.S != S)) { (void)hipFree(o.ring); o.ring = nullptr; }
    b.ring = o.ring; b.stab = o.stab; b.plan = o.plan;
    if (!b.ring && hipMalloc((void**)&b.ring, (size_t)S * sb) != hipSuccess) return RAD_E_DEVICE;
    if (!b.stab && hipMalloc((void**)&b.stab, 2 * 4 * kXspTab * sizeof(void*)) != hipSuccess) return RAD_E_DEVICE;
    if (!b.plan && hipMalloc((void**)&b.plan, 2 * 64 * sizeof(int32_t)) != hipSuccess) return RAD_E_DEVICE;
    if (hipMemset(b.stab, 0, 2 * 4 * kXspTab * sizeof(void*)) != hipSuccess || hipMemset(b.plan, 0, 2 * 64 * sizeof(int32_t)) != hipSuccess)
        return RAD_E_DEVICE;
    b.sb = sb; b.S = S; b.on = 1;
    o = b;
    std::fprintf(stderr, "radiance: libr4d: lever XSP: card %d (%s) stages the first %d pooled live units of an MXF call of >= %d tokens "
                         "itself (%d copy blocks, %d host range(s), slots %d x %.2f MiB = %.1f MiB VRAM; same bytes)\n",
                 d, how, S, mxf_xsp_rows_env(), mxf_xsp_xb_env(), b.nr, S, (double)sb / 1048576.0, (double)S * (double)sb / 1048576.0);
    return RAD_OK;
}
extern "C" int r4d_mxf_xsp_bind(int device, const uint64_t* lo, const uint64_t* hi, const uint64_t* stride, int n) {
    int d = -1;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 64) return RAD_E_DEVICE;
    if ((device >= 0 && device != d) || !stride || n < 1) return RAD_E_INVAL;
    uint64_t sb = 0;
    for (int i = 0; i < n; ++i) sb = std::max<uint64_t>(sb, stride[i]);
    return xsp_bind_cur(lo, hi, n, sb, "bound by r4d_mxf_xsp_bind");
}
// the core's bringup hook (core/runtime/fn4_switch.cpp host_pools), once a rank with its card current; >= 0 = taken.
// dev1129 XPF round 2: R4D_MXF_XSP unset = NOT taken (-1), so the core's 'host pools ... named to the kernel plugins on N of M
// ranks' line counts what the base lib (no hook) counts: unset = the base word for word, its log lines included.
extern "C" int rad_host_pool_ranges(int rank, int n, const unsigned long long* lo, const unsigned long long* hi) {
    (void)rank;
    if (mxf_xsp_env() <= 0) return -1;
    static const uint64_t sb = [] {
        const char* e = std::getenv("R4D_MXF_XSP_SLOT_KIB");
        const long v = e && *e ? std::atol(e) : 3328;
        return (uint64_t)(v < 64 ? 64 : v) << 10;
    }();
    uint64_t l[kXspMaxR] = {}, h[kXspMaxR] = {};
    const int m = n < 0 ? 0 : n > kXspMaxR ? kXspMaxR : n;
    for (int i = 0; i < m; ++i) { l[i] = (uint64_t)lo[i]; h[i] = (uint64_t)hi[i]; }
    const int rc = xsp_bind_cur(l, h, m, sb, "the core's host-pool hook");
    if (rc != RAD_OK) std::fprintf(stderr, "radiance: libr4d: lever XSP: the card refused (%d): the served launches\n", rc);
    return rc == RAD_OK ? 0 : -1;
}
// fn4 ds41_wmk's + 80000 bit (r4d_ds41_ggml.hip; set = off): the engine re-records its passes after a switch (the epoch is in the pass key), so a new value takes effect at the
// next recorded pass; read on the host at launch only
extern "C" void r4d_mxf_xsp_fn4(int on) {
    const int was = g_xsp_fn4.exchange(on ? 1 : 0);
    if (was != (on ? 1 : 0))
        std::fprintf(stderr, "radiance: libr4d: lever XSP: fn4 ds41_wmk %s + 80000 (%s)\n", on ? "without" : "with", on ? "the library stages where bound" : "the served launches");
}
extern "C" int r4d_mxf_xsp_fn4_get(void) { return mxf_xsp_env() > 0 ? g_xsp_fn4.load(std::memory_order_relaxed) : 0; }
// the one-card bench's arm switch (current card): 0 = the served launches, 1 = XSP again (after a bind)
extern "C" int r4d_mxf_xsp_set(int on) {
    int d = -1;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 64 || !g_xsp_bind[d].ring) return RAD_E_DEVICE;
    g_xsp_bind[d].on = on ? 1 : 0;
    return RAD_OK;
}
// the one-card bench: fill the current card's slots with `byte` on `stream` (a planned item is right only if its copy landed)
extern "C" int r4d_mxf_xsp_poison(int byte, long stream) {
    int d = -1;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 64 || !g_xsp_bind[d].ring) return RAD_E_DEVICE;
    return hipMemsetAsync(g_xsp_bind[d].ring, byte, (size_t)g_xsp_bind[d].S * g_xsp_bind[d].sb, (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r4d_rad_layout_moe_mxf(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                                      const RadTensor* pl, int n, RadLayout* out) {
    long long N = 0, K = 0; bool d = false;
    const int rc = mxf_lay_geom(p, n_p, operand, &N, &K, &d);
    if (rc != RAD_OK) return rc;
    if (!r4d_enc::affine(enc, RAD_FP4E2M1, RAD_E8M0, 1, 32)) return RAD_E_DTYPE;
    if (!out || !pl || !sel || !r4d_enc::selects(enc, sel, n, d ? "scale" : "codes") || !r4d_enc::dims(pl[0], N, d ? K / 32 : K))
        return RAD_E_SHAPE;
    if (d && mxf_d3_env() == 2) mxf_fill(out, mxf_pad4k_env() ? "r4d.mxf2.d3k4" : "r4d.mxf2.d3k", RAD_U8, N, 8 * ((K / 64 + 9) / 10) + 4, mxf_d3k_bytes(N, K));
    else if (d) mxf_fill(out, mxf_d3_env() ? "r4d.mxf2.d3cs" : "r4d.mxf2.d8w", RAD_E8M0, N, K / 32, N * K / 32);
    else mxf_fill(out, mxf_bmaj_env() ? "r4d.mxf2.rec.bm" : "r4d.mxf2.rec.tm", RAD_FP4E2M1, N, K, N * K / 2);
    return RAD_OK;
}

// Host relayout: the canonical plane (this rank's slice, dense) -> the stored form, byte for byte what r4d_mxf_pack writes on the
// card (codes: mxf_pack_kernel's records; d: 8 * clamp(Wref - E8M0)) plus Wref's bits in the d bytes' low bits.
extern "C" int r4d_mxf_relayout_host(const uint8_t* src, long long N, long long K, int d, int bmaj, uint8_t* dst, long long* bad_row,
                                     int* bad_span) {
    if (d == 3 || d == 4) {   // the 3-bit d plane + f32 channel scales (+ zero padding to the release's N K / 32 bytes at 3; none at 4)
        const long long kpb = K >> 6, nt = N >> 4, nq = (kpb + 9) / 10, G = K / 32;
        std::memset(dst, 0, (size_t)(d == 4 ? N * (8 * nq + 4) : N * G));
        uint32_t* dw = (uint32_t*)dst;
        float* cs = (float*)(dst + nt * nq * 128);
        for (long long n = 0; n < N; ++n) {
            int mx = 0;
            for (long long g = 0; g < G; ++g) mx = src[n * G + g] > mx ? src[n * G + g] : mx;
            const uint32_t bits = mx == 0 ? 0x00400000u : (uint32_t)mx << 23;
            std::memcpy(&cs[n], &bits, 4);
            const long long t = n >> 4;
            const int c = (int)(n & 15);
            for (long long b = 0; b < kpb; ++b)
                for (int h = 0; h < 2; ++h) {
                    const int dd = mx - (int)src[n * G + 2 * b + h];
                    if (dd > 7) {
                        if (bad_row && *bad_row < 0) { *bad_row = n; *bad_span = dd; }
                        return RAD_E_DTYPE;
                    }
                    dw[(t * nq + b / 10) * 32 + 16 * h + c] |= (uint32_t)(dd & 7) << (3 * (b % 10));
                }
        }
        return RAD_OK;
    }
    const long long kpb = K >> 6, nt = N >> 4;
    if (!d) {
        for (long long t = 0; t < nt; ++t)
            for (long long b = 0; b < kpb; ++b) {
                const long long rec = bmaj ? b * nt + t : t * kpb + b;
                uint8_t* o = dst + rec * 512;
                for (int l = 0; l < 32; ++l) {
                    const long long nrow = 16 * t + (l & 15);
                    const int h = l >> 4;
                    const uint8_t* row = src + nrow * (K / 2);
                    for (int s = 0; s < 4; ++s) {
                        const long long k0 = 64 * b + 32 * h + 8 * s;
                        uint32_t v;
                        std::memcpy(&v, row + k0 / 2, 4);
                        uint32_t w = 0;
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t lo = (v >> (4 * i)) & 15u, hi = (v >> (4 * (i + 4))) & 15u;
                            w |= (lo | (hi << 4)) << (8 * i);
                        }
                        std::memcpy(o + 16 * l + 4 * s, &w, 4);
                    }
                }
            }
        return RAD_OK;
    }
    const long long G = K / 32;
    for (long long t = 0; t < nt; ++t) {
        int wref[16];
        for (int c = 0; c < 16; ++c) {
            const uint8_t* e = src + (16 * t + c) * G;
            int mx = 0;
            for (long long g = 0; g < G; ++g) mx = e[g] > mx ? e[g] : mx;
            wref[c] = mx;
        }
        for (long long b = 0; b < kpb; ++b)
            for (int l = 0; l < 32; ++l) {
                const int c = l & 15, h = l >> 4;
                const int dd = wref[c] - (int)src[(16 * t + c) * G + 2 * b + h];
                if (dd > 8) {   // past the table's exact range: refuse (never clamp)
                    if (bad_row && *bad_row < 0) { *bad_row = 16 * t + c; *bad_span = dd; }
                    return RAD_E_DTYPE;
                }
                unsigned lowb = 0;
                if (b == 0 && h == 0) lowb = (unsigned)wref[c] & 7u;
                else if (b == 0 && h == 1) lowb = ((unsigned)wref[c] >> 3) & 7u;
                else if (b == 1 && h == 0) lowb = ((unsigned)wref[c] >> 6) & 3u;
                dst[(t * kpb + b) * 32 + l] = (uint8_t)(8 * (dd < 0 ? 0 : dd)) | (uint8_t)lowb;
            }
    }
    return RAD_OK;
}

extern "C" int r4d_rad_relayout_moe_mxf(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                                        const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    static std::atomic<int> said{0};
    if (!said.exchange(1))
        std::fprintf(stderr, "radiance: libr4d: lever MXF: the routed experts are relaid at load: %s code records + %s (R4D_MXF_D3=%d, "
                             "R4D_MXF_BMAJ=%d); a row of E8M0 span > %d stops the load\n", mxf_bmaj_env() ? "bundle-major" : "tile-major",
                     mxf_d3_env() == 2 ? (mxf_pad4k_env() ? "the 3-bit d plane + f32 channel scales, COMPACT units (smaller than the release's), "
                                                            "each weight on 4 KiB, unit bytes = slot stride (R4D_MXF_PAD4K=1)"
                                                          : "the 3-bit d plane + f32 channel scales, COMPACT units (smaller than the release's), "
                                                            "unpadded (R4D_MXF_PAD4K=0: START 66's layout)")
                     : mxf_d3_env() ? "the 3-bit d plane + f32 channel scales inside the release's byte count"
                                    : "the 8-bit d plane with the row's max exponent in its low bits (the release's byte count)",
                     mxf_d3_env(), mxf_bmaj_env(), mxf_d3_env() ? 7 : 8);
    RadLayout L;
    const int rc = r4d_rad_layout_moe_mxf(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data || !dst) return RAD_E_SHAPE;
    long long N = 0, K = 0; bool d = false;
    mxf_lay_geom(p, n_p, operand, &N, &K, &d);
    long long bad_row = -1; int span = 0;
    if (d && mxf_d3_env() == 2) std::memset(dst, 0, (size_t)dst_bytes);   // the 4 KiB pad after the plane + scales: zeros
    const int st = r4d_mxf_relayout_host((const uint8_t*)pl[0].data, N, K, d ? (mxf_d3_env() == 2 ? 4 : mxf_d3_env() ? 3 : 1) : 0, mxf_bmaj_env(), (uint8_t*)dst, &bad_row, &span);
    if (st != RAD_OK)
        std::fprintf(stderr, "radiance: libr4d: moe_mxf: an expert's E8M0 row %lld (of %lld, K %lld) spans %d > %d below its max, past the MXF "
                             "d plane's exact range: refused (serve this model without RADIANCE_DS41_MXF%s)\n", bad_row, N, K, span,
                     mxf_d3_env() ? 7 : 8, mxf_d3_env() ? ", or with R4D_MXF_D3=0" : "");
    return st;
}

extern "C" int r4d_rad_unrelayout_moe_mxf(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                                          const void* src, int64_t src_bytes, const RadTensor* pl, int n) {
    RadLayout L;
    const int rc = r4d_rad_layout_moe_mxf(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data || !src) return RAD_E_SHAPE;
    long long N = 0, K = 0; bool d = false;
    mxf_lay_geom(p, n_p, operand, &N, &K, &d);
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* o = (uint8_t*)pl[0].data;
    const long long kpb = K >> 6, nt = N >> 4;
    if (!d) {
        const int bmaj = mxf_bmaj_env();
        for (long long t = 0; t < nt; ++t)
            for (long long b = 0; b < kpb; ++b) {
                const uint8_t* r = s + (bmaj ? b * nt + t : t * kpb + b) * 512;
                for (int l = 0; l < 32; ++l)
                    for (int sx = 0; sx < 4; ++sx) {
                        uint32_t w;
                        std::memcpy(&w, r + 16 * l + 4 * sx, 4);
                        uint32_t v = 0;
                        for (int i = 0; i < 4; ++i) v |= (((w >> (8 * i)) & 15u) << (4 * i)) | (((w >> (8 * i + 4)) & 15u) << (4 * (i + 4)));
                        std::memcpy(o + (16 * t + (l & 15)) * (K / 2) + (64 * b + 32 * (l >> 4) + 8 * sx) / 2, &v, 4);
                    }
            }
        return RAD_OK;
    }
    const long long G = K / 32;
    if (mxf_d3_env()) {
        const long long nq = (kpb + 9) / 10;
        const uint32_t* dw = (const uint32_t*)s;
        const float* cs = (const float*)(s + nt * nq * 128);
        for (long long n = 0; n < N; ++n) {
            uint32_t bits;
            std::memcpy(&bits, &cs[n], 4);
            const int wref = bits == 0x00400000u ? 0 : (int)(bits >> 23);
            for (long long b = 0; b < kpb; ++b)
                for (int h = 0; h < 2; ++h)
                    o[n * G + 2 * b + h] = (uint8_t)(wref - (int)((dw[((n >> 4) * nq + b / 10) * 32 + 16 * h + (n & 15)] >> (3 * (b % 10))) & 7u));
        }
        return RAD_OK;
    }
    for (long long t = 0; t < nt; ++t)
        for (int c = 0; c < 16; ++c) {
            const uint8_t* b0 = s + t * kpb * 32;
            const int wref = (b0[c] & 7) | ((b0[16 + c] & 7) << 3) | ((b0[32 + c] & 3) << 6);
            for (long long b = 0; b < kpb; ++b)
                for (int h = 0; h < 2; ++h) o[(16 * t + c) * G + 2 * b + h] = (uint8_t)(wref - (s[(t * kpb + b) * 32 + 16 * h + c] >> 3));
        }
    return RAD_OK;
}

// ---- the launches
extern "C" int r4d_rad_moe_mxf_quant_items(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *x = rad_arg_in(a, 0), *off = rad_arg_in(a, 1), *q = rad_arg_in(a, 2), *s = rad_arg_in(a, 3), *it = rad_arg_in(a, 4);
    if (!x || !off || !q || !s || !it) return RAD_E_INVAL;
    const long K = r4d_geti_or(a, "n", 0), ne = r4d_geti_or(a, "n_expert", 0), top = r4d_geti_or(a, "top_k", 0);
    if (K <= 0 || K % 128 || ne < 2 || ne > 512 || top < 1) return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || s->dtype != RAD_F32 || off->dtype != RAD_I32 || it->dtype != RAD_I32) return RAD_E_DTYPE;
    const long M = (long)x->shape[0];
    if (M < 1 || x->rank != 2 || x->shape[1] != K || x->stride[1] != 1 || q->rank != 2 || q->shape[0] < M || q->shape[1] != K ||
        q->stride[1] != 1 || s->rank != 2 || s->shape[0] < M || s->shape[1] != K / 128 || s->stride[1] != 1 || off->rank != 1 ||
        off->shape[0] < ne + 1 || it->rank != 1)
        return RAD_E_SHAPE;
    const int cap = mxf_cap(ne, M * top);
    if (it->shape[0] < 2 + 2 * (long)cap) return RAD_E_SHAPE;
    hipLaunchKernelGGL(mxf_qi_kernel, dim3((unsigned)M + 1), dim3(256), 0, (hipStream_t)stream, (const uint16_t*)x->data, (uint8_t*)q->data,
                       (float*)s->data, (uint32_t)K, (uint32_t)(K / 128), (int)M, (const int*)off->data, (int)ne, 64, (int*)it->data, cap,
                       (uint32_t)x->stride[0], (uint32_t)q->stride[0], (uint32_t)s->stride[0]);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

namespace {
// The engine's four kernels (MXF2's height rule); the d plane's form by R4D_MXF_D3.
template <int D3>
void mxf_launch4x(const MxfArgs& p, const XodArgs& x, int fuse, bool dec, long Nmax, int cap, hipStream_t s, bool gw8) {   // lever XOD
    const unsigned cy = (unsigned)(cap + x.xb);
    if (fuse) {
        const unsigned cg = (unsigned)((Nmax / 2 + 127) / 128);
        if (gw8 && !dec) hipLaunchKernelGGL((mxf_gemm_kernel_gw8_xod<D3>), dim3(cg, cy), dim3(256), 0, s, p, x);
        else if (dec) hipLaunchKernelGGL((mxf_gemm_kernel_xod<4, 2, 2, 1, 1, 0, D3, 0, 1, 8, 0, 1>), dim3(cg, cy), dim3(256), 0, s, p, x);
        else hipLaunchKernelGGL((mxf_gemm_kernel_xod<4, 4, 2, 0, 0, 0, D3, 0, 1, 4, 0, 1>), dim3(cg, cy), dim3(128), 0, s, p, x);
    } else {
        if (dec) hipLaunchKernelGGL((mxf_gemm_kernel_xod<4, 2, 2, 1, 1, 0, D3, 0, 0, 4, 0, 1>), dim3((unsigned)((Nmax / 16 + 7) / 8), cy), dim3(128), 0, s, p, x);
        else hipLaunchKernelGGL((mxf_gemm_kernel_xod<4, 4, 2, 0, 0, 0, D3, 0, 0, 4, 0, 1>), dim3((unsigned)((Nmax / 16 + 15) / 16), cy), dim3(128), 0, s, p, x);
    }
}
template <int D3>
void mxf_launch4t(const MxfArgs& p, int fuse, bool dec, long Nmax, int cap, hipStream_t s, bool gw8 = false) {
    if (fuse) {
        const unsigned cg = (unsigned)((Nmax / 2 + 127) / 128);
        if (gw8 && !dec) hipLaunchKernelGGL((mxf_gemm_kernel_gw8<D3>), dim3(cg, (unsigned)cap), dim3(256), 0, s, p);   // lever GW8
        else if (dec) hipLaunchKernelGGL((mxf_gemm_kernel<4, 2, 2, 1, 1, 0, D3, 0, 1, 8, 0, 1>), dim3(cg, (unsigned)cap), dim3(256), 0, s, p);
        else hipLaunchKernelGGL((mxf_gemm_kernel<4, 4, 2, 0, 0, 0, D3, 0, 1, 4, 0, 1>), dim3(cg, (unsigned)cap), dim3(128), 0, s, p);
    } else {
        if (dec) hipLaunchKernelGGL((mxf_gemm_kernel<4, 2, 2, 1, 1, 0, D3, 0, 0, 4, 0, 1>), dim3((unsigned)((Nmax / 16 + 7) / 8), (unsigned)cap), dim3(128), 0, s, p);
        else hipLaunchKernelGGL((mxf_gemm_kernel<4, 4, 2, 0, 0, 0, D3, 0, 0, 4, 0, 1>), dim3((unsigned)((Nmax / 16 + 15) / 16), (unsigned)cap), dim3(128), 0, s, p);
    }
}
// lever XSP: launch A (copy blocks + the served blocks minus the planned items) then launch B (the planned items from the slots)
template <int D3>
void mxf_launch4s(const MxfArgs& p, const MxfArgs& pb, const XspArgs& x, int fuse, bool dec, long Nmax, int cap, hipStream_t s) {
    const unsigned cy = (unsigned)(cap + x.xb), by = (unsigned)(x.S * x.ipe);
    if (fuse) {
        const unsigned cg = (unsigned)((Nmax / 2 + 127) / 128);
        if (dec) {
            hipLaunchKernelGGL((mxf_gemm_kernel_xsp<4, 2, 2, 1, 1, 0, D3, 0, 1, 8, 0, 1>), dim3(cg, cy), dim3(256), 0, s, p, x);
            hipLaunchKernelGGL((mxf_gemm_kernel_xspb<4, 2, 2, 1, 1, 0, D3, 0, 1, 8, 0, 1>), dim3(cg, by), dim3(256), 0, s, pb, x);
        } else {
            hipLaunchKernelGGL((mxf_gemm_kernel_xsp<4, 4, 2, 0, 0, 0, D3, 0, 1, 4, 0, 1>), dim3(cg, cy), dim3(128), 0, s, p, x);
            hipLaunchKernelGGL((mxf_gemm_kernel_xspb<4, 4, 2, 0, 0, 0, D3, 0, 1, 4, 0, 1>), dim3(cg, by), dim3(128), 0, s, pb, x);
        }
    } else {
        if (dec) {
            const unsigned gx = (unsigned)((Nmax / 16 + 7) / 8);
            hipLaunchKernelGGL((mxf_gemm_kernel_xsp<4, 2, 2, 1, 1, 0, D3, 0, 0, 4, 0, 1>), dim3(gx, cy), dim3(128), 0, s, p, x);
            hipLaunchKernelGGL((mxf_gemm_kernel_xspb<4, 2, 2, 1, 1, 0, D3, 0, 0, 4, 0, 1>), dim3(gx, by), dim3(128), 0, s, pb, x);
        } else {
            const unsigned gx = (unsigned)((Nmax / 16 + 15) / 16);
            hipLaunchKernelGGL((mxf_gemm_kernel_xsp<4, 4, 2, 0, 0, 0, D3, 0, 0, 4, 0, 1>), dim3(gx, cy), dim3(128), 0, s, p, x);
            hipLaunchKernelGGL((mxf_gemm_kernel_xspb<4, 4, 2, 0, 0, 0, D3, 0, 0, 4, 0, 1>), dim3(gx, by), dim3(128), 0, s, pb, x);
        }
    }
}
// rows = the call's TR / top_k (lever GW8's bound; 0 = not given: GW8 not taken); ne = n_expert (lever XSP; 0 = not given)
void mxf_launch4(const MxfArgs& p, int fuse, bool dec, long Nmax, int cap, hipStream_t s, long rows = 0, long ne = 0) {
    const bool gw8 = fuse && !dec && rows > 0 && mxf_gw8_env() > 0 && rows <= (long)mxf_gw8_env();   // lever GW8
    if (const XspBind* b = mxf_xsp_bound()) {   // lever XSP: the library's own plan, two launches (no XO)
        if (!gw8 && p.tab == 1 && ne >= 2 && ne <= 2 * kXspTab && rows >= (long)mxf_xsp_rows_env()) {
            XspArgs x;
            std::memset(&x, 0, sizeof x);
            for (int i = 0; i < kXspMaxR; ++i) { x.lo[i] = b->lo[i]; x.hi[i] = b->hi[i]; }
            x.nr = b->nr; x.ring = b->ring; x.sb = b->sb; x.S = b->S; x.xb = mxf_xsp_xb_env(); x.ne = (int)ne;
            x.ipe = (int)((rows + 63) / 64);
            const int part = fuse ? 0 : 1;
            x.stab = b->stab + (size_t)part * 4 * kXspTab; x.plan = b->plan + (size_t)part * 64;
            for (int c = 0; c < 2; ++c) {
                const long N = c ? p.N1 : p.N0, K = c ? p.K1 : p.K0;
                x.cb[c] = (uint32_t)(N * K / 2);
                x.db[c] = (uint32_t)(mxf_d3_env() ? N * (8 * ((K / 64 + 9) / 10) + 4) : N * (K / 32));
            }
            {   // said once a process: a part that fits no slot is read in place (the served path for its items)
                static std::atomic<int> said{0};
                for (int c = 0; c < 2; ++c)
                    if (((uint64_t)x.cb[c] + 255) / 256 * 256 + x.db[c] > x.sb && !said.exchange(1))
                        std::fprintf(stderr, "radiance: libr4d: lever XSP: a %s part of class %d is %.2f MiB > the slot's %.2f MiB: its pooled units "
                                             "are read in place (raise R4D_MXF_XSP_SLOT_KIB)\n", fuse ? "gate_up" : "down", c,
                                     (double)(((uint64_t)x.cb[c] + 255) / 256 * 256 + x.db[c]) / 1048576.0, (double)x.sb / 1048576.0);
            }
            MxfArgs pb = p;
            pb.Wt[0] = (const void* const*)x.stab; pb.Wt[1] = (const void* const*)(x.stab + kXspTab);
            pb.Dt[0] = (const void* const*)(x.stab + 2 * kXspTab); pb.Dt[1] = (const void* const*)(x.stab + 3 * kXspTab);
            if (mxf_d3_env()) mxf_launch4s<1>(p, pb, x, fuse, dec, Nmax, cap, s); else mxf_launch4s<0>(p, pb, x, fuse, dec, Nmax, cap, s);
            return;
        }
    }
    if (const XodBind* b = mxf_xod_bound()) {   // lever XOD: the same launch with the bound card's copy blocks in front
        const XodArgs x{ b->box, b->nrec, b->done, b->cf, fuse ? 0 : 1, mxf_xod_env() };
        if (mxf_d3_env()) mxf_launch4x<1>(p, x, fuse, dec, Nmax, cap, s, gw8); else mxf_launch4x<0>(p, x, fuse, dec, Nmax, cap, s, gw8);
        return;
    }
    if (mxf_d3_env()) mxf_launch4t<1>(p, fuse, dec, Nmax, cap, s, gw8);
    else mxf_launch4t<0>(p, fuse, dec, Nmax, cap, s, gw8);
}
// gate_up (fuse 1) and down (fuse 0): operands a, a_scale, w, w_scale, sorted_tok, expert_offset, w_odd, w_odd_scale, items, then
// (gate_up) hq, hs or (down) y.
int mxf_gemm_launch(const RadArgs* a, RadStream stream, int fuse) {
    if (!a || a->n_t < (fuse ? 11 : 10)) return RAD_E_INVAL;
    const RadTensor *aq = rad_arg_in(a, 0), *as = rad_arg_in(a, 1), *sorted = rad_arg_in(a, 4), *off = rad_arg_in(a, 5),
                    *it = rad_arg_in(a, 8);
    const RadTensor* w[2] = { rad_arg_in(a, 2), rad_arg_in(a, 6) };
    const RadTensor* d[2] = { rad_arg_in(a, 3), rad_arg_in(a, 7) };
    const RadTensor* hq = fuse ? rad_arg_in(a, 9) : nullptr;
    const RadTensor* hs = fuse ? rad_arg_in(a, 10) : nullptr;
    const RadTensor* y = fuse ? nullptr : rad_arg_in(a, 9);
    if (!aq || !as || !sorted || !off || !it || (fuse ? (!hq || !hs) : !y)) return RAD_E_INVAL;
    const long n0 = r4d_geti_or(a, "N", 0), k0 = r4d_geti_or(a, "K", 0);
    const long nn[2] = { n0, r4d_geti_or(a, "N_odd", n0) }, kk[2] = { k0, r4d_geti_or(a, "K_odd", k0) };
    const long ne = r4d_geti_or(a, "n_expert", 0), top = r4d_geti_or(a, "top_k", 0);
    if (ne < 2 || ne > 512 || top < 1 || top > ne) return RAD_E_SHAPE;
    for (int q = 0; q < 2; ++q) {
        if (nn[q] < 16 || nn[q] % 16 || kk[q] < 128 || kk[q] % 128) return RAD_E_SHAPE;
        if (fuse && (nn[q] % 256 || kk[q] != k0)) return RAD_E_SHAPE;
        if (!mxf_tab(w[q], false, (ne + 1 - q) / 2, nn[q], kk[q]) || !mxf_tab(d[q], true, (ne + 1 - q) / 2, nn[q], kk[q])) return RAD_E_SHAPE;
    }
    const long Nmax = std::max(nn[0], nn[1]), Kmax = std::max(kk[0], kk[1]);
    if (aq->dtype != RAD_F8E4M3 || as->dtype != RAD_F32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 || it->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (aq->rank != 2 || aq->shape[1] < Kmax || aq->stride[1] != 1 || as->rank != 2 || as->shape[1] < Kmax / 128 || as->stride[1] != 1 ||
        sorted->rank != 1 || off->rank != 1 || off->shape[0] < ne + 1 || it->rank != 1)
        return RAD_E_SHAPE;
    long TR = 0;
    MxfArgs p;
    std::memset(&p, 0, sizeof p);
    if (fuse) {
        if (hq->dtype != RAD_F8E4M3 || hs->dtype != RAD_F32) return RAD_E_DTYPE;
        TR = (long)hq->shape[0];
        if (hq->rank != 2 || hq->shape[1] < Nmax / 2 || hq->stride[1] != 1 || hs->rank != 2 || hs->shape[0] < TR ||
            hs->shape[1] < (Nmax / 2 + 127) / 128 || hs->stride[1] != 1)
            return RAD_E_SHAPE;
        p.Hq = (uint8_t*)hq->data; p.Hs = (float*)hs->data; p.ldq = (long)hq->stride[0]; p.sldq = (int)hs->stride[0];
        p.limit = (float)r4d_getf(a, "limit", 0.0);
        if (!(p.limit > 0.0f)) return RAD_E_SHAPE;
        if (aq->shape[0] < (TR + top - 1) / top) return RAD_E_SHAPE;
    } else {
        if (y->dtype != RAD_BF16) return RAD_E_DTYPE;
        TR = (long)y->shape[0];
        if (y->rank != 2 || y->shape[1] != Nmax || y->stride[1] != 1 || aq->shape[0] < TR || as->shape[0] < TR) return RAD_E_SHAPE;
        p.Y = (uint16_t*)y->data; p.ldy = (long)y->stride[0];
    }
    if (TR < 1 || TR % top || sorted->shape[0] < TR) return RAD_E_SHAPE;
    const int cap = mxf_cap(ne, TR);
    if (it->shape[0] < 2 + 2 * (long)cap) return RAD_E_SHAPE;
    p.A = (const uint8_t*)aq->data; p.As = (const float*)as->data; p.lda = (long)aq->stride[0]; p.sld = (int)as->stride[0];
    p.W = nullptr;
    p.sorted = (const int*)sorted->data; p.off = (const int*)off->data; p.items = (const int*)it->data;
    p.N0 = (int)nn[0]; p.N1 = (int)nn[1]; p.K0 = (int)kk[0]; p.K1 = (int)kk[1]; p.Nmax = (int)Nmax; p.topk = (int)top;
    p.gather = fuse ? 1 : 0; p.parts = fuse ? 2 : 1;
    p.bmaj = mxf_bmaj_env();
    p.tab = 1;
    for (int q = 0; q < 2; ++q) { p.Wt[q] = (const void* const*)w[q]->data; p.Dt[q] = (const void* const*)d[q]->data; }
    const bool dec = TR <= 2 * ne;   // MXF2's rule: the decode forms up to 2 routed rows an expert
    hipStream_t s = (hipStream_t)stream;
    mxf_launch4(p, fuse, dec, Nmax, cap, s, TR / top, ne);   // the d plane's form by R4D_MXF_D3 (the relayout reads the same env); TR / top = GW8's / XSP's rows
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
}  // namespace
extern "C" int r4d_rad_moe_mxf_gate_up(const RadArgs* a, RadStream stream) { return mxf_gemm_launch(a, stream, 1); }
extern "C" int r4d_rad_moe_mxf_down(const RadArgs* a, RadStream stream) { return mxf_gemm_launch(a, stream, 0); }

// Raw-pointer entry for the one-card harness (ktb's engine arm): the same launch as the ops above, tables as device pointer arrays.
extern "C" int r4d_mxf_eng_gemm(const void* A, const float* As, long lda, int sld, const void* const* W0, const void* const* W1,
                                const void* const* D0, const void* const* D1, const int* sorted, const int* off, const int* items, int TR,
                                int ne, int topk, void* Y, long ldy, int N0, int N1, int K0, int K1, int fuse, void* Hq, float* Hs, long ldq,
                                int sldq, float limit, long stream) {
    MxfArgs p;
    std::memset(&p, 0, sizeof p);
    p.A = (const uint8_t*)A; p.As = As; p.lda = lda; p.sld = sld; p.sorted = sorted; p.off = off; p.items = items;
    p.Y = (uint16_t*)Y; p.ldy = ldy; p.N0 = N0; p.N1 = N1; p.K0 = K0; p.K1 = K1; p.Nmax = N0 > N1 ? N0 : N1; p.topk = topk;
    p.gather = fuse ? 1 : 0; p.parts = fuse ? 2 : 1; p.Hq = (uint8_t*)Hq; p.Hs = Hs; p.ldq = ldq; p.sldq = sldq; p.limit = limit;
    p.bmaj = mxf_bmaj_env(); p.tab = 1; p.Wt[0] = W0; p.Wt[1] = W1; p.Dt[0] = D0; p.Dt[1] = D1;
    const int cap = mxf_cap(ne, TR);
    const bool dec = TR <= 2 * ne;
    hipStream_t s = (hipStream_t)stream;
    const long Nmax = p.Nmax;
    mxf_launch4(p, fuse, dec, Nmax, cap, s, topk > 0 ? TR / topk : 0, ne);   // + lever GW8's / XSP's rules (the one-card harness takes the same)
    return hipGetLastError() == hipSuccess ? 0 : 1;
}
extern "C" int r4d_mxf_eng_quant_items(const void* x, void* q, float* s, int M, int K, const int* off, int nE, int topk, int* items, long stream) {
    hipLaunchKernelGGL(mxf_qi_kernel, dim3((unsigned)M + 1), dim3(256), 0, (hipStream_t)stream, (const uint16_t*)x, (uint8_t*)q, s, (uint32_t)K,
                       (uint32_t)(K / 128), M, off, nE, 64, items, mxf_cap(nE, (long)M * topk), (uint32_t)K, (uint32_t)K, (uint32_t)(K / 128));
    return hipGetLastError() == hipSuccess ? 0 : 1;
}

// ---- shape hooks (operand extents at the band's bound; the weight tables as moe_gemm_mxfp4's)
namespace {
RadOpdDesc mxf_opd(uint32_t dt, int64_t d0, int64_t d1 = 0, int64_t d2 = 0) {
    RadOpdDesc o{};
    o.dtype = dt; o.fill = RAD_FILL_NORMAL; o.idx_const = -1;
    const int64_t e[3] = { d0, d1, d2 };
    for (int i = 0; i < 3 && e[i] != 0; ++i) o.shape[o.rank++] = e[i];
    return o;
}
RadOpdDesc mxf_idx(int64_t d0, int64_t idx_max) {
    RadOpdDesc o = mxf_opd((uint32_t)RAD_I32, d0);
    o.fill = RAD_FILL_INDEX; o.idx_max = idx_max; o.idx_const = -1;
    return o;
}
int mxf_pick_opd(RadOpdDesc* out, int operand, const RadOpdDesc* l, int n) {
    if (!out) return RAD_E_INVAL;
    for (int i = 0; i < n; ++i)
        for (uint32_t k = 0; k < l[i].rank; ++k)
            if (l[i].shape[k] <= 0) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= n) return RAD_E_SHAPE;
    *out = l[operand];
    return RAD_OK;
}
}  // namespace
extern "C" int r4d_shape_moe_mxf_quant_items(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = rad_param_geti(p, n_p, "M", 0), K = rad_param_geti(p, n_p, "n", 0);
    const int64_t ne = rad_param_geti(p, n_p, "n_expert", 0), top = rad_param_geti(p, n_p, "top_k", 0);
    const RadOpdDesc l[] = { mxf_opd((uint32_t)RAD_BF16, M, K), mxf_idx(ne + 1, M * top + 1), mxf_opd((uint32_t)RAD_F8E4M3, M, K),
                             mxf_opd((uint32_t)RAD_F32, M, K / 128), mxf_opd((uint32_t)RAD_I32, 2 + 2 * (int64_t)mxf_cap(ne, M * top)) };
    return mxf_pick_opd(out, operand, l, 5);
}
static int mxf_shape_gemm(const RadParam* p, int n_p, int operand, RadOpdDesc* out, int fuse) {
    const int64_t M = rad_param_geti(p, n_p, "M", 0), N = rad_param_geti(p, n_p, "N", 0), K = rad_param_geti(p, n_p, "K", 0);
    const int64_t N1 = rad_param_geti(p, n_p, "N_odd", N), K1 = rad_param_geti(p, n_p, "K_odd", K);
    const int64_t ne = rad_param_geti(p, n_p, "n_expert", 0), top = rad_param_geti(p, n_p, "top_k", 0);
    const int64_t nk = std::max(K, K1), nn = std::max(N, N1), TR = M * top;
    const int64_t ar = fuse ? M : TR;
    RadOpdDesc s0 = mxf_opd((uint32_t)RAD_U8, (ne + 1) / 2, N, K / 32), s1 = mxf_opd((uint32_t)RAD_U8, ne / 2, N1, K1 / 32);
    s0.fill = s1.fill = RAD_FILL_INDEX;
    s0.idx_const = s1.idx_const = 127;
    const RadOpdDesc l[] = { mxf_opd((uint32_t)RAD_F8E4M3, ar, nk), mxf_opd((uint32_t)RAD_F32, ar, nk / 128),
                             mxf_opd((uint32_t)RAD_FP4E2M1, (ne + 1) / 2, N, K), s0, mxf_idx(TR, TR), mxf_idx(ne + 1, TR + 1),
                             mxf_opd((uint32_t)RAD_FP4E2M1, ne / 2, N1, K1), s1, mxf_opd((uint32_t)RAD_I32, 2 + 2 * (int64_t)mxf_cap(ne, TR)),
                             fuse ? mxf_opd((uint32_t)RAD_F8E4M3, TR, nn / 2) : mxf_opd((uint32_t)RAD_BF16, TR, nn),
                             mxf_opd((uint32_t)RAD_F32, TR, (nn / 2 + 127) / 128) };
    return mxf_pick_opd(out, operand, l, fuse ? 11 : 10);
}
extern "C" int r4d_shape_moe_mxf_gate_up(const RadParam* p, int n_p, int operand, RadOpdDesc* out) { return mxf_shape_gemm(p, n_p, operand, out, 1); }
extern "C" int r4d_shape_moe_mxf_down(const RadParam* p, int n_p, int operand, RadOpdDesc* out) { return mxf_shape_gemm(p, n_p, operand, out, 0); }
