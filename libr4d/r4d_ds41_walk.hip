// r4d_ds41_walk.hip -- lever W1: DeepSeek-V4.1's DSpark Markov walk over the whole vocabulary, one walk step on
// one rank's vocabulary shard (op dspark_walk_step; specs and row r4d_ds41_walk.inc, operands
// r4d_ds41_walk_shapes.inc).
//
// The DSpark head proposes a block of `steps` tokens; position l's token is
//
//   tok[l] = argmax_v  logits[l][v] + sum_r pred[prev][r] * succ[v][r]       prev = anchor (l = 0), tok[l-1]
//
// over the WHOLE vocabulary (the reference, exllamav3 and vLLM), ties to the lower id. Today's walk
// (dflash_select over row_topk's candidates) re-ranks only the head's top 32. Under tensor parallelism the
// head's logits are vocabulary-sharded, so each step is a per-rank partial argmax and a cross-rank max:
//
//   dspark_walk_step(step l):  prev = the max of step l-1's gathered keys (the anchor at l = 0); the rank's
//                              block 0 writes it to tokens[s][l-1]; every column j of this rank's shard is
//                              scored and the shard's best key max-ed into keys[s] (pre-zeroed);
//   all_gather(keys)        :  the plugin issues it between steps (world > 1), so step l+1 reads every rank's;
//   dspark_walk_step(steps) :  only the last token's merge (tokens[s][steps-1]).
//
// THE ARITHMETIC, fixed so a host reference reproduces it bit for bit (tests/r4d_emu/test_ds41walk.cpp):
//   acc = 0; for r = 0 .. R-1: acc = fma(pred[prev][r], succ[v][r], acc)   (one thread a token, r ascending)
//   score = logits[l][v] + acc                                            (f32, round to nearest)
// pred / succ are bf16, widened exactly; an id outside [0, n_vocab) as predecessor contributes zeros. A NaN
// score is never chosen; -0 counts as +0; no valid score at all gives token 0.
//
// THE KEY: (ordered bits of the score) << 32 | (~id), an unsigned 64-bit integer whose order is the score's
// with ties to the lower id, so the rank-local reduction is one atomicMax per (block, sequence) and the
// cross-rank one a max over the gathered keys: both are order-independent, so every rank derives the same
// token from the same gathered bytes. Key 0 is "none" (a valid key's high word is at least 0x007fffff).
// A key travels in a 16-byte SLOT (R4D_DS41_WALK_SLOT f32: the key, then 8 bytes nobody reads), because the
// card's all-gather moves whole 16-byte words a row (r4d_ar_gather_admit.h); keys is [M, 4] f32 and the
// gathered prev [M, world * 4] f32, rank w's key of sequence s at prev's u64 [s][2 w].
//
// One thread a vocabulary column, 128 a block, every sequence of the call in passes of eight (their
// predecessor rows staged in LDS as f32); form 0: a thread reads its succ row once a pass in 16-byte pieces; form 1
// (`form` 1, lever W1b): the block's rows come through LDS as whole 128-byte lines, the same chain a thread.
#include <hip/hip_runtime.h>
#include "r4d_ika.h"   // lever IKA (DRAFTER track round 50): R4D_IKA_ENTRY()
#include <algorithm>
#include <atomic>
#include <climits>
#include <map>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include "r4d_gdn_args.h"
#include "r4d_dflash_conv_body.h"   // r4d_bf2f, r4d_u16, r4d_u32x4, R4dV8
#include "r4d_plugin.h"
#include "r4d_ar_wide.h"            // lever W1P: the four-rank gather's peers, sequence take and handshake

namespace {

/* Lever W1P (DRAFTER track round 127, op dspark_walk_step_ag): the WMMA step's LAST block gathers the step's keys across the four
 * ranks itself, so no all_gather launch (its dispatch and the gap in front of it: 7.1-8.5 + 6.6-7.5 + 4.0-4.1 us a step on the pair,
 * lq262 stamps) sits between two steps. The tail is ar_gather_4rank's one-shot protocol (r4d_ar_gather_Nrank.hip) run by ONE block
 * as a one-block launch on the same instance (block 0's handshake counter and flags, every parity word advanced once): push this
 * rank's S key slots into slot [parity][rank] of every peer's scratch, publish 2 * seq to the peers' flag word [0][rank], wait for
 * theirs, place [s][w] = rank w's slot s. The last block is found by a ticket every block adds to after its keys' atomicMax: the
 * 32-bit word at bytes 8..11 of the step's FIRST key slot (zeroed with the keys by the walk's fill, never gathered as read: a slot's
 * bytes 8..15 nobody reads). The slots pushed and placed are (key, 0, 0) -- the bytes the all_gather moves today (the fill's zeros
 * behind the key) -- so the gathered plane is today's byte for byte and the tokens too (rule A). */
struct WalkAg {
    R4DArWidePeers<int4, 3> peers;   /* the three peers' scratch and flags, ascending global rank without this one */
    const int4* my_base;             /* this rank's scratch: slot [parity][source] at (parity * 4 + source) * slot16 */
    unsigned int* my_flags;
    unsigned int* seq_ctrs;          /* the instance's handshake + parity counters (r4d_ar_seq.h) */
    int4* out;                       /* the gathered rows: row s at out + s * dp16, rank w's slot at [w] */
    int slot16, rank, dp16, drain, acq, pub;
};

/* r4d_ar_seq_take as block 0 of a one-block launch: handshake word 0 once, every parity word once (the launch's slot). */
__device__ __forceinline__ void walk_ag_seq_take(unsigned int* __restrict__ ctrs, unsigned int nbw, unsigned int& s_seq,
                                                 unsigned int& s_slot) {
    const unsigned int tid = threadIdx.x, nt = blockDim.x;
    unsigned int* const par = ctrs + nbw;
    const unsigned int pt = nt > 32u ? 32u : 0u;
    if (tid == 0) s_seq = atomicAdd(&ctrs[0], 1u) + 1u;
    if (tid == pt) s_slot = (atomicAdd(&par[0], 1u) + 1u) & 1u;
    for (unsigned int j = tid + 1u; j < nbw; j += nt) atomicAdd(&par[j], 1u);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/* The tail every block of an AG launch runs after its last atomicMax (no block may have returned before it). */
__device__ __forceinline__ void walk_ag_tail(const WalkAg& g, unsigned long long* __restrict__ keys, long kpitch, int S) {
    __shared__ unsigned int s_last, s_seq, s_slot;
    const int tid = threadIdx.x, nt = blockDim.x;
    __threadfence();   /* this thread's atomicMax-es performed at device scope before the block's ticket */
    __syncthreads();
    if (tid == 0) s_last = atomicAdd((unsigned int*)(keys + 1), 1u) == gridDim.x - 1u ? 1u : 0u;
    __syncthreads();
    if (!s_last) return;
    __threadfence();   /* every block's keys: their atomics live at L2 */
    walk_ag_seq_take(g.seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const int parity = (int)s_slot;
    int4* ps[3];
#pragma unroll
    for (int p = 0; p < 3; ++p) ps[p] = g.peers.scratch[p] + ((size_t)parity * 4 + g.rank) * (size_t)g.slot16;
    for (int k = tid; k < S; k += nt) {
        const unsigned long long kk = __hip_atomic_load(&keys[(long)k * kpitch], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const int4 v = make_int4((int)(unsigned)(kk & 0xffffffffull), (int)(unsigned)(kk >> 32), 0, 0);
#pragma unroll
        for (int p = 0; p < 3; ++p) ps[p][k] = v;
    }
    r4d_ar_handshake<4>(g.peers, g.my_flags, 0, g.rank, 2u * sq, g.drain, g.acq, g.pub);
    for (int k = tid; k < S; k += nt) {
        const unsigned long long kk = __hip_atomic_load(&keys[(long)k * kpitch], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const int4 v = make_int4((int)(unsigned)(kk & 0xffffffffull), (int)(unsigned)(kk >> 32), 0, 0);
#pragma unroll
        for (int r = 0; r < 4; ++r)
            g.out[(long)k * g.dp16 + r] = r == g.rank ? v : g.my_base[((size_t)parity * 4 + r) * (size_t)g.slot16 + k];
    }
}

constexpr int kWalkThreads = 128;
constexpr int kWalkWaves = kWalkThreads / 32;
constexpr int kWalkSeqs = 8;          // sequences a pass (SEQS 16 only as a bench pin)
constexpr int kWalkMaxRank = 512;

__device__ __forceinline__ unsigned walk_ord(unsigned b) {
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
/* The key of `score` at global id `gid`; 0 for a NaN score. */
__device__ __forceinline__ unsigned long long walk_key(float score, int gid) {
    unsigned b = __float_as_uint(score);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0ull;   // NaN: never chosen
    if ((b << 1) == 0u) b = 0u;                          // -0 -> +0
    return ((unsigned long long)walk_ord(b) << 32) | (unsigned long long)(~(unsigned)gid);
}
__device__ __forceinline__ int walk_token(unsigned long long k) {
    return k ? (int)(~(unsigned)(k & 0xffffffffull)) : 0;
}
__device__ __forceinline__ unsigned long long walk_umax(unsigned long long a, unsigned long long b) {
    return a > b ? a : b;
}
/* The wave's largest key (wave32), every lane. */
__device__ __forceinline__ unsigned long long walk_wave_max(unsigned long long k) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned hi = __shfl_xor((unsigned)(k >> 32), o, 32);
        const unsigned lo = __shfl_xor((unsigned)(k & 0xffffffffull), o, 32);
        k = walk_umax(k, ((unsigned long long)hi << 32) | lo);
    }
    return k;
}

/* STAGED (form 1, lever W1b): the block's 128 succ rows go through LDS in 64-element chunks, each chunk read from
 * global memory as whole 128-byte lines (16 bytes a lane, eight lanes a row) one chunk ahead in registers, then
 * every thread runs ITS id's fma chain over the chunk from LDS: the same chain, r ascending, as form 0 (which reads
 * its own row in 16-byte pieces, 512 bytes apart across a wave's lanes), so the same bits. The LDS rows are 33 dwords
 * apart, so a wave's 32 rows sit in 32 different banks on the reads and a piece's four dwords on the writes. */
constexpr int kStageElems = 64;                       // bf16 a row a chunk
constexpr int kStagePitch = kStageElems / 2 + 1;      // dwords a row in LDS (33: bank-free)
constexpr int kStagePieces = kWalkThreads * kStageElems / 8 / kWalkThreads;   // 16-byte pieces a thread a chunk (8)
constexpr int kStageMaxRank = 256;                    // form 1's predecessor rows in LDS (8 KB): more LDS, fewer waves

template <bool STAGED, int SEQS = kWalkSeqs>
__global__ __launch_bounds__(kWalkThreads) void dspark_walk_step_kernel(
    const float* __restrict__ logits, long lpitch, const int* __restrict__ anchor, long astride,
    const unsigned long long* __restrict__ prev, long ppitch, int world,
    const r4d_u16* __restrict__ pred, const r4d_u16* __restrict__ succ,
    unsigned long long* __restrict__ keys, long kpitch, int* __restrict__ tokens, long tpitch,
    int S, int step, int steps, int R, int V, int N, int voff) { R4D_IKA_ENTRY();
    __shared__ float su[SEQS * (STAGED ? kStageMaxRank : kWalkMaxRank)];
    __shared__ int sprev[SEQS];
    __shared__ unsigned long long sbest[SEQS * kWalkWaves];
    __shared__ unsigned sw[STAGED ? kWalkThreads * kStagePitch : 1];
    const int tid = threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int j = blockIdx.x * kWalkThreads + tid;
    const bool live = step < steps && j < N;

    for (int g0 = 0; g0 < S; g0 += SEQS) {
        const int ng = S - g0 < SEQS ? S - g0 : SEQS;
        if (tid < ng) {
            const int s = g0 + tid;
            int p;
            if (step == 0) {
                p = anchor[(long)s * astride];
            } else {
                unsigned long long k = 0ull;
                for (int w = 0; w < world; ++w) k = walk_umax(k, prev[(long)s * ppitch + 2 * w]);
                p = walk_token(k);
                if (blockIdx.x == 0) tokens[(long)s * tpitch + step - 1] = p;
            }
            sprev[tid] = p;
        }
        if (step == steps) continue;   // the last merge only (one block): nothing to score
        __syncthreads();
        for (int i = tid; i < ng * R; i += kWalkThreads) {
            const int sl = i / R, r = i - sl * R;
            const int p = sprev[sl];
            su[sl * R + r] = (p >= 0 && p < V) ? r4d_bf2f(pred[(long)p * R + r]) : 0.0f;
        }
        __syncthreads();

        float acc[SEQS];
#pragma unroll
        for (int sl = 0; sl < SEQS; ++sl) acc[sl] = 0.0f;
        if constexpr (STAGED) {
            const int base = blockIdx.x * kWalkThreads;
            const int nrows = N - base < kWalkThreads ? N - base : kWalkThreads;
            const int nch = (R + kStageElems - 1) / kStageElems;
            r4d_u32x4 pre[kStagePieces];
            /* chunk c's pieces of this thread: piece q = p * 128 + tid -> row q / 8, 16-byte column q % 8, so a wave
             * reads four rows' 128-byte chunk lines whole; R a multiple of 32 makes a chunk 4 or 8 pieces a row. */
            auto load = [&](int c) {
                const int n4 = (R - c * kStageElems) / 8 < 8 ? (R - c * kStageElems) / 8 : 8;
#pragma unroll
                for (int p = 0; p < kStagePieces; ++p) {
                    const int q = p * kWalkThreads + tid, row = q >> 3, c4 = q & 7;
                    r4d_u32x4 z = { 0u, 0u, 0u, 0u };
                    if (row < nrows && c4 < n4)
                        z = *(const r4d_u32x4*)(succ + (long)(voff + base + row) * R + c * kStageElems + c4 * 8);
                    pre[p] = z;
                }
            };
            load(0);
            for (int c = 0; c < nch; ++c) {
                __syncthreads();   // the previous chunk's reads are done
#pragma unroll
                for (int p = 0; p < kStagePieces; ++p) {
                    const int q = p * kWalkThreads + tid, row = q >> 3, c4 = q & 7;
                    unsigned* d = sw + row * kStagePitch + c4 * 4;
                    d[0] = pre[p].x; d[1] = pre[p].y; d[2] = pre[p].z; d[3] = pre[p].w;
                }
                if (c + 1 < nch) load(c + 1);
                __syncthreads();
                if (live) {
                    const int nd = (R - c * kStageElems) / 2 < kStageElems / 2 ? (R - c * kStageElems) / 2 : kStageElems / 2;
                    const unsigned* wr = sw + tid * kStagePitch;
                    for (int dd = 0; dd < nd; ++dd) {
                        const unsigned w2 = wr[dd];
                        const float w0 = r4d_bf2f((r4d_u16)(w2 & 0xffffu)), w1 = r4d_bf2f((r4d_u16)(w2 >> 16));
                        const int r = c * kStageElems + 2 * dd;
#pragma unroll
                        for (int sl = 0; sl < SEQS; ++sl) {
                            if (sl < ng) {
                                acc[sl] = __fmaf_rn(su[sl * R + r], w0, acc[sl]);
                                acc[sl] = __fmaf_rn(su[sl * R + r + 1], w1, acc[sl]);
                            }
                        }
                    }
                }
            }
        } else if (live) {
            const r4d_u16* __restrict__ w = succ + (long)(voff + j) * R;
            /* R is a multiple of 32: four 16-byte pieces of the row in flight. */
#pragma unroll 4
            for (int r0 = 0; r0 < R; r0 += 8) {
                R4dV8 v;
                v.v = *(const r4d_u32x4*)(w + r0);
                float wf[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) wf[q] = r4d_bf2f(v.h[q]);
#pragma unroll
                for (int sl = 0; sl < SEQS; ++sl) {
                    if (sl < ng) {
                        const float* u = su + sl * R + r0;
#pragma unroll
                        for (int q = 0; q < 8; ++q) acc[sl] = __fmaf_rn(u[q], wf[q], acc[sl]);
                    }
                }
            }
        }
#pragma unroll
        for (int sl = 0; sl < SEQS; ++sl) {
            if (sl < ng) {
                unsigned long long k = 0ull;
                if (live) k = walk_key(logits[(long)((g0 + sl) * steps + step) * lpitch + j] + acc[sl], voff + j);
                k = walk_wave_max(k);
                if (lane == 0) sbest[sl * kWalkWaves + wave] = k;
            }
        }
        __syncthreads();
        if (tid < ng) {
            unsigned long long k = 0ull;
            for (int w = 0; w < kWalkWaves; ++w) k = walk_umax(k, sbest[tid * kWalkWaves + w]);
            if (k) atomicMax(&keys[(long)(g0 + tid) * kpitch], k);
        }
        __syncthreads();   // sprev / su / sbest are the next pass's
    }
}

/* DRAFTER track 18.11.2026 (RADIANCE_DS41_WALK_WM=1 at load, rule B): the walk's scores as a WMMA product. The fma chains
 * (S x N x R per step, each with an LDS read of the predecessor value) bound form 0 at S 16 (~135-150 us a step, the shard's
 * succ rows are 16.5 MB = ~27 us). Here a wave takes 16 vocabulary columns at a time: A = the sequences' predecessor rows
 * (16 rows, bf16 as stored), B = the columns' succ rows, C = 16 x 16 dot products by v_wmma_f32_16x16x16_bf16 over R = 256
 * in 16 K-steps; lane half h holds r = 128 h + 8 j .. + 7 of K-step j in both operands (any order both agree on), so a lane
 * reads its succ row half as 256 contiguous bytes. score = logits + C (one f32 add), the key as walk_key. Not form 0's chain
 * order: rule B (deterministic; a sequence's scores depend only on its own predecessor row, so batch-invariant). */
typedef __bf16 walk_v8bf __attribute__((ext_vector_type(8)));
typedef float walk_v8f __attribute__((ext_vector_type(8)));

constexpr int kWmR = 256;
/* Lever WKG (DRAFTER track 21.11.2026 round 60; start env RADIANCE_DS41_WALK_GEO, bench hook r4d_walk_geo): the same tiles'
 * WMMA chains and keys, issued sooner. LE 1: a tile's logits are loaded with its succ rows (one memory round trip a tile
 * instead of two); PF 1: the predecessor rows (A, the same for every tile) sit in LDS (16 rows of 512 B at a 528-B pitch)
 * instead of 64 VGPRs, and the wave's NEXT tile's succ rows are loaded while the current tile's 16 WMMAs run. A tile's
 * product is the same 16 WMMAs on the same operands in the same order, its score the same f32 add, a sequence's best the
 * max of the same keys (order-free): the tokens are the LE 0 PF 0 form's bit for bit. The grid (tiles a wave, the
 * launcher's tpw) only moves which wave scores a tile. */
/* AG 1 (lever W1P): every block then runs walk_ag_tail, whose last block gathers the step's keys (`ag`; unread at AG 0). */
template <int LE = 0, int PF = 0, int AG = 0>
__global__ __launch_bounds__(kWalkThreads) void dspark_walk_wm_kernel(
    const float* __restrict__ logits, long lpitch, const int* __restrict__ anchor, long astride,
    const unsigned long long* __restrict__ prev, long ppitch, int world,
    const r4d_u16* __restrict__ pred, const r4d_u16* __restrict__ succ,
    unsigned long long* __restrict__ keys, long kpitch, int* __restrict__ tokens, long tpitch,
    int S, int step, int steps, int V, int N, int voff, const WalkAg ag) { R4D_IKA_ENTRY();
    __shared__ int sprev[16];
    __shared__ unsigned long long sbest[16 * kWalkWaves];
    constexpr int kApitch = 33;                       /* 16-byte pieces a predecessor row in LDS (32 + 1 pad) */
    __shared__ r4d_u32x4 sa[PF ? 16 * kApitch : 1];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, nl = lane & 15, h = lane >> 4;
    const int ntile = (N + 15) >> 4;
    if constexpr (LE != 0 || PF != 0) {
    for (int g0 = 0; g0 < S; g0 += 16) {
        const int ng = S - g0 < 16 ? S - g0 : 16;
        if (tid < ng) {
            const int s = g0 + tid;
            int p;
            if (step == 0) {
                p = anchor[(long)s * astride];
            } else {
                unsigned long long k = 0ull;
                for (int w = 0; w < world; ++w) k = walk_umax(k, prev[(long)s * ppitch + 2 * w]);
                p = walk_token(k);
                if (blockIdx.x == 0) tokens[(long)s * tpitch + step - 1] = p;
            }
            sprev[tid] = p;
        }
        if (step == steps) continue;
        __syncthreads();
        r4d_u32x4 af[PF ? 1 : 16];
        if constexpr (PF != 0) {
            /* 16 rows x 32 pieces, four a thread; rows past ng and invalid predecessors are zeros (as af's) */
            for (int q = tid; q < 16 * 32; q += kWalkThreads) {
                const int row = q >> 5, pc = q & 31;
                const int p = row < ng ? sprev[row] : -1;
                r4d_u32x4 z = { 0u, 0u, 0u, 0u };
                if (p >= 0 && p < V) z = *(const r4d_u32x4*)(pred + (long)p * kWmR + 8 * pc);
                sa[row * kApitch + pc] = z;
            }
            __syncthreads();
        } else {
            const int p = nl < ng ? sprev[nl] : -1;
            const bool ok = p >= 0 && p < V;
            const r4d_u16* pr = pred + (long)(ok ? p : 0) * kWmR + 128 * h;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                r4d_u32x4 z = { 0u, 0u, 0u, 0u };
                if (ok) z = *(const r4d_u32x4*)(pr + 8 * j);
                af[j] = z;
            }
        }
        unsigned long long best[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) best[i] = 0ull;
        const int tstride = (int)gridDim.x * kWalkWaves;
        int t = blockIdx.x * kWalkWaves + wave;
        auto succ_row = [&](int tt) {
            const int v = tt * 16 + nl;
            return succ + (long)(voff + (v < N ? v : 0)) * kWmR + 128 * h;
        };
        r4d_u32x4 bf[16];
        if constexpr (PF != 0) {
            if (t < ntile) {
                const r4d_u16* sr = succ_row(t);
#pragma unroll
                for (int j = 0; j < 16; ++j) bf[j] = *(const r4d_u32x4*)(sr + 8 * j);
            }
        }
        for (; t < ntile; t += tstride) {
            const int v = t * 16 + nl;
            const bool vl = v < N;
            float lg[8];
            if constexpr (LE != 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int sl = 8 * h + i;
                    lg[i] = (vl && sl < ng) ? logits[(long)((g0 + sl) * steps + step) * lpitch + v] : 0.0f;
                }
            }
            if constexpr (PF == 0) {
                const r4d_u16* sr = succ_row(t);
#pragma unroll
                for (int j = 0; j < 16; ++j) bf[j] = *(const r4d_u32x4*)(sr + 8 * j);
            }
            r4d_u32x4 bn[PF ? 16 : 1];
            if constexpr (PF != 0) {
                const int tn = t + tstride;
                if (tn < ntile) {
                    const r4d_u16* sr = succ_row(tn);
#pragma unroll
                    for (int j = 0; j < 16; ++j) bn[j] = *(const r4d_u32x4*)(sr + 8 * j);
                }
            }
            walk_v8f c = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                r4d_u32x4 a;
                if constexpr (PF != 0) a = sa[nl * kApitch + 16 * h + j];
                else a = af[j];
                c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(walk_v8bf, a), __builtin_bit_cast(walk_v8bf, bf[j]), c);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int sl = 8 * h + i;
                if (vl && sl < ng) {
                    const float l = LE != 0 ? lg[i] : logits[(long)((g0 + sl) * steps + step) * lpitch + v];
                    const float sc = l + c[i];
                    best[i] = walk_umax(best[i], walk_key(sc, voff + v));
                }
            }
            if constexpr (PF != 0) {
#pragma unroll
                for (int j = 0; j < 16; ++j) bf[j] = bn[j];
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned long long k = best[i];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const unsigned hi = __shfl_xor((unsigned)(k >> 32), o, 32);
                const unsigned lo = __shfl_xor((unsigned)(k & 0xffffffffull), o, 32);
                k = walk_umax(k, ((unsigned long long)hi << 32) | lo);
            }
            if (nl == 0) sbest[(8 * h + i) * kWalkWaves + wave] = k;
        }
        __syncthreads();
        if (tid < ng) {
            unsigned long long k = 0ull;
            for (int w = 0; w < kWalkWaves; ++w) k = walk_umax(k, sbest[tid * kWalkWaves + w]);
            if (k) atomicMax(&keys[(long)(g0 + tid) * kpitch], k);
        }
        __syncthreads();
    }
    if constexpr (AG != 0) walk_ag_tail(ag, keys, kpitch, S);
    return;
    }
    for (int g0 = 0; g0 < S; g0 += 16) {
        const int ng = S - g0 < 16 ? S - g0 : 16;
        if (tid < ng) {
            const int s = g0 + tid;
            int p;
            if (step == 0) {
                p = anchor[(long)s * astride];
            } else {
                unsigned long long k = 0ull;
                for (int w = 0; w < world; ++w) k = walk_umax(k, prev[(long)s * ppitch + 2 * w]);
                p = walk_token(k);
                if (blockIdx.x == 0) tokens[(long)s * tpitch + step - 1] = p;
            }
            sprev[tid] = p;
        }
        if (step == steps) continue;
        __syncthreads();
        /* A: this lane's sequence row (nl), its half h, all 16 K-steps */
        r4d_u32x4 af[16];
        {
            const int p = nl < ng ? sprev[nl] : -1;
            const bool ok = p >= 0 && p < V;
            const r4d_u16* pr = pred + (long)(ok ? p : 0) * kWmR + 128 * h;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                r4d_u32x4 z = { 0u, 0u, 0u, 0u };
                if (ok) z = *(const r4d_u32x4*)(pr + 8 * j);
                af[j] = z;
            }
        }
        unsigned long long best[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) best[i] = 0ull;
        for (int t = blockIdx.x * kWalkWaves + wave; t < ntile; t += gridDim.x * kWalkWaves) {
            const int v = t * 16 + nl;
            const bool vl = v < N;
            const r4d_u16* sr = succ + (long)(voff + (vl ? v : 0)) * kWmR + 128 * h;
            r4d_u32x4 bf[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) bf[j] = *(const r4d_u32x4*)(sr + 8 * j);
            walk_v8f c = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
            for (int j = 0; j < 16; ++j)
                c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(walk_v8bf, af[j]), __builtin_bit_cast(walk_v8bf, bf[j]), c);
            /* D lane L: column (vocabulary) L % 16, rows (sequences) 8 (L / 16) + i */
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int sl = 8 * h + i;
                if (vl && sl < ng) {
                    const float sc = logits[(long)((g0 + sl) * steps + step) * lpitch + v] + c[i];
                    best[i] = walk_umax(best[i], walk_key(sc, voff + v));
                }
            }
        }
        /* each sequence's max over the half-wave's 16 columns, then the waves, then the block's atomicMax */
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned long long k = best[i];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const unsigned hi = __shfl_xor((unsigned)(k >> 32), o, 32);
                const unsigned lo = __shfl_xor((unsigned)(k & 0xffffffffull), o, 32);
                k = walk_umax(k, ((unsigned long long)hi << 32) | lo);
            }
            if (nl == 0) sbest[(8 * h + i) * kWalkWaves + wave] = k;
        }
        __syncthreads();
        if (tid < ng) {
            unsigned long long k = 0ull;
            for (int w = 0; w < kWalkWaves; ++w) k = walk_umax(k, sbest[tid * kWalkWaves + w]);
            if (k) atomicMax(&keys[(long)(g0 + tid) * kpitch], k);
        }
        __syncthreads();
    }
    if constexpr (AG != 0) walk_ag_tail(ag, keys, kpitch, S);
}

/* Lever W8S (DRAFTER track 22.11.2026 round 111; rule B for the proposals only -- the trunk verifies every draft): the WMMA
 * form with the succ rows as INT8 codes and an f32 scale a vocabulary row (amax / 127, round to nearest, |q| <= 127; built by
 * dspark_succ_q8_kernel below from markov_w2's bf16) -- a step reads half the bytes (a TP4 rank's shard 16.5 -> 8.4 MB). B = the
 * codes widened exactly to bf16 (an integer of <= 7 bits is a bf16), the same 16 WMMAs in the same K order as the bf16 form
 * (lane half h: r = 128 h + 8 j .. + 7 of K-step j), score = logits + scale[v] * C (f32 multiply, then the add). Deterministic;
 * a sequence's scores depend only on its own predecessor row (batch-invariant), as the bf16 form's. LE as WKG's. */
__device__ __forceinline__ uint32_t walk_pk_i8(uint32_t w, int k) {
    const float a = (float)(int)(int8_t)(w >> (8 * k)), b = (float)(int)(int8_t)(w >> (8 * k + 8));
    return __builtin_amdgcn_perm(__float_as_uint(b), __float_as_uint(a), 0x07060302u);
}
/* SBF 1: the row scales as bf16 (a rad-sidecar twin's i8*bf16[1x256] plane), widened exactly. AG 1 (lever W1P, DRAFTER round
 * 145): every block then runs walk_ag_tail, whose last block gathers the step's keys (`ag`; unread at AG 0) -- the bf16 form's
 * tail, the same slots and handshake: the gathered plane is the W8S step + ar_gather_4rank's byte for byte. */
/* Lever WLT: amdgpu_waves_per_eu(7) keeps the pinned tile (codes, scale, A, the chain) in <= 216 VGPRs, no spill (without it the
 * pins take 256 VGPRs + 14 spilled, occupancy 5). */
template <int LE = 0, int SBF = 0, int AG = 0>
__global__ __launch_bounds__(kWalkThreads) __attribute__((amdgpu_waves_per_eu(7))) void dspark_walk_w8_kernel(
    const float* __restrict__ logits, long lpitch, const int* __restrict__ anchor, long astride,
    const unsigned long long* __restrict__ prev, long ppitch, int world,
    const r4d_u16* __restrict__ pred, const int8_t* __restrict__ succ8, const void* __restrict__ sscale,
    unsigned long long* __restrict__ keys, long kpitch, int* __restrict__ tokens, long tpitch,
    int S, int step, int steps, int V, int N, int voff, const WalkAg ag) { R4D_IKA_ENTRY();
    __shared__ int sprev[16];
    __shared__ unsigned long long sbest[16 * kWalkWaves];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, nl = lane & 15, h = lane >> 4;
    const int ntile = (N + 15) >> 4;
    for (int g0 = 0; g0 < S; g0 += 16) {
        const int ng = S - g0 < 16 ? S - g0 : 16;
        if (tid < ng) {
            const int s = g0 + tid;
            int p;
            if (step == 0) {
                p = anchor[(long)s * astride];
            } else {
                unsigned long long k = 0ull;
                for (int w = 0; w < world; ++w) k = walk_umax(k, prev[(long)s * ppitch + 2 * w]);
                p = walk_token(k);
                if (blockIdx.x == 0) tokens[(long)s * tpitch + step - 1] = p;
            }
            sprev[tid] = p;
        }
        if (step == steps) continue;
        __syncthreads();
        r4d_u32x4 af[16];
        {
            const int p = nl < ng ? sprev[nl] : -1;
            const bool ok = p >= 0 && p < V;
            const r4d_u16* pr = pred + (long)(ok ? p : 0) * kWmR + 128 * h;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                r4d_u32x4 z = { 0u, 0u, 0u, 0u };
                if (ok) z = *(const r4d_u32x4*)(pr + 8 * j);
                af[j] = z;
            }
        }
        unsigned long long best[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) best[i] = 0ull;
        for (int t = blockIdx.x * kWalkWaves + wave; t < ntile; t += gridDim.x * kWalkWaves) {
            const int v = t * 16 + nl;
            const bool vl = v < N;
            const long row = (long)(voff + (vl ? v : 0));
            float lg[8];
            if constexpr (LE != 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int sl = 8 * h + i;
                    lg[i] = (vl && sl < ng) ? logits[(long)((g0 + sl) * steps + step) * lpitch + v] : 0.0f;
                }
            }
            const int8_t* sr = succ8 + row * kWmR + 128 * h;
            r4d_u32x4 qb[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) qb[j] = *(const r4d_u32x4*)(sr + 16 * j);
            float scv = SBF ? __uint_as_float((uint32_t)((const r4d_u16*)sscale)[row] << 16) : ((const float*)sscale)[row];
            /* Lever WLT (DRAFTER track 24.11.2026 round 159): the tile's eight code loads and its row scale complete TOGETHER -- one
             * memory round trip a tile. Without the pins the compiler issues the codes two at a time between the WMMAs and the scale
             * after the chain (four + one dependent round trips a tile: drafter/kit/r159/wrp.cpp, the S0 vs L1 arms). The pins move
             * no value: the same codes, scale and WMMAs, the same bits (rule A; every bench arm's tokens identical). */
#pragma unroll
            for (int j = 0; j < 8; ++j) asm volatile("" : "+v"(qb[j]));
            asm volatile("" : "+v"(scv));
            walk_v8f c = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t w0 = qb[j >> 1][2 * (j & 1)], w1 = qb[j >> 1][2 * (j & 1) + 1];
                r4d_u32x4 b;
                b[0] = walk_pk_i8(w0, 0);
                b[1] = walk_pk_i8(w0, 2);
                b[2] = walk_pk_i8(w1, 0);
                b[3] = walk_pk_i8(w1, 2);
                c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(walk_v8bf, af[j]), __builtin_bit_cast(walk_v8bf, b), c);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int sl = 8 * h + i;
                if (vl && sl < ng) {
                    const float l = LE != 0 ? lg[i] : logits[(long)((g0 + sl) * steps + step) * lpitch + v];
                    const float m = scv * c[i];
                    const float sc = l + m;
                    best[i] = walk_umax(best[i], walk_key(sc, voff + v));
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned long long k = best[i];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const unsigned hi = __shfl_xor((unsigned)(k >> 32), o, 32);
                const unsigned lo = __shfl_xor((unsigned)(k & 0xffffffffull), o, 32);
                k = walk_umax(k, ((unsigned long long)hi << 32) | lo);
            }
            if (nl == 0) sbest[(8 * h + i) * kWalkWaves + wave] = k;
        }
        __syncthreads();
        if (tid < ng) {
            unsigned long long k = 0ull;
            for (int w = 0; w < kWalkWaves; ++w) k = walk_umax(k, sbest[tid * kWalkWaves + w]);
            if (k) atomicMax(&keys[(long)(g0 + tid) * kpitch], k);
        }
        __syncthreads();
    }
    if constexpr (AG != 0) walk_ag_tail(ag, keys, kpitch, S);
}

/* Lever WRP (DRAFTER track 24.11.2026 round 173; lever PSF's W3, the walk half): op dspark_walk_run = the W8S WMMA walk's scoring
 * steps 0 .. steps - 1 AND the last token's merge as ONE launch -- in place of the walk's key fill + `steps` dependent step launches
 * (W1P: each with its gather tail) + the merge launch. The same G blocks run every step: an agent-scope grid barrier between two steps
 * (PSF's psf_gsync: bounded, a wait past 2^24 polls is counted in g_walk_run_err and goes on -- never a hang), each step's body
 * dspark_walk_w8_kernel's line for line (the WLT pins, the same 16 WMMAs in the same K order, an order-free max: the keys do not depend
 * on G or on which block scores a tile), its gather tail W1P's (walk_run_tail = walk_ag_tail's ticket / seq take / push / handshake /
 * placement on the step's own planes). Prologue: every step's key slots zeroed (the fill's bytes) + one barrier. The merge: at AG 1
 * the last step's tail block, while it places each gathered row, takes the row's max key (the merge launch's umax over the ranks) and
 * writes tokens[s][steps - 1]; at AG 0 (world 1: bench / selftest) the block that leaves last reads the last step's keys. The previous
 * step's keys / gathered rows (written in this launch by other blocks) are read with agent-scope atomic loads behind the barrier. The
 * barrier's two words are reset by the block that leaves last. Keys, gathered bytes (padding included) and tokens = the chain's, bit
 * for bit (rule A); every block must be resident at once (the launch clamps G to the occupancy bound x the processors). */
__device__ unsigned long long g_walk_run_err;
struct WalkRunArgs {
    const float* logits; long lpitch; const int* anchor; long astride;
    const r4d_u16* pred; const int8_t* succ8; const void* sscale;
    unsigned long long* keys; long kpitch, kplane;    /* u64 units: step l's slots at keys + l * kplane, a sequence's at + s * kpitch */
    unsigned long long* gath; long gpitch, gplane;    /* AG 1: the gathered rows (u64 units), step l's at gath + l * gplane */
    int* tokens; long tpitch;
    unsigned* bar;                                    /* the grid barrier's two words (count, leavers) */
    int S, steps, V, N, voff, world;
};
__device__ __forceinline__ void walk_run_gsync(unsigned* bar, unsigned target) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_fetch_add(bar, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        unsigned n = 0;
        while (__hip_atomic_load(bar, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) {
            __builtin_amdgcn_s_sleep(0);
            if (++n > (1u << 24)) { atomicAdd(&g_walk_run_err, 1ull); break; }
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}
/* walk_ag_tail on step `keys` / `out` (gathered rows of this step, int4 units at g.dp16 a row); MERGE: the tail block also writes
 * tokens[s][col] = the token of the row's max key (the merge launch's umax over the ranks' slots, the same u64s). */
template <int MERGE>
__device__ __forceinline__ void walk_run_tail(const WalkAg& g, int4* __restrict__ out, unsigned long long* __restrict__ keys, long kpitch,
                                              int S, int* __restrict__ tokens, long tpitch, int col) {
    __shared__ unsigned int s_last, s_seq, s_slot;
    const int tid = threadIdx.x, nt = blockDim.x;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd((unsigned int*)(keys + 1), 1u) == gridDim.x - 1u ? 1u : 0u;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    walk_ag_seq_take(g.seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const int parity = (int)s_slot;
    int4* ps[3];
#pragma unroll
    for (int p = 0; p < 3; ++p) ps[p] = g.peers.scratch[p] + ((size_t)parity * 4 + g.rank) * (size_t)g.slot16;
    for (int k = tid; k < S; k += nt) {
        const unsigned long long kk = __hip_atomic_load(&keys[(long)k * kpitch], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const int4 v = make_int4((int)(unsigned)(kk & 0xffffffffull), (int)(unsigned)(kk >> 32), 0, 0);
#pragma unroll
        for (int p = 0; p < 3; ++p) ps[p][k] = v;
    }
    r4d_ar_handshake<4>(g.peers, g.my_flags, 0, g.rank, 2u * sq, g.drain, g.acq, g.pub);
    for (int k = tid; k < S; k += nt) {
        const unsigned long long kk = __hip_atomic_load(&keys[(long)k * kpitch], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const int4 v = make_int4((int)(unsigned)(kk & 0xffffffffull), (int)(unsigned)(kk >> 32), 0, 0);
        unsigned long long km = 0ull;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int4 u = r == g.rank ? v : g.my_base[((size_t)parity * 4 + r) * (size_t)g.slot16 + k];
            out[(long)k * g.dp16 + r] = u;
            km = walk_umax(km, ((unsigned long long)(unsigned)u.y << 32) | (unsigned long long)(unsigned)u.x);
        }
        if constexpr (MERGE != 0) tokens[(long)k * tpitch + col] = walk_token(km);
    }
}
template <int LE, int SBF, int AG>
__global__ __launch_bounds__(kWalkThreads) __attribute__((amdgpu_waves_per_eu(7))) void dspark_walk_run_kernel(const WalkRunArgs A,
                                                                                                              const WalkAg ag) {
    R4D_IKA_ENTRY();
    __shared__ int sprev[16];
    __shared__ unsigned long long sbest[16 * kWalkWaves];
    __shared__ unsigned s_out;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, nl = lane & 15, h = lane >> 4;
    const int ntile = (A.N + 15) >> 4, S = A.S, steps = A.steps, V = A.V, N = A.N, voff = A.voff;
    const long lpitch = A.lpitch, kpitch = A.kpitch;
    const float* __restrict__ logits = A.logits;
    const int8_t* __restrict__ succ8 = A.succ8;
    const unsigned G = gridDim.x;
    unsigned nb = 0;
    {   /* the walk's fill: every step's 16-byte key slots (the ticket's padding word included) */
        r4d_u32x4* kz = (r4d_u32x4*)A.keys;
        const long slots = (long)steps * A.kplane / 2;
        for (long i = (long)blockIdx.x * kWalkThreads + tid; i < slots; i += (long)G * kWalkThreads) kz[i] = r4d_u32x4{ 0u, 0u, 0u, 0u };
    }
    walk_run_gsync(A.bar, G * ++nb);
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        if (step > 0) walk_run_gsync(A.bar, G * ++nb);
        unsigned long long* keys = A.keys + (long)step * A.kplane;
        for (int g0 = 0; g0 < S; g0 += 16) {
            const int ng = S - g0 < 16 ? S - g0 : 16;
            if (tid < ng) {
                const int s = g0 + tid;
                int p;
                if (step == 0) {
                    p = A.anchor[(long)s * A.astride];
                } else {
                    unsigned long long k = 0ull;
                    if constexpr (AG != 0) {
                        const unsigned long long* pv = A.gath + (long)(step - 1) * A.gplane + (long)s * A.gpitch;
                        for (int w = 0; w < A.world; ++w)
                            k = walk_umax(k, __hip_atomic_load(&pv[2 * w], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
                    } else {
                        k = __hip_atomic_load(&A.keys[(long)(step - 1) * A.kplane + (long)s * kpitch], __ATOMIC_RELAXED,
                                              __HIP_MEMORY_SCOPE_AGENT);
                    }
                    p = walk_token(k);
                    if (blockIdx.x == 0) A.tokens[(long)s * A.tpitch + step - 1] = p;
                }
                sprev[tid] = p;
            }
            __syncthreads();
            r4d_u32x4 af[16];
            {
                const int p = nl < ng ? sprev[nl] : -1;
                const bool ok = p >= 0 && p < V;
                const r4d_u16* pr = A.pred + (long)(ok ? p : 0) * kWmR + 128 * h;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    r4d_u32x4 z = { 0u, 0u, 0u, 0u };
                    if (ok) z = *(const r4d_u32x4*)(pr + 8 * j);
                    af[j] = z;
                }
            }
            unsigned long long best[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) best[i] = 0ull;
            for (int t = blockIdx.x * kWalkWaves + wave; t < ntile; t += gridDim.x * kWalkWaves) {
                const int v = t * 16 + nl;
                const bool vl = v < N;
                const long row = (long)(voff + (vl ? v : 0));
                float lg[8];
                if constexpr (LE != 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int sl = 8 * h + i;
                        lg[i] = (vl && sl < ng) ? logits[(long)((g0 + sl) * steps + step) * lpitch + v] : 0.0f;
                    }
                }
                const int8_t* sr = succ8 + row * kWmR + 128 * h;
                r4d_u32x4 qb[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) qb[j] = *(const r4d_u32x4*)(sr + 16 * j);
                float scv = SBF ? __uint_as_float((uint32_t)((const r4d_u16*)A.sscale)[row] << 16) : ((const float*)A.sscale)[row];
#pragma unroll
                for (int j = 0; j < 8; ++j) asm volatile("" : "+v"(qb[j]));   /* lever WLT's pins (dspark_walk_w8_kernel) */
                asm volatile("" : "+v"(scv));
                walk_v8f c = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t w0 = qb[j >> 1][2 * (j & 1)], w1 = qb[j >> 1][2 * (j & 1) + 1];
                    r4d_u32x4 b;
                    b[0] = walk_pk_i8(w0, 0);
                    b[1] = walk_pk_i8(w0, 2);
                    b[2] = walk_pk_i8(w1, 0);
                    b[3] = walk_pk_i8(w1, 2);
                    c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(walk_v8bf, af[j]), __builtin_bit_cast(walk_v8bf, b), c);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int sl = 8 * h + i;
                    if (vl && sl < ng) {
                        const float l = LE != 0 ? lg[i] : logits[(long)((g0 + sl) * steps + step) * lpitch + v];
                        const float m = scv * c[i];
                        const float sc = l + m;
                        best[i] = walk_umax(best[i], walk_key(sc, voff + v));
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned long long k = best[i];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    const unsigned hi = __shfl_xor((unsigned)(k >> 32), o, 32);
                    const unsigned lo = __shfl_xor((unsigned)(k & 0xffffffffull), o, 32);
                    k = walk_umax(k, ((unsigned long long)hi << 32) | lo);
                }
                if (nl == 0) sbest[(8 * h + i) * kWalkWaves + wave] = k;
            }
            __syncthreads();
            if (tid < ng) {
                unsigned long long k = 0ull;
                for (int w = 0; w < kWalkWaves; ++w) k = walk_umax(k, sbest[tid * kWalkWaves + w]);
                if (k) atomicMax(&keys[(long)(g0 + tid) * kpitch], k);
            }
            __syncthreads();
        }
        if constexpr (AG != 0) {
            int4* out = (int4*)(A.gath + (long)step * A.gplane);
            if (step == steps - 1) walk_run_tail<1>(ag, out, keys, kpitch, S, A.tokens, A.tpitch, steps - 1);
            else walk_run_tail<0>(ag, out, keys, kpitch, S, A.tokens, A.tpitch, 0);
        }
    }
    /* leave: the last block out resets the barrier's words; at AG 0 it also writes the last token (the merge) */
    __threadfence();
    __syncthreads();
    if (tid == 0) s_out = __hip_atomic_fetch_add(A.bar + 1, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == G - 1u ? 1u : 0u;
    __syncthreads();
    if (!s_out) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if constexpr (AG == 0) {
        const unsigned long long* lk = A.keys + (long)(steps - 1) * A.kplane;
        for (int s = tid; s < S; s += kWalkThreads)
            A.tokens[(long)s * A.tpitch + steps - 1] =
                walk_token(__hip_atomic_load(&lk[(long)s * kpitch], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(A.bar, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(A.bar + 1, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}
/* W8S's codes: one wave a row of R = 256 bf16 (8 a lane): amax over the row (a wave max, order-free), scale = amax / 127 (f32,
 * 1 for an all-zero row), q = rint(x / scale) clamped to +-127 (x / scale correctly rounded: no fast-math). */
__global__ __launch_bounds__(256) void dspark_succ_q8_kernel(const r4d_u16* __restrict__ succ, int8_t* __restrict__ q8,
                                                            float* __restrict__ scale, int rows) {
    const int lane = threadIdx.x & 31, row = (int)blockIdx.x * 8 + (int)(threadIdx.x >> 5);
    if (row >= rows) return;
    const r4d_u32x4 w = *(const r4d_u32x4*)(succ + (long)row * kWmR + 8 * lane);
    float x[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2 * i] = __uint_as_float(w[i] << 16);
        x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(x[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
    const float sc = am > 0.0f ? am / 127.0f : 1.0f;
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float q = rintf(x[i] / sc);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        const uint32_t b = (uint32_t)(uint8_t)(int8_t)(int)q;
        if (i < 4) lo |= b << (8 * i); else hi |= b << (8 * (i - 4));
    }
    *(uint2*)(q8 + (long)row * kWmR + 8 * lane) = make_uint2(lo, hi);
    if (lane == 0) scale[row] = sc;
}

/* Lever WSP (DRAFTER track round 84, 22.11.2026; op dspark_walk_part): the WMMA form's step 0 in two launches. Step 0's
 * predecessor is the anchor -- the pass's own input token, known before the head -- so its product pred[anchor] . succ^T need not
 * wait for the logits. PART 1 (dspark_walk_wm_pre_kernel) runs, per 16-column tile, the WMMA form's 16 WMMAs on the same A (the
 * anchors' pred rows, zeros past ng / for an id outside [0, V)) and B (the tile's succ rows) in the same K order, and stores each
 * product C[i] (f32, the accumulator as it leaves the last WMMA) in acc [S, N] at [s][v]; it reads no logits and writes no key.
 * PART 2 (dspark_walk_wm_add_kernel), behind the head, keys score = logits[s * steps][v] + acc[s][v] (the WMMA form's one f32 add,
 * the same two operands) and max-es each sequence's best into keys (pre-zeroed), as the WMMA form's step 0 does. The same C bits,
 * the same add, an order-free max: step 0's keys bit for bit; step 0 writes no token (tokens[s][l - 1] is written from step 1). */
__global__ __launch_bounds__(kWalkThreads) void dspark_walk_wm_pre_kernel(
    const int* __restrict__ anchor, long astride, const r4d_u16* __restrict__ pred, const r4d_u16* __restrict__ succ,
    float* __restrict__ acc, long apitch, float* __restrict__ kz, long kzpitch, int kzrows, int S, int V, int N, int voff) {
    R4D_IKA_ENTRY();
    __shared__ int sprev[16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, nl = lane & 15, h = lane >> 4;
    const int ntile = (N + 15) >> 4;
    /* the walk's key slots (the fill's [kzrows, 4] f32 zeros, the same bytes), when given: one 16-byte store a slot */
    for (int r = blockIdx.x * kWalkThreads + tid; r < kzrows; r += gridDim.x * kWalkThreads)
        *(r4d_u32x4*)(kz + (long)r * kzpitch) = r4d_u32x4{ 0u, 0u, 0u, 0u };
    for (int g0 = 0; g0 < S; g0 += 16) {
        const int ng = S - g0 < 16 ? S - g0 : 16;
        if (tid < ng) sprev[tid] = anchor[(long)(g0 + tid) * astride];
        __syncthreads();
        /* A: this lane's sequence row (nl), its half h, all 16 K-steps (the WMMA form's af) */
        r4d_u32x4 af[16];
        {
            const int p = nl < ng ? sprev[nl] : -1;
            const bool ok = p >= 0 && p < V;
            const r4d_u16* pr = pred + (long)(ok ? p : 0) * kWmR + 128 * h;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                r4d_u32x4 z = { 0u, 0u, 0u, 0u };
                if (ok) z = *(const r4d_u32x4*)(pr + 8 * j);
                af[j] = z;
            }
        }
        for (int t = blockIdx.x * kWalkWaves + wave; t < ntile; t += gridDim.x * kWalkWaves) {
            const int v = t * 16 + nl;
            const bool vl = v < N;
            const r4d_u16* sr = succ + (long)(voff + (vl ? v : 0)) * kWmR + 128 * h;
            r4d_u32x4 bf[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) bf[j] = *(const r4d_u32x4*)(sr + 8 * j);
            walk_v8f c = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
            for (int j = 0; j < 16; ++j)
                c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(walk_v8bf, af[j]), __builtin_bit_cast(walk_v8bf, bf[j]), c);
            /* D lane L: column (vocabulary) L % 16, rows (sequences) 8 (L / 16) + i */
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int sl = 8 * h + i;
                if (vl && sl < ng) acc[(long)(g0 + sl) * apitch + v] = c[i];
            }
        }
        __syncthreads();   /* sprev is the next group's */
    }
}

/* PART 2: a thread a column of the shard, every sequence of a 16-group from registers (its logits and its product loaded first),
 * each sequence's best by a wave max, then the block's, then one atomicMax a (block, sequence): the WMMA form's keys. */
__global__ __launch_bounds__(kWalkThreads) void dspark_walk_wm_add_kernel(
    const float* __restrict__ logits, long lpitch, const float* __restrict__ acc, long apitch,
    unsigned long long* __restrict__ keys, long kpitch, int S, int steps, int N, int voff) { R4D_IKA_ENTRY();
    __shared__ unsigned long long sbest[16 * kWalkWaves];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int v = blockIdx.x * kWalkThreads + tid;
    const bool vl = v < N;
    for (int g0 = 0; g0 < S; g0 += 16) {
        const int ng = S - g0 < 16 ? S - g0 : 16;
        float lg[16], ac[16];
#pragma unroll
        for (int sl = 0; sl < 16; ++sl) {
            const bool on = vl && sl < ng;
            lg[sl] = on ? logits[(long)((g0 + sl) * steps) * lpitch + v] : 0.0f;
            ac[sl] = on ? acc[(long)(g0 + sl) * apitch + v] : 0.0f;
        }
#pragma unroll
        for (int sl = 0; sl < 16; ++sl) {
            if (sl < ng) {
                unsigned long long k = 0ull;
                if (vl) k = walk_key(lg[sl] + ac[sl], voff + v);
                k = walk_wave_max(k);
                if (lane == 0) sbest[sl * kWalkWaves + wave] = k;
            }
        }
        __syncthreads();
        if (tid < ng) {
            unsigned long long k = 0ull;
            for (int w = 0; w < kWalkWaves; ++w) k = walk_umax(k, sbest[tid * kWalkWaves + w]);
            if (k) atomicMax(&keys[(long)(g0 + tid) * kpitch], k);
        }
        __syncthreads();
    }
}

}  // namespace

/* ------------------------------------------------------------------ plugin entry */
static int g_walk_seqs = 0;   /* bench hook (DRAFTER track): 0 the rule, 8 / 16 pinned */
extern "C" void r4d_walk_seqs(int n) { g_walk_seqs = n == 8 || n == 16 ? n : 0; }
/* RADIANCE_DS41_WALK_WM=1 (DRAFTER track, rule B): form 0 calls at R 256 take dspark_walk_wm_kernel; bench hook r4d_walk_wm. */
static int walk_wm_env() {
    const char* v = std::getenv("RADIANCE_DS41_WALK_WM");
    const int on = v && *v == '1' && !v[1];
    if (on) std::fprintf(stderr, "radiance: libr4d: dspark_walk_step takes the WMMA form at R 256 (RADIANCE_DS41_WALK_WM=1: rule B, the drafter's own reference)\n");
    return on;
}
static int g_walk_wm = walk_wm_env();
extern "C" void r4d_walk_wm(int on) { g_walk_wm = on ? 1 : 0; }
/* Lever WKG (DRAFTER track round 60): the WMMA form's issue -- RADIANCE_DS41_WALK_GEO=<le><pf><tpw> at start (three digits, e.g.
 * "114": logits early, next-tile prefetch, 4 tiles a wave); unset = "004" = the form as before. The tokens are the same bits
 * at every value (dspark_walk_wm_kernel's WKG note); bench hook r4d_walk_geo. */
static int g_walk_le = 0, g_walk_pf = 0, g_walk_tpw = 4;
static int walk_geo_env() {
    const char* v = std::getenv("RADIANCE_DS41_WALK_GEO");
    if (!v || !*v) return 0;
    if (std::strlen(v) == 3 && (v[0] == '0' || v[0] == '1') && (v[1] == '0' || v[1] == '1') && v[2] >= '1' && v[2] <= '8') {
        g_walk_le = v[0] - '0'; g_walk_pf = v[1] - '0'; g_walk_tpw = v[2] - '0';
        std::fprintf(stderr, "radiance: libr4d: dspark_walk_step's WMMA form: logits early %d, next-tile prefetch %d, %d tiles a wave "
                             "(RADIANCE_DS41_WALK_GEO=%s, lever WKG: the same tokens)\n", g_walk_le, g_walk_pf, g_walk_tpw, v);
        return 1;
    }
    std::fprintf(stderr, "radiance: libr4d: RADIANCE_DS41_WALK_GEO=%s is not <0|1><0|1><1..8>: the form as before\n", v);
    return 0;
}
static int g_walk_geo = walk_geo_env();
extern "C" void r4d_walk_geo(int le, int pf, int tpw) {
    g_walk_le = le ? 1 : 0; g_walk_pf = pf ? 1 : 0; g_walk_tpw = tpw >= 1 && tpw <= 8 ? tpw : 4;
}
/* DRAFTER round 111: the walk's geometry IN PROCESS (fn4 drafter_bf's tens, r4d_ds41_ggml.hip): 0 = as loaded (RADIANCE_DS41_WALK_GEO /
 * the bench hook), 1 = 004 (the served form), 2 = 104 (lever WKG: logits early; the same tokens at every geometry). */
static int g_walk_geo_sw = 0;
enum { WK_LOGITS = 0, WK_ANCHOR, WK_PREV, WK_PRED, WK_SUCC, WK_KEYS, WK_TOKENS, WK_SUCC8, WK_SSCALE };
/* Lever W8S (round 111): RADIANCE_DS41_WALK_W8=1 at load (bench hook r4d_walk_w8): a WMMA-form call that ALSO carries succ's
 * int8 codes [>= voff + N, 256] i8 and their row scales [>= voff + N] f32 or bf16 (operands 7 / 8; a dspark_walk_step_ag_w8 call
 * (lever W1P, round 145): operands 8 / 9, behind the gathered rows) takes dspark_walk_w8_kernel; without them, or off, the bf16
 * form as before. */
static int walk_w8_env() {
    const char* v = std::getenv("RADIANCE_DS41_WALK_W8");
    return v && v[0] == '1' && !v[1];
}
static int g_walk_w8 = walk_w8_env();
extern "C" void r4d_walk_w8(int on) { g_walk_w8 = on ? 1 : 0; }
/* fn4 drafter_bf + 10 G + 100 W (r4d_ds41_ggml.hip): G the geometry switch above, W = W8S on (1) / as loaded (0). */
static int g_walk_w8_sw = 0;
extern "C" void r4d_walk_fn4(int geo, int w8) { g_walk_geo_sw = geo >= 0 && geo <= 2 ? geo : 0; g_walk_w8_sw = w8 ? 1 : 0; }
extern "C" int r4d_walk_fn4_get() { return 10 * g_walk_geo_sw + 100 * g_walk_w8_sw; }
/* W8S's codes from succ's bf16 rows [rows, 256] (bench / load-time): q8 [rows, 256] i8, scale [rows] f32. */
extern "C" int r4d_walk_succ_q8(const void* succ, void* q8, void* scale, int rows, RadStream stream) {
    if (!succ || !q8 || !scale || rows < 1 || ((uintptr_t)succ & 15) || ((uintptr_t)q8 & 7)) return R4D_NO(RAD_E_INVAL);
    hipLaunchKernelGGL(dspark_succ_q8_kernel, dim3((unsigned)((rows + 7) / 8)), dim3(256), 0, (hipStream_t)stream,
                       (const r4d_u16*)succ, (int8_t*)q8, (float*)scale, rows);
    return R4D_RAW((int)hipGetLastError());
}

/* An f32 [rows, 2 * width] plane read as [rows, width] u64 (a key slot is two of them): its row pitch in u64,
 * or -1. */
static long long wk_u64_plane(const RadTensor* t, long long rows, long long width) {
    if (!t || !t->data || t->dtype != RAD_F32 || t->rank != 2) return -1;
    if (t->shape[0] < rows || t->shape[1] < 2 * width) return -1;
    const long long p = r4d_row_pitch(t);
    if (p < 2 * width || (p & 1) || ((uintptr_t)t->data & 7)) return -1;
    return p / 2;
}

/* `ag` null: op dspark_walk_step. Not null (lever W1P, op dspark_walk_step_ag through r4d_ds41_walk_ag_launch): a scoring step in
 * the WMMA form whose last block also gathers the keys (the WMMA form at R 256 only, world 4, step < steps; else refused). */
static int walk_step_launch(const RadArgs* a, RadStream stream, WalkAg* ag) {
    const RadTensor* logits = r4d_opt(a, WK_LOGITS);
    const RadTensor* anchor = r4d_opt(a, WK_ANCHOR);
    const RadTensor* prev = r4d_opt(a, WK_PREV);
    const RadTensor* pred = r4d_opt(a, WK_PRED);
    const RadTensor* succ = r4d_opt(a, WK_SUCC);
    const RadTensor* keys = r4d_opt(a, WK_KEYS);
    const RadTensor* tokens = r4d_opt(a, WK_TOKENS);
    if (!logits || !anchor || !pred || !succ || !tokens) return R4D_NO(RAD_E_INVAL);

    const long long step = r4d_geti_or(a, "step", -1), steps = r4d_geti_or(a, "steps", 0);
    const long long R = r4d_geti_or(a, "rank", 0), V = r4d_geti_or(a, "n_vocab", 0);
    const long long N = r4d_geti_or(a, "N", 0), voff = r4d_geti_or(a, "vocab_off", 0);
    const long long world = r4d_geti_or(a, "world", 1), astride = r4d_geti_or(a, "anchor_stride", 1);
    /* form 0: a thread reads its own succ row (16-byte pieces); 1: the block's rows staged through LDS as whole lines
     * (lever W1b). The same fma chain a id, the same bits. */
    const long long form = r4d_geti_or(a, "form", 0);
    if (form < 0 || form > 1) return R4D_NO(RAD_E_INVAL);
    if (steps < 1 || steps > INT_MAX || step < 0 || step > steps || R < 32 || R > kWalkMaxRank || R % 32 ||
        V < 1 || V > INT_MAX - 1 || N < 0 || voff < 0 || voff + N > V || world < 1 || world > 64 || astride < 1)
        return R4D_NO(RAD_E_INVAL);

    if (tokens->dtype != RAD_I32 || tokens->rank != 2 || tokens->shape[1] < steps) return R4D_NO(RAD_E_SHAPE);
    const long long S = tokens->shape[0], tpitch = r4d_row_pitch(tokens);
    if (S < 1 || S > INT_MAX / steps || tpitch < steps) return R4D_NO(RAD_E_SHAPE);
    if (anchor->dtype != RAD_I32 || !r4d_contig(anchor) || r4d_numel(anchor) < (S - 1) * astride + 1)
        return R4D_NO(RAD_E_SHAPE);
    if (pred->dtype != RAD_BF16 || succ->dtype != RAD_BF16 || !r4d_contig(pred) || !r4d_contig(succ) ||
        r4d_numel(pred) < V * R || r4d_numel(succ) < V * R || ((uintptr_t)succ->data & 15))
        return R4D_NO(RAD_E_SHAPE);
    long long ppitch = 0, kpitch = 0, lpitch = 0;
    if (step > 0 && (ppitch = wk_u64_plane(prev, S, 2 * world)) < 0) return R4D_NO(RAD_E_SHAPE);
    if (step < steps) {
        if ((kpitch = wk_u64_plane(keys, S, 2)) < 0) return R4D_NO(RAD_E_SHAPE);
        if (logits->dtype != RAD_F32 || logits->rank != 2 || logits->shape[0] < S * steps ||
            logits->shape[1] < N || (lpitch = r4d_row_pitch(logits)) < N || lpitch < 1)
            return R4D_NO(RAD_E_SHAPE);
    }
    /* A rank whose shard is empty still merges and writes the tokens: one block. */
    const unsigned blocks = step < steps && N > 0 ? (unsigned)((N + kWalkThreads - 1) / kWalkThreads) : 1u;
    const float* lg = (const float*)logits->data;
    const unsigned long long* pv = step > 0 ? (const unsigned long long*)prev->data : nullptr;
    unsigned long long* ks = step < steps ? (unsigned long long*)keys->data : nullptr;
    if (ag) {   /* lever W1P: the gathered rows [S, 4 * 4] f32 (16-byte slots), whole 16-byte words a row */
        if (!(g_walk_wm && form == 0 && R == kWmR)) return R4D_NO(RAD_E_UNSUPPORTED);
        if (world != 4 || step >= steps) return R4D_NO(RAD_E_INVAL);
        const RadTensor* gath = r4d_opt(a, WK_TOKENS + 1);
        if (!gath || !gath->data || gath->dtype != RAD_F32 || gath->rank != 2 || gath->shape[0] < S || gath->shape[1] < 16 ||
            ((uintptr_t)gath->data & 15))
            return R4D_NO(RAD_E_SHAPE);
        const long long gp = r4d_row_pitch(gath);
        if (gp < 16 || (gp & 3) || gp / 4 > INT_MAX) return R4D_NO(RAD_E_SHAPE);
        ag->out = (int4*)gath->data;
        ag->dp16 = (int)(gp / 4);
    }
    /* DRAFTER track 18.11.2026: passes of 16 sequences (bench hook r4d_walk_seqs pins 8 / 16; each sequence's chain is the same,
     * so the same bits); the rule keeps 8 */
    if (g_walk_wm && form == 0 && R == kWmR) {
        (void)g_walk_geo;
        const int tpw = g_walk_geo_sw ? 4 : g_walk_tpw;
        const int wle = g_walk_geo_sw ? g_walk_geo_sw - 1 : g_walk_le, wpf = g_walk_geo_sw ? 0 : g_walk_pf;
        const unsigned wb = step < steps && N > 0 ? (unsigned)(((N + 15) / 16 + kWalkWaves * tpw - 1) / (kWalkWaves * tpw)) : 1u;
        /* lever W8S: the codes / scales follow the op's own operands (7 / 8; 8 / 9 behind an AG call's gathered rows) */
        const int i8op = ag ? WK_TOKENS + 2 : WK_SUCC8;
        const RadTensor* s8 = (g_walk_w8 || g_walk_w8_sw) && a->n_t > i8op + 1 ? r4d_opt(a, i8op) : nullptr;
        const RadTensor* ss = s8 ? r4d_opt(a, i8op + 1) : nullptr;
        if (s8 && ss && s8->data && ss->data) {   /* lever W8S */
            if (s8->dtype != RAD_I8 || (ss->dtype != RAD_F32 && ss->dtype != RAD_BF16) || !r4d_contig(s8) || !r4d_contig(ss) ||
                r4d_numel(s8) < (voff + N) * R || r4d_numel(ss) < voff + N || ((uintptr_t)s8->data & 15))
                return R4D_NO(RAD_E_SHAPE);
#define WK_W8(le, sb, g) hipLaunchKernelGGL((dspark_walk_w8_kernel<le, sb, g>), dim3(wb), dim3(kWalkThreads), 0, (hipStream_t)stream, \
                           lg, (long)lpitch, (const int*)anchor->data, (long)astride, pv, (long)ppitch, (int)world, \
                           (const r4d_u16*)pred->data, (const int8_t*)s8->data, (const void*)ss->data, ks, (long)kpitch, \
                           (int*)tokens->data, (long)tpitch, (int)S, (int)step, (int)steps, (int)V, (int)N, (int)voff, \
                           ag ? *ag : WalkAg{})
            const int sbf = ss->dtype == RAD_BF16;
            if (ag) {   /* lever W1P on W8S: the same scoring form, then the tail */
                if (wle && sbf) WK_W8(1, 1, 1);
                else if (wle) WK_W8(1, 0, 1);
                else if (sbf) WK_W8(0, 1, 1);
                else WK_W8(0, 0, 1);
            } else if (wle && sbf) WK_W8(1, 1, 0);
            else if (wle) WK_W8(1, 0, 0);
            else if (sbf) WK_W8(0, 1, 0);
            else WK_W8(0, 0, 0);
#undef WK_W8
            return R4D_RAW((int)hipGetLastError());
        }
#define WK_WM(le, pf, g) hipLaunchKernelGGL((dspark_walk_wm_kernel<le, pf, g>), dim3(wb), dim3(kWalkThreads), 0, (hipStream_t)stream, \
                           lg, (long)lpitch, (const int*)anchor->data, (long)astride, pv, (long)ppitch, (int)world, \
                           (const r4d_u16*)pred->data, (const r4d_u16*)succ->data, ks, (long)kpitch, \
                           (int*)tokens->data, (long)tpitch, (int)S, (int)step, (int)steps, (int)V, (int)N, (int)voff, \
                           ag ? *ag : WalkAg{})
        if (ag) {   /* lever W1P: the same scoring form, then the tail */
            if (wle && wpf) WK_WM(1, 1, 1);
            else if (wle) WK_WM(1, 0, 1);
            else if (wpf) WK_WM(0, 1, 1);
            else WK_WM(0, 0, 1);
        } else if (wle && wpf) WK_WM(1, 1, 0);
        else if (wle) WK_WM(1, 0, 0);
        else if (wpf) WK_WM(0, 1, 0);
        else WK_WM(0, 0, 0);
#undef WK_WM
        return R4D_RAW((int)hipGetLastError());
    }
    const int seqs = g_walk_seqs > 0 ? g_walk_seqs : kWalkSeqs;   /* passes of 16: -10 % at S 16, +32 % at S 32 (wbench): pin only */
    if (seqs == 16) {
        if (form == 1 && R <= kStageMaxRank)
            hipLaunchKernelGGL((dspark_walk_step_kernel<true, 16>), dim3(blocks), dim3(kWalkThreads), 0, (hipStream_t)stream,
                               lg, (long)lpitch, (const int*)anchor->data, (long)astride, pv, (long)ppitch, (int)world,
                               (const r4d_u16*)pred->data, (const r4d_u16*)succ->data, ks, (long)kpitch,
                               (int*)tokens->data, (long)tpitch, (int)S, (int)step, (int)steps, (int)R, (int)V, (int)N,
                               (int)voff);
        else
            hipLaunchKernelGGL((dspark_walk_step_kernel<false, 16>), dim3(blocks), dim3(kWalkThreads), 0, (hipStream_t)stream,
                               lg, (long)lpitch, (const int*)anchor->data, (long)astride, pv, (long)ppitch, (int)world,
                               (const r4d_u16*)pred->data, (const r4d_u16*)succ->data, ks, (long)kpitch,
                               (int*)tokens->data, (long)tpitch, (int)S, (int)step, (int)steps, (int)R, (int)V, (int)N,
                               (int)voff);
        return R4D_RAW((int)hipGetLastError());
    }
    /* form 1 holds the predecessor rows of a rank up to 256 (DeepSeek-V4.1's); past it form 0 runs, the same bits */
    if (form == 1 && R <= kStageMaxRank)
        hipLaunchKernelGGL(dspark_walk_step_kernel<true>, dim3(blocks), dim3(kWalkThreads), 0, (hipStream_t)stream,
                           lg, (long)lpitch, (const int*)anchor->data, (long)astride, pv, (long)ppitch, (int)world,
                           (const r4d_u16*)pred->data, (const r4d_u16*)succ->data, ks, (long)kpitch,
                           (int*)tokens->data, (long)tpitch, (int)S, (int)step, (int)steps, (int)R, (int)V, (int)N,
                           (int)voff);
    else
        hipLaunchKernelGGL(dspark_walk_step_kernel<false>, dim3(blocks), dim3(kWalkThreads), 0, (hipStream_t)stream,
                           lg, (long)lpitch, (const int*)anchor->data, (long)astride, pv, (long)ppitch, (int)world,
                           (const r4d_u16*)pred->data, (const r4d_u16*)succ->data, ks, (long)kpitch,
                           (int*)tokens->data, (long)tpitch, (int)S, (int)step, (int)steps, (int)R, (int)V, (int)N,
                           (int)voff);
    return R4D_RAW((int)hipGetLastError());
}

extern "C" int r4d_rad_dspark_walk_step(const RadArgs* a, RadStream stream) { return walk_step_launch(a, stream, nullptr); }

/* Lever W1P (op dspark_walk_step_ag, its entry r4d_rad_dspark_walk_step_ag_4rank in r4d_ar_entry.hip, which owns the instance): one
 * scoring step of the WMMA walk whose last block gathers the keys over the instance's buffers (WalkAg above). `ps` / `pf`: the three
 * peers' scratch and flags in ascending global rank without `rank`; `slot16` the instance's slot stride in 16-byte words. */
extern "C" int r4d_ds41_walk_ag_launch(const RadArgs* a, RadStream stream, const long* ps, const long* pf, long my_scratch,
                                       long my_flags, long seq_ctrs, long slot16, int rank, int drain, int acq, int pub) {
    if (!ps || !pf || !my_scratch || !my_flags || !seq_ctrs || rank < 0 || rank > 3 || slot16 < 1 || slot16 > INT_MAX)
        return R4D_NO(RAD_E_INVAL);
    const RadTensor* tokens = r4d_opt(a, WK_TOKENS);
    if (!tokens || tokens->rank != 2 || tokens->shape[0] > slot16) return R4D_NO(RAD_E_SHAPE);   /* S slots a source */
    WalkAg g{};
    for (int i = 0; i < 3; ++i) {
        if (!ps[i] || !pf[i]) return R4D_NO(RAD_E_INVAL);
        g.peers.scratch[i] = (int4*)ps[i];
        g.peers.flags[i] = (unsigned int*)pf[i];
        g.peers.rank[i] = i < rank ? i : i + 1;
    }
    g.my_base = (const int4*)my_scratch;
    g.my_flags = (unsigned int*)my_flags;
    g.seq_ctrs = (unsigned int*)seq_ctrs;
    g.slot16 = (int)slot16;
    g.rank = rank;
    g.drain = drain;
    g.acq = acq;
    g.pub = pub;
    return walk_step_launch(a, stream, &g);
}

/* Lever WRP (DRAFTER track round 173): op dspark_walk_run (dspark_walk_run_kernel's note). Operands in schema order: logits [M *
 * steps, N] f32, anchor, pred / succ [n_vocab, 256] bf16 (succ for the shape only: the W8S form reads the codes), keys [steps * wseqs,
 * 4] f32 (every step's slots: zeroed by the launch), tokens [M, steps] i32, gath [steps * wseqs, 4 * world] f32 (world 4: every step's
 * gathered rows; world 1: unread), succ8 [n_vocab, 256] i8, sscale [n_vocab, 1] bf16 / f32. Served only in the W8S WMMA form
 * (RADIANCE_DS41_WALK_WM=1, the W8S switch on, rank 256), else refused. The grid: the step launches' (RADIANCE_DS41_WALK_GEO's tiles a
 * wave), clamped to the resident bound (occupancy x processors); bench hook r4d_walk_run_grid pins a smaller one (the keys do not
 * depend on it). */
enum { WR_LOGITS = 0, WR_ANCHOR, WR_PRED, WR_SUCC, WR_KEYS, WR_TOKENS, WR_GATH, WR_SUCC8, WR_SSCALE };
/* RADIANCE_DS41_WALK_RUN_GRID=<blocks> at load pins the grid smaller (r4d_selftest's one-card four-rank check: four persistent grids
 * must fit one card together); unset = the step launches' grid */
static int walk_run_grid_env() {
    const char* v = std::getenv("RADIANCE_DS41_WALK_RUN_GRID");
    const int g = v && *v ? std::atoi(v) : 0;
    if (g > 0) std::fprintf(stderr, "radiance: libr4d: dspark_walk_run's grid pinned to %d blocks (RADIANCE_DS41_WALK_RUN_GRID; the same keys)\n", g);
    return g > 0 ? g : 0;
}
static int g_walk_run_grid = walk_run_grid_env();
extern "C" void r4d_walk_run_grid(int g) { g_walk_run_grid = g > 0 ? g : 0; }
extern "C" long long r4d_ds41_walk_run_errors(void) {
    unsigned long long v = 0;
    (void)hipMemcpyFromSymbol(&v, HIP_SYMBOL(g_walk_run_err), sizeof v);
    return (long long)v;
}
static std::atomic<long long> g_walk_runs{0};
extern "C" long long r4d_ds41_walk_runs(void) { return g_walk_runs.load(std::memory_order_relaxed); }
/* the grid barrier's words: one 64-byte set an instance (r4d_ds41_walk_run_words(dev, false)); a call with none (a bench) takes the
 * device's spare set (set 0) */
static std::mutex g_walk_run_mu;
static std::map<int, std::pair<unsigned*, int>> g_walk_run_blocks;
extern "C" unsigned* r4d_ds41_walk_run_words(int dev, int spare) {
    constexpr int kSets = 64, kStride = 16;
    std::lock_guard<std::mutex> lk(g_walk_run_mu);
    auto& b = g_walk_run_blocks[dev];
    if (!b.first) {
        void* q = nullptr;
        if (hipMalloc(&q, (size_t)kSets * kStride * sizeof(unsigned)) != hipSuccess) return nullptr;
        if (hipMemset(q, 0, (size_t)kSets * kStride * sizeof(unsigned)) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
            (void)hipFree(q);
            return nullptr;
        }
        b.first = (unsigned*)q;
        b.second = 1;
    }
    if (spare) return b.first;
    if (b.second >= kSets) return nullptr;
    return b.first + (size_t)(b.second++) * kStride;
}
template <int LE, int SBF, int AG>
static int walk_run_cap() {
    static std::mutex mu;
    static std::map<int, int> caps;
    int dev = 0;
    (void)hipGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    auto it = caps.find(dev);
    if (it != caps.end()) return it->second;
    int per = 0, mp = 0;
    if (hipDeviceGetAttribute(&mp, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) mp = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, dspark_walk_run_kernel<LE, SBF, AG>, kWalkThreads, 0) != hipSuccess) per = 0;
    return caps[dev] = per * mp;
}
static int walk_run_launch(const RadArgs* a, RadStream stream, WalkAg* ag, unsigned* bar) {
    const RadTensor* logits = r4d_opt(a, WR_LOGITS);
    const RadTensor* anchor = r4d_opt(a, WR_ANCHOR);
    const RadTensor* pred = r4d_opt(a, WR_PRED);
    const RadTensor* keys = r4d_opt(a, WR_KEYS);
    const RadTensor* tokens = r4d_opt(a, WR_TOKENS);
    const RadTensor* gath = r4d_opt(a, WR_GATH);
    const RadTensor* s8 = a->n_t > WR_SSCALE ? r4d_opt(a, WR_SUCC8) : nullptr;
    const RadTensor* ss = a->n_t > WR_SSCALE ? r4d_opt(a, WR_SSCALE) : nullptr;
    if (!logits || !anchor || !pred || !keys || !tokens || !s8 || !ss || !bar || !logits->data || !keys->data || !s8->data || !ss->data)
        return R4D_NO(RAD_E_INVAL);
    if (!(g_walk_wm && (g_walk_w8 || g_walk_w8_sw))) return R4D_NO(RAD_E_UNSUPPORTED);   /* the W8S WMMA form only */
    const long long steps = r4d_geti_or(a, "steps", 0), R = r4d_geti_or(a, "rank", 0), V = r4d_geti_or(a, "n_vocab", 0);
    const long long N = r4d_geti_or(a, "N", 0), voff = r4d_geti_or(a, "vocab_off", 0), world = r4d_geti_or(a, "world", 1);
    const long long astride = r4d_geti_or(a, "anchor_stride", 1), wseqs = r4d_geti_or(a, "wseqs", 0);
    if (R != kWmR || steps < 1 || steps > 64 || V < 1 || V > INT_MAX - 1 || N < 1 || voff < 0 || voff + N > V || astride < 1)
        return R4D_NO(RAD_E_INVAL);
    if ((ag != nullptr) != (world == 4) || (!ag && world != 1)) return R4D_NO(RAD_E_INVAL);
    if (tokens->dtype != RAD_I32 || tokens->rank != 2 || tokens->shape[1] < steps) return R4D_NO(RAD_E_SHAPE);
    const long long S = tokens->shape[0], tpitch = r4d_row_pitch(tokens);
    if (S < 1 || S > wseqs || S > INT_MAX / steps || tpitch < steps) return R4D_NO(RAD_E_SHAPE);
    if (anchor->dtype != RAD_I32 || !r4d_contig(anchor) || r4d_numel(anchor) < (S - 1) * astride + 1) return R4D_NO(RAD_E_SHAPE);
    if (pred->dtype != RAD_BF16 || !r4d_contig(pred) || r4d_numel(pred) < V * R) return R4D_NO(RAD_E_SHAPE);
    if (s8->dtype != RAD_I8 || (ss->dtype != RAD_F32 && ss->dtype != RAD_BF16) || !r4d_contig(s8) || !r4d_contig(ss) ||
        r4d_numel(s8) < (voff + N) * R || r4d_numel(ss) < voff + N || ((uintptr_t)s8->data & 15))
        return R4D_NO(RAD_E_SHAPE);
    const long long kp = wk_u64_plane(keys, steps * wseqs, 2);
    if (kp < 0 || ((uintptr_t)keys->data & 15) || (kp & 1)) return R4D_NO(RAD_E_SHAPE);
    long long lpitch = 0;
    if (logits->dtype != RAD_F32 || logits->rank != 2 || logits->shape[0] < S * steps || logits->shape[1] < N ||
        (lpitch = r4d_row_pitch(logits)) < N)
        return R4D_NO(RAD_E_SHAPE);
    WalkRunArgs A{};
    A.logits = (const float*)logits->data; A.lpitch = (long)lpitch;
    A.anchor = (const int*)anchor->data; A.astride = (long)astride;
    A.pred = (const r4d_u16*)pred->data; A.succ8 = (const int8_t*)s8->data; A.sscale = ss->data;
    A.keys = (unsigned long long*)keys->data; A.kpitch = (long)kp; A.kplane = (long)(wseqs * kp);
    A.tokens = (int*)tokens->data; A.tpitch = (long)tpitch;
    A.bar = bar;
    A.S = (int)S; A.steps = (int)steps; A.V = (int)V; A.N = (int)N; A.voff = (int)voff; A.world = (int)world;
    if (ag) {
        if (!gath || !gath->data || ((uintptr_t)gath->data & 15)) return R4D_NO(RAD_E_SHAPE);
        const long long gp = wk_u64_plane(gath, steps * wseqs, 2 * world);
        if (gp < 0 || (gp & 1) || S > ag->slot16) return R4D_NO(RAD_E_SHAPE);
        A.gath = (unsigned long long*)gath->data; A.gpitch = (long)gp; A.gplane = (long)(wseqs * gp);
        ag->out = (int4*)gath->data;   /* unread by the run kernel's tails: each step places at its own plane */
        ag->dp16 = (int)(gp / 2);
    }
    const int tpw = g_walk_geo_sw ? 4 : g_walk_tpw;
    const int wle = g_walk_geo_sw ? g_walk_geo_sw - 1 : g_walk_le;
    const int sbf = ss->dtype == RAD_BF16;
    const unsigned wb = (unsigned)(((N + 15) / 16 + kWalkWaves * tpw - 1) / (kWalkWaves * tpw));
#define WR_GO(le, sb, g) do {                                                                                                     \
        const int cap = walk_run_cap<le, sb, g>();                                                                                \
        unsigned G = g_walk_run_grid > 0 ? std::min(wb, (unsigned)g_walk_run_grid) : wb;                                          \
        if (cap < 1) return R4D_NO(RAD_E_UNSUPPORTED);                                                                            \
        if (G > (unsigned)cap) G = (unsigned)cap;                                                                                 \
        hipLaunchKernelGGL((dspark_walk_run_kernel<le, sb, g>), dim3(G), dim3(kWalkThreads), 0, (hipStream_t)stream, A,          \
                           ag ? *ag : WalkAg{});                                                                                  \
    } while (0)
    if (ag) {
        if (wle && sbf) WR_GO(1, 1, 1); else if (wle) WR_GO(1, 0, 1); else if (sbf) WR_GO(0, 1, 1); else WR_GO(0, 0, 1);
    } else {
        if (wle && sbf) WR_GO(1, 1, 0); else if (wle) WR_GO(1, 0, 0); else if (sbf) WR_GO(0, 1, 0); else WR_GO(0, 0, 0);
    }
#undef WR_GO
    g_walk_runs.fetch_add(1, std::memory_order_relaxed);
    return R4D_RAW((int)hipGetLastError());
}
/* world 1 (a bench / r4d_selftest): the device's spare barrier words */
extern "C" int r4d_ds41_walk_run1(const RadArgs* a, RadStream stream) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return R4D_NO(RAD_E_DEVICE);
    return walk_run_launch(a, stream, nullptr, r4d_ds41_walk_run_words(dev, 1));
}
/* world 4 (op dspark_walk_run_ag_w8, its entry r4d_rad_dspark_walk_run_4rank in r4d_ar_entry.hip): W1P's peers as
 * r4d_ds41_walk_ag_launch takes them, + the instance's barrier words */
extern "C" int r4d_ds41_walk_run_launch(const RadArgs* a, RadStream stream, const long* ps, const long* pf, long my_scratch,
                                        long my_flags, long seq_ctrs, long slot16, int rank, int drain, int acq, int pub, unsigned* bar) {
    if (!ps || !pf || !my_scratch || !my_flags || !seq_ctrs || rank < 0 || rank > 3 || slot16 < 1 || slot16 > INT_MAX || !bar)
        return R4D_NO(RAD_E_INVAL);
    WalkAg g{};
    for (int i = 0; i < 3; ++i) {
        if (!ps[i] || !pf[i]) return R4D_NO(RAD_E_INVAL);
        g.peers.scratch[i] = (int4*)ps[i];
        g.peers.flags[i] = (unsigned int*)pf[i];
        g.peers.rank[i] = i < rank ? i : i + 1;
    }
    g.my_base = (const int4*)my_scratch;
    g.my_flags = (unsigned int*)my_flags;
    g.seq_ctrs = (unsigned int*)seq_ctrs;
    g.slot16 = (int)slot16;
    g.rank = rank;
    g.drain = drain;
    g.acq = acq;
    g.pub = pub;
    return walk_run_launch(a, stream, &g, bar);
}

/* Lever WSP (DRAFTER track round 84): op dspark_walk_part, the WMMA form's step 0 in two parts (the kernels' note above).
 * part 1: anchor, pred, succ -> acc [M, >= N] f32 (the products of step 0) and, when keys is given, zeros in its [rows, 4] f32
 * slots (the walk's fill, the same bytes: one launch fewer); part 2: logits, acc -> keys (step 0's keys, the slots pre-zeroed). Only the WMMA form (rank 256) has parts; with RADIANCE_DS41_WALK_WM off the op is refused (its step 0
 * would not be the steps' form). */
enum { WP_LOGITS = 0, WP_ANCHOR, WP_PRED, WP_SUCC, WP_ACC, WP_KEYS };
extern "C" int r4d_rad_dspark_walk_part(const RadArgs* a, RadStream stream) {
    const RadTensor* logits = r4d_opt(a, WP_LOGITS);
    const RadTensor* anchor = r4d_opt(a, WP_ANCHOR);
    const RadTensor* pred = r4d_opt(a, WP_PRED);
    const RadTensor* succ = r4d_opt(a, WP_SUCC);
    const RadTensor* acc = r4d_opt(a, WP_ACC);
    const RadTensor* keys = r4d_opt(a, WP_KEYS);
    const long long part = r4d_geti_or(a, "part", 0), steps = r4d_geti_or(a, "steps", 0);
    const long long R = r4d_geti_or(a, "rank", 0), V = r4d_geti_or(a, "n_vocab", 0);
    const long long N = r4d_geti_or(a, "N", 0), voff = r4d_geti_or(a, "vocab_off", 0);
    const long long astride = r4d_geti_or(a, "anchor_stride", 1);
    if ((part != 1 && part != 2) || R != kWmR || steps < 1 || steps > INT_MAX || V < 1 || V > INT_MAX - 1 || N < 1 || voff < 0 ||
        voff + N > V || astride < 1)
        return R4D_NO(RAD_E_INVAL);
    if (!g_walk_wm) return R4D_NO(RAD_E_UNSUPPORTED);
    if (!acc || !acc->data || acc->dtype != RAD_F32 || acc->rank != 2 || acc->shape[1] < N) return R4D_NO(RAD_E_SHAPE);
    const long long S = acc->shape[0], apitch = r4d_row_pitch(acc);
    if (S < 1 || S > INT_MAX / steps || apitch < N) return R4D_NO(RAD_E_SHAPE);
    if (part == 1) {
        if (!anchor || !pred || !succ || !anchor->data || !pred->data || !succ->data) return R4D_NO(RAD_E_INVAL);
        if (anchor->dtype != RAD_I32 || !r4d_contig(anchor) || r4d_numel(anchor) < (S - 1) * astride + 1) return R4D_NO(RAD_E_SHAPE);
        if (pred->dtype != RAD_BF16 || succ->dtype != RAD_BF16 || !r4d_contig(pred) || !r4d_contig(succ) || r4d_numel(pred) < V * R ||
            r4d_numel(succ) < V * R || ((uintptr_t)succ->data & 15) || ((uintptr_t)pred->data & 15))
            return R4D_NO(RAD_E_SHAPE);
        /* keys given: part 1 also writes the fill's zeros into its [rows, 4] f32 slots (16-byte aligned rows) */
        long long kzp = 0, kzr = 0;
        if (keys && keys->data) {
            if (keys->dtype != RAD_F32 || keys->rank != 2 || keys->shape[1] < 4 || (kzp = r4d_row_pitch(keys)) < 4 || (kzp & 3) ||
                ((uintptr_t)keys->data & 15) || keys->shape[0] > INT_MAX)
                return R4D_NO(RAD_E_SHAPE);
            kzr = keys->shape[0];
        }
        const int tpw = g_walk_tpw;
        const unsigned wb = (unsigned)(((N + 15) / 16 + kWalkWaves * tpw - 1) / (kWalkWaves * tpw));
        hipLaunchKernelGGL(dspark_walk_wm_pre_kernel, dim3(wb), dim3(kWalkThreads), 0, (hipStream_t)stream,
                           (const int*)anchor->data, (long)astride, (const r4d_u16*)pred->data, (const r4d_u16*)succ->data,
                           (float*)acc->data, (long)apitch, kzr ? (float*)keys->data : nullptr, (long)kzp, (int)kzr, (int)S, (int)V,
                           (int)N, (int)voff);
        return R4D_RAW((int)hipGetLastError());
    }
    long long kpitch = 0, lpitch = 0;
    if ((kpitch = wk_u64_plane(keys, S, 2)) < 0) return R4D_NO(RAD_E_SHAPE);
    if (!logits || !logits->data || logits->dtype != RAD_F32 || logits->rank != 2 || logits->shape[0] < S * steps ||
        logits->shape[1] < N || (lpitch = r4d_row_pitch(logits)) < N)
        return R4D_NO(RAD_E_SHAPE);
    const unsigned blocks = (unsigned)((N + kWalkThreads - 1) / kWalkThreads);
    hipLaunchKernelGGL(dspark_walk_wm_add_kernel, dim3(blocks), dim3(kWalkThreads), 0, (hipStream_t)stream,
                       (const float*)logits->data, (long)lpitch, (const float*)acc->data, (long)apitch,
                       (unsigned long long*)keys->data, (long)kpitch, (int)S, (int)steps, (int)N, (int)voff);
    return R4D_RAW((int)hipGetLastError());
}
