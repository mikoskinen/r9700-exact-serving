// r4d_ar_sp_rows.hip (fn4 SP-hc, 10.11.2026): the four-rank two-shot's two halves as their own launches, over WHOLE-ROW
// shards, for a sequence-parallel residual (the gated residual's write and read on a rank's quarter of the rows between
// them):
//
//   r4d_ar_rs_rows_4rank_ti8  reduce-scatter: every rank's partial [rows][row] in, the sum of rank r's shard rows out in
//                             place on rank r (its own contribution read exact, the peers' through the ti8 wire, fp32
//                             folded in ascending source rank, then rounded once to the payload type). Other rows of
//                             the buffer are left as they were.
//   r4d_ar_ag_rows_4rank      all-gather: rank r's shard rows of [rows][row] in place to every rank -- on the ti8 wire
//                             (`raw` 0: every rank, the owner too, stores the decode of the owner's words, so all hold
//                             the same bytes) or as raw payload words (`raw` 1: exact).
//
// THE SHARD IS WHOLE ROWS: q = ceil(rows / 4) rows a rank, rank s owns rows [min(s q, rows), min((s + 1) q, rows)) -- the
// gated residual's ops run per row, so a shard may not cut one. The wire is r4d_ar_twoshot_Nrank_ti8.hip's (codes | rec
// | scales a slot, 38 bytes a 32-element group), the transport and sequencing the same (r4d_ar_seq.h, r4d_ar_wide.h):
// ONE handshake a launch (the data-ready one), since a launch reads only what its peers pushed before it and the next
// launch on the instance takes the other slot (the parity counters). Each op is its own instance (its own declare).
#include "r4d.h"
#include "r4d_ar_ti8.h"
#include "r4d_ar_wide.h"
#include "r4d_ar_cwe.h"   /* qwen-amd lever CWE */
#include <climits>
#include <stdexcept>
#include <string>

namespace {

// Rank s's shard: rows [lo, hi) of q a rank, as 32-element groups from group 0 of the buffer.
__device__ __forceinline__ void sp_shard(int s, int n_rows, int q, int rg, long& g0, int& ng) {
  const int lo = s * q < n_rows ? s * q : n_rows;
  const int hi = lo + q < n_rows ? lo + q : n_rows;
  g0 = (long)lo * rg;
  ng = (hi - lo) * rg;
}

}  // namespace

template <typename T, int WS>
__global__ void r4d_ar_rs_rows_ti8_kernel(T* __restrict__ buf, R4DArWidePeers<char, WS - 1> peers,
                                          char* __restrict__ my_base, unsigned int* __restrict__ my_flags,
                                          unsigned int* __restrict__ seq_ctrs, int n_rows, int rg,
                                          long slot_stride_bytes, int rank, int drain, int acq, int pub,
                                          long long* gate, unsigned int* gate_ctr, long long* tl_all = nullptr) {
  constexpr int NPEERS = WS - 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_prio(acq);   /* fn4 PF prio */
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;
  const int q = (n_rows + WS - 1) / WS;
  const int sg = q * rg;                                   // the longest shard, the slot layout's size
  const int rec_off = TI8_REC_OFF * sg, sc_off = TI8_SC_OFF * sg;
  const int gpb = (sg + nb - 1) / nb;
  const int gA = b * gpb;
  const int gB = gA + gpb < sg ? gA + gpb : sg;

  char* pslot[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pslot[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;

  // ---- my contribution to each peer-owned shard, encoded into its owner's slot for me
  for (int p = 0; p < NPEERS; ++p) {
    long g0; int ng;
    sp_shard(peers.rank[p], n_rows, q, rg, g0, ng);
    const T* src = buf + g0 * TI8_GROUP;
    const int gE = gB < ng ? gB : ng;
    for (int k = 4 * gA + tid; k < 4 * gE; k += nt) {
      const int lig = k & 3, g = k >> 2;
      uint2 codes;
      unsigned int rec;
      __half scale;
      ti8_encode_group<T>(src + (long)k * TI8_EPL, lig, &codes, &rec, &scale);
      ((uint2*)pslot[p])[k] = codes;
      if (lig == 0) {
        ((unsigned int*)(pslot[p] + rec_off))[g] = rec;
        ((__half*)(pslot[p] + sc_off))[g] = scale;
      }
    }
  }
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  // ---- my shard: own contribution exact, peers decoded, fp32 fold in ascending source rank, one rounding
  long g0; int ng;
  sp_shard(rank, n_rows, q, rg, g0, ng);
  T* mine = buf + g0 * TI8_GROUP;
  const int gM = gB < ng ? gB : ng;
  for (int k = 4 * gA + tid; k < 4 * gM; k += nt) {
    const int lig = k & 3, g = k >> 2;
    float acc[TI8_EPL];
#pragma unroll
    for (int i = 0; i < TI8_EPL; ++i) acc[i] = 0.f;
    for (int r = 0; r < WS; ++r) {
      float v[TI8_EPL];
      if (r == rank) {
        ti8_load8(mine + (long)k * TI8_EPL, v);
      } else {
        const char* base = my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
        const uint2 c = ((const uint2*)base)[k];
        const unsigned int rc = ((const unsigned int*)(base + rec_off))[g];
        const float scl = __half2float(((const __half*)(base + sc_off))[g]);
        ti8_decode_group<T>(c, rc, scl, lig, v);
      }
#pragma unroll
      for (int i = 0; i < TI8_EPL; ++i) acc[i] += v[i];
    }
    ti8_store8(mine + (long)k * TI8_EPL, acc);
  }
}

// qwen-amd lever ARR (01.12.2026; ar_fence forms 9 / 10, acq bit 7 = RS and AG, bit 8 = RS only): ARRIVE BEFORE PUSHING. Each
// block tells the same block of every peer that this rank has reached this launch (value 2s - 1: the launch's own odd word, as
// the two-shot's first hop takes it; the push's handshake then takes 2s, counters only grow) and waits until every peer has said
// the same, and only then pushes. Why (GO13 T7 stamps, 4 cards on one clock): the MoE reduce-scatter of piece 0 starts up to
// ~1.1 ms apart across the ranks (expert load + card 2's ~4-7 % slower kernels), and the early ranks' pushes land in the late
// rank WHILE it still runs its MXF down and gather: there the down takes 458-504 us vs 312-346 quiet, the gather 104-115 vs
// 62-71 -- so the late rank gets later. Arriving first keeps every rank's pushes off a rank that is still computing; the words,
// their addresses and the fold are unchanged (exact by construction). No data is published here: relaxed system-scope flag
// stores, no writeback, no acquire.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void sp_arrive(const R4DArWidePeers<S, NPEERS>& peers, unsigned int* __restrict__ my_flags, int b,
                                          int rank, unsigned int val) {
  const int tid = threadIdx.x;
  if (tid == 0) {
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) r4d_ar_store_sys_rlx(&peers.flags[p][(size_t)b * WS + rank], val);
  }
  if (tid < NPEERS) {
    const unsigned int* f = &my_flags[(size_t)b * WS + peers.rank[tid]];
    unsigned long long z = 0;
    while ((int)(r4d_ar_load_sys_rlx(f) - val) < 0) {
      __builtin_amdgcn_s_sleep(2);
      if (++z > R4D_AR_SPIN_MAX) __builtin_trap();  // lockstep violation
    }
  }
  __syncthreads();
}
/* qwen-amd lever PCP (01.12.2026): the paced push -- acq bits 12-23 = ticks (wall_clock64, 100 MHz) between a thread's push
 * iterations (r4d_ar_entry.hip sets them from ar_lanethreads 257..511); 0 = unpaced. A thread's iteration i waits until its first
 * iteration's time + i x pace: the grid's stores leave at the paced rate instead of as one burst that fills the write path (GO13 T7:
 * a lane-0 kernel starting in a push's first ~60 % runs 3-30x its alone time). Timing only: the same stores, in the same order. */
__device__ __forceinline__ int sp_pace(int acq) { return (acq >> 12) & 4095; }
__device__ __forceinline__ void sp_pace_wait(int pace, unsigned long long t0, int it) {
  if (!pace) return;
  const unsigned long long due = t0 + (unsigned long long)it * (unsigned long long)pace;
  while (wall_clock64() < due) __builtin_amdgcn_s_sleep(1);
}
#define R4D_AR_ARRIVE_ALL 128   /* acq bit 7: the SP rows' raw RS and AG arrive first (ar_fence form 9) */
#define R4D_AR_ARRIVE_RS 256    /* acq bit 8: the raw RS only (ar_fence form 10) */

// fn4 SP-hc on the exact line (12.11.2026): the reduce-scatter on RAW payload words -- every rank pushes its raw
// contribution to each peer-owned shard; the owner folds every rank's words (its own included) in fp32 in ascending
// source rank and rounds once, the four-rank exact all-reduce's per-element arithmetic (its two-shot's first half).
template <typename T, int WS, bool XP = false>
__global__ void r4d_ar_rs_rows_raw_kernel(T* __restrict__ buf, R4DArWidePeers<char, WS - 1> peers,
                                          char* __restrict__ my_base, unsigned int* __restrict__ my_flags,
                                          unsigned int* __restrict__ seq_ctrs, int n_rows, int rg,
                                          long slot_stride_bytes, int rank, int drain, int acq, int pub,
                                          long long* gate, unsigned int* gate_ctr, long long* tl_all = nullptr) {
  constexpr int NPEERS = WS - 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_prio(acq);   /* fn4 PF prio */
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;
  /* fn4 PF timeline (qwen/prefill): a block's stamps -- start, push done (the handshake's drain), flag seen, end */
  long long* const tl = tl_all ? tl_all + (size_t)b * R4D_AR_TL_WORDS : nullptr;
  r4d_ar_tl_stamp(tl, 0);
  const int q = (n_rows + WS - 1) / WS;
  const int sg = q * rg;
  const int gpb = (sg + nb - 1) / nb;
  const int gA = b * gpb;
  const int gB = gA + gpb < sg ? gA + gpb : sg;

  char* pslot[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pslot[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;
  if (acq & (R4D_AR_ARRIVE_ALL | R4D_AR_ARRIVE_RS)) sp_arrive<WS>(peers, my_flags, b, rank, 2u * s - 1u);   /* lever ARR */

  // ---- my contribution to each peer-owned shard, raw, into its owner's slot for me
  if constexpr (XP) {
    /* fn4 RSF: every peer's word in the same pass, so all links carry the pushes at once (the same stores) */
    const T* src[NPEERS];
    int kE[NPEERS], kmax = 4 * gA;
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
      long g0; int ng;
      sp_shard(peers.rank[p], n_rows, q, rg, g0, ng);
      src[p] = buf + g0 * TI8_GROUP;
      kE[p] = 4 * (gB < ng ? gB : ng);
      kmax = kE[p] > kmax ? kE[p] : kmax;
    }
    const int pace = sp_pace(acq);   /* lever PCP */
    const unsigned long long pt0 = pace ? wall_clock64() : 0ull;
    int pit = 0;
    for (int k = 4 * gA + tid; k < kmax; k += nt) {
      sp_pace_wait(pace, pt0, pit++);
      uint4 v[NPEERS];
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) if (k < kE[p]) v[p] = *reinterpret_cast<const uint4*>(src[p] + (long)k * TI8_EPL);
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) if (k < kE[p]) r4d_ar_push16((uint4*)pslot[p] + k, v[p], drain, acq);   /* fn4 PFF */
    }
  } else
  for (int p = 0; p < NPEERS; ++p) {
    long g0; int ng;
    sp_shard(peers.rank[p], n_rows, q, rg, g0, ng);
    const T* src = buf + g0 * TI8_GROUP;
    const int gE = gB < ng ? gB : ng;
    for (int k = 4 * gA + tid; k < 4 * gE; k += nt)
      r4d_ar_push16((uint4*)pslot[p] + k, *reinterpret_cast<const uint4*>(src + (long)k * TI8_EPL), drain, acq);   /* fn4 PFF */
  }
  r4d_ar_push_end(acq);   /* lever L2P (Q170): an asm store form's stores done before the fence form's handshake */
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub, tl ? tl + 1 : nullptr);
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  // ---- my shard: every rank's words, fp32 fold in ascending source rank, one rounding
  long g0; int ng;
  sp_shard(rank, n_rows, q, rg, g0, ng);
  T* mine = buf + g0 * TI8_GROUP;
  const int gM = gB < ng ? gB : ng;
  for (int k = 4 * gA + tid; k < 4 * gM; k += nt) {
    float acc[TI8_EPL];
#pragma unroll
    for (int i = 0; i < TI8_EPL; ++i) acc[i] = 0.f;
    for (int r = 0; r < WS; ++r) {
      float v[TI8_EPL];
      if (r == rank) ti8_load8(mine + (long)k * TI8_EPL, v);
      else ti8_load8(reinterpret_cast<const T*>(my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes) + (long)k * TI8_EPL, v);
#pragma unroll
      for (int i = 0; i < TI8_EPL; ++i) acc[i] += v[i];
    }
    ti8_store8(mine + (long)k * TI8_EPL, acc);
  }
  if (tl) { __syncthreads(); r4d_ar_tl_stamp(tl, 3); }
}


// qwen-amd lever CWE (01.12.2026): the raw reduce-scatter on the lossless coded wire, the coding off the lane (r4d_ar_cwe.h).
// (1) the whole-card pre-pass: this rank's contribution to peer p's shard coded into staging region p (p = the peer index of
// R4DArWidePeers: peer rank p < rank ? p : p + 1); a wave a 32-chunk step, the waves of every peer in one grid.
#ifndef R4D_CWE_MUT
#define R4D_CWE_MUT 0   /* the control libs: 1 = peer 0's last packed unit of each block range not pushed (invisible where every group is
                                 raw, as the selftest stress's rough values make them: GO24's gate); 2 = before the fold, the first peer's chunk
                                 c0 of each block forced raw with a constant shadow value (wrong whatever the data) */
#endif
template <int WS>
__global__ void r4d_sp_cwe_enc_kernel(const int4* __restrict__ buf4, char* __restrict__ stage, long stage_rb, int n_rows, int rg,
                                      int rank) {
  constexpr int NPEERS = WS - 1;
  const int q = (n_rows + WS - 1) / WS;
  int SL[NPEERS], nw[NPEERS], nwmax = 0;
  long c0[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p) {
    long g0; int ng;
    sp_shard(p < rank ? p : p + 1, n_rows, q, rg, g0, ng);
    SL[p] = 4 * ng; c0[p] = 4 * g0; nw[p] = (SL[p] + 31) / 32;
    nwmax = nw[p] > nwmax ? nw[p] : nwmax;
  }
  const int wpb = (int)(blockDim.x >> 5);
  const long total = (long)NPEERS * nwmax;
  for (long W = (long)blockIdx.x * wpb + (threadIdx.x >> 5); W < total; W += (long)gridDim.x * wpb) {
    const int p = (int)(W / nwmax), w = (int)(W - (long)p * nwmax);
    if (w >= nw[p]) continue;   /* the whole wave skips together */
    cwe_enc_wave(buf4 + c0[p], stage + (size_t)p * (size_t)stage_rb, SL[p], w);
  }
}
// (2) the lane kernel: push the block's coded range of every staging region into its owner's slot (the packed words of every
// peer in the same pass, as RSF's XPUSH; then the base words and the raw groups' shadow chunks), the raw kernel's handshake,
// then (3) the fold of the block's range of this rank's shard with the peers' words decoded -- the raw kernel's arithmetic.
template <typename T, int WS>
__global__ void r4d_ar_rs_rows_cwe_kernel(T* __restrict__ buf, R4DArWidePeers<char, WS - 1> peers,
                                          char* __restrict__ my_base, unsigned int* __restrict__ my_flags,
                                          unsigned int* __restrict__ seq_ctrs, int n_rows, int rg,
                                          long slot_stride_bytes, int rank, int drain, int acq, int pub,
                                          long long* gate, unsigned int* gate_ctr, const char* __restrict__ stage,
                                          long stage_rb, long long* tl_all = nullptr) {
  constexpr int NPEERS = WS - 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_prio(acq);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;
  long long* const tl = tl_all ? tl_all + (size_t)b * R4D_AR_TL_WORDS : nullptr;
  r4d_ar_tl_stamp(tl, 0);
  const int q = (n_rows + WS - 1) / WS;
  int c0, c1;
  cwe_block_range(4 * q * rg, nb, b, c0, c1);
  if (acq & (R4D_AR_ARRIVE_ALL | R4D_AR_ARRIVE_RS)) sp_arrive<WS>(peers, my_flags, b, rank, 2u * s - 1u);   /* lever ARR */

  int SLp[NPEERS], hi[NPEERS], himax = cwe_pk_lo(c0);
  const char* sreg[NPEERS];
  char* dreg[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p) {
    long g0; int ng;
    sp_shard(peers.rank[p], n_rows, q, rg, g0, ng);
    SLp[p] = 4 * ng;
    sreg[p] = stage + (size_t)p * (size_t)stage_rb;
    dreg[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;
    hi[p] = cwe_pk_hi(c0, c1 < SLp[p] ? c1 : SLp[p]);
    if (R4D_CWE_MUT == 1 && p == 0 && hi[p] > cwe_pk_lo(c0)) hi[p] -= 1;   /* control lib 1 */
    himax = hi[p] > himax ? hi[p] : himax;
  }
  for (int i = cwe_pk_lo(c0) + tid; i < himax; i += nt) {
#pragma unroll
    for (int p = 0; p < NPEERS; ++p)
      if (i < hi[p])
        r4d_ar_push16(reinterpret_cast<uint4*>(dreg[p]) + i, reinterpret_cast<const uint4*>(sreg[p])[i], drain, acq);
  }
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    cwe_push_meta(sreg[p], dreg[p], SLp[p], c0, c1 < SLp[p] ? c1 : SLp[p], tid, nt,
                  [&](void* d, const uint4& v) { r4d_ar_push16(d, v, drain, acq); },
                  [](unsigned* d, unsigned v) { *d = v; });
  r4d_ar_push_end(acq);
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub, tl ? tl + 1 : nullptr);
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  long g0; int ng;
  sp_shard(rank, n_rows, q, rg, g0, ng);
  const int SLm = 4 * ng;
  const char* regs[WS];
#pragma unroll
  for (int r = 0; r < WS; ++r) regs[r] = my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
#if R4D_CWE_MUT == 2
  if (tid == 0 && c0 < (c1 < SLm ? c1 : SLm)) {   /* control lib 2 */
    const R4dArcRegion rg = r4d_arc_region(regs[rank == 0 ? 1 : 0], SLm);
    reinterpret_cast<unsigned char*>(rg.bases)[c0 / 8] = 0xFFu;
    rg.shadow[c0] = make_int4(0x3f803f80, 0x3f803f80, 0x3f803f80, 0x3f803f80);
  }
  __syncthreads();
#endif
  cwe_fold_range<WS>(buf + g0 * TI8_GROUP, regs, rank, SLm, c0, c1 < SLm ? c1 : SLm, tid, nt);
  if (tl) { __syncthreads(); r4d_ar_tl_stamp(tl, 3); }
}

// qfn-on-ds lever QCM (Qwen loop round 99): UPG = 16-byte units a "group" -- 4 (a 32-element group: every form) or, RAW only,
// 1: `rg` then counts 16-byte units a row (op 5: rows of any multiple of 8 bf16 words, e.g. 20 f32 scales = 80 bytes) and
// the shard is walked unit by unit; the words move as they are, the handshake is the same.
template <typename T, int WS, bool RAW, int UPG = 4>
__global__ void r4d_ar_ag_rows_kernel(T* __restrict__ buf, R4DArWidePeers<char, WS - 1> peers,
                                      char* __restrict__ my_base, unsigned int* __restrict__ my_flags,
                                      unsigned int* __restrict__ seq_ctrs, int n_rows, int rg,
                                      long slot_stride_bytes, int rank, int drain, int acq, int pub,
                                      long long* gate, unsigned int* gate_ctr, long long* tl_all = nullptr) {
  constexpr int NPEERS = WS - 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_prio(acq);   /* fn4 PF prio */
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;
  long long* const tl = tl_all ? tl_all + (size_t)b * R4D_AR_TL_WORDS : nullptr;   /* fn4 PF timeline */
  r4d_ar_tl_stamp(tl, 0);
  const int q = (n_rows + WS - 1) / WS;
  const int sg = q * rg;
  const int rec_off = TI8_REC_OFF * sg, sc_off = TI8_SC_OFF * sg;
  const int gpb = (sg + nb - 1) / nb;
  const int gA = b * gpb;
  const int gB = gA + gpb < sg ? gA + gpb : sg;

  char* pslot[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pslot[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;

  static_assert(UPG == 4 || (RAW && UPG == 1), "16-byte unit rows are raw only");
  if (RAW && (acq & R4D_AR_ARRIVE_ALL)) sp_arrive<WS>(peers, my_flags, b, rank, 2u * s - 1u);   /* lever ARR */
  // ---- my shard to every peer; on the ti8 wire I keep the decode of my own words
  {
    long g0; int ng;
    sp_shard(rank, n_rows, q, rg, g0, ng);
    T* mine = buf + g0 * (UPG * TI8_EPL);
    const int gM = gB < ng ? gB : ng;
    const int pace = RAW ? sp_pace(acq) : 0;   /* lever PCP */
    const unsigned long long pt0 = pace ? wall_clock64() : 0ull;
    int pit = 0;
    for (int k = UPG * gA + tid; k < UPG * gM; k += nt) {
      if constexpr (RAW) {
        sp_pace_wait(pace, pt0, pit++);
        const uint4 w = *reinterpret_cast<const uint4*>(mine + (long)k * TI8_EPL);
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) r4d_ar_push16((uint4*)pslot[p] + k, w, drain, acq);   /* fn4 PFF */
      } else {
        const int lig = k & 3, g = k >> 2;
        uint2 codes;
        unsigned int rec;
        __half scale;
        ti8_encode_group<T>(mine + (long)k * TI8_EPL, lig, &codes, &rec, &scale);
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) {
          ((uint2*)pslot[p])[k] = codes;
          if (lig == 0) {
            ((unsigned int*)(pslot[p] + rec_off))[g] = rec;
            ((__half*)(pslot[p] + sc_off))[g] = scale;
          }
        }
        float v[TI8_EPL];
        ti8_decode_group<T>(codes, rec, __half2float(scale), lig, v);
        ti8_store8(mine + (long)k * TI8_EPL, v);
      }
    }
  }
  r4d_ar_push_end(acq);   /* lever L2P (Q170): an asm store form's stores done before the fence form's handshake */
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub, tl ? tl + 1 : nullptr);
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  // ---- every peer's shard from the slot it pushed into mine
  for (int p = 0; p < NPEERS; ++p) {
    const int owner = peers.rank[p];
    const char* base = my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes;
    long g0; int ng;
    sp_shard(owner, n_rows, q, rg, g0, ng);
    T* dst = buf + g0 * (UPG * TI8_EPL);
    const int gE = gB < ng ? gB : ng;
    for (int k = UPG * gA + tid; k < UPG * gE; k += nt) {
      if constexpr (RAW) {
        *reinterpret_cast<uint4*>(dst + (long)k * TI8_EPL) = ((const uint4*)base)[k];
      } else {
        const int lig = k & 3, g = k >> 2;
        const uint2 c = ((const uint2*)base)[k];
        const unsigned int rc = ((const unsigned int*)(base + rec_off))[g];
        const float scl = __half2float(((const __half*)(base + sc_off))[g]);
        float v[TI8_EPL];
        ti8_decode_group<T>(c, rc, scl, lig, v);
        ti8_store8(dst + (long)k * TI8_EPL, v);
      }
    }
  }
  if (tl) { __syncthreads(); r4d_ar_tl_stamp(tl, 3); }
}

// qfn-on-ds lever GTO (Qwen loop round 94, QUEUE Q190): the TRANSPOSE all-to-all over WS equal pieces of P = n_rows / WS rows,
// raw words. Rank r holds its quarter of every piece -- rows p P + [r q, min((r + 1) q, P)), q = ceil(P / WS), the shard SP-hc
// leaves after a step's last layer -- and pushes the quarter of piece p to rank p ONLY; every rank receives the peers' quarters
// of its own piece. Each link carries one quarter each way (vs one quarter of EVERY piece in four all-gathers: 1/4 the bytes,
// one launch, one handshake). The other pieces' rows are left as they were. The slot holds one quarter (q rows).
template <typename T, int WS>
__global__ void r4d_ar_tr_rows_kernel(T* __restrict__ buf, R4DArWidePeers<char, WS - 1> peers,
                                      char* __restrict__ my_base, unsigned int* __restrict__ my_flags,
                                      unsigned int* __restrict__ seq_ctrs, int n_rows, int rg,
                                      long slot_stride_bytes, int rank, int drain, int acq, int pub,
                                      long long* gate, unsigned int* gate_ctr, long long* tl_all = nullptr) {
  constexpr int NPEERS = WS - 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_prio(acq);   /* fn4 PF prio */
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;
  long long* const tl = tl_all ? tl_all + (size_t)b * R4D_AR_TL_WORDS : nullptr;   /* fn4 PF timeline */
  r4d_ar_tl_stamp(tl, 0);
  const int P = n_rows / WS;
  const int q = (P + WS - 1) / WS;
  const int sg = q * rg;
  const int gpb = (sg + nb - 1) / nb;
  const int gA = b * gpb;
  const int gB = gA + gpb < sg ? gA + gpb : sg;

  // ---- my quarter of piece `owner` to peer `owner` only
  {
    long g0; int ng;
    sp_shard(rank, P, q, rg, g0, ng);
    const int gM = gB < ng ? gB : ng;
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
      const int owner = peers.rank[p];
      const T* src = buf + ((long)owner * P * rg + g0) * TI8_GROUP;
      uint4* dst = (uint4*)(peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes);
      for (int k = 4 * gA + tid; k < 4 * gM; k += nt)
        r4d_ar_push16(dst + k, *reinterpret_cast<const uint4*>(src + (long)k * TI8_EPL), drain, acq);   /* fn4 PFF */
    }
  }
  r4d_ar_push_end(acq);
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub, tl ? tl + 1 : nullptr);
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  // ---- every peer's quarter of MY piece from the slot it pushed into mine
  for (int p = 0; p < NPEERS; ++p) {
    const int owner = peers.rank[p];
    const char* base = my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes;
    long g0; int ng;
    sp_shard(owner, P, q, rg, g0, ng);
    T* dst = buf + ((long)rank * P * rg + g0) * TI8_GROUP;
    const int gE = gB < ng ? gB : ng;
    for (int k = 4 * gA + tid; k < 4 * gE; k += nt)
      *reinterpret_cast<uint4*>(dst + (long)k * TI8_EPL) = ((const uint4*)base)[k];
  }
  if (tl) { __syncthreads(); r4d_ar_tl_stamp(tl, 3); }
}

// ---------------------------------------------------------------------------------- host side
// `op` 0 the reduce-scatter (ti8), 1 the all-gather on the ti8 wire, 2 the all-gather raw, 3 the reduce-scatter raw,
// 4 lever GTO's transpose (raw; n_rows = 4 equal pieces, the shard q = ceil(n_rows / 4 / 4)), 5 lever QCM's all-gather raw
// in 16-byte units (bf16 / fp16 words; the row a multiple of 8 words, not of a 32-element group).
template <int WS>
static void sp_rows_launch(int op, const long* peer_scratch, const long* peer_flags, long my_scratch, long my_flags,
                           long seq_ctrs, long slot_stride_bytes, long buf, long n_rows, long row, long dtype,
                           long rank, long stream_i, long nblocks, long nthreads, long drain, long acq, long pub,
                           long gate, long gate_ctr, bool xpush = false, long tlp = 0) {
  constexpr int NPEERS = WS - 1;
  const char* who = (op == 0 || op == 3) ? "sp rs" : op == 4 ? "sp tr" : "sp ag";
  if (rank < 0 || rank >= WS) throw std::runtime_error(std::string(who) + ": rank out of range");
  if (dtype != 0 && dtype != 1) throw std::runtime_error(std::string(who) + ": only bf16/fp16 payloads");
  const long unit = op == 5 ? TI8_EPL : TI8_GROUP;   /* lever QCM: op 5 walks 16-byte units */
  if (row <= 0 || row % unit)
    throw std::runtime_error(std::string(who) + (op == 5 ? ": the row must be whole 8-element units" : ": the row must be whole 32-element groups"));
  if (n_rows < WS) throw std::runtime_error(std::string(who) + ": fewer rows than ranks");
  if (op == 4 && (n_rows % WS || n_rows / WS < WS))
    throw std::runtime_error(std::string(who) + ": the rows must be " + std::to_string(WS) + " equal pieces of >= " + std::to_string(WS) + " rows");
  const long rg = row / unit, q = op == 4 ? (n_rows / WS + WS - 1) / WS : (n_rows + WS - 1) / WS, sg = q * rg;
  if (sg > 0x7fffffffL / 4) throw std::runtime_error(std::string(who) + ": shard too large");
  const long need = (op == 2 || op == 3 || op == 4 || op == 5) ? sg * unit * 2 : (long)TI8_GROUP_BYTES * sg;
  if (need > slot_stride_bytes)
    throw std::runtime_error(std::string(who) + ": slot stride " + std::to_string(slot_stride_bytes) +
                             " too small (needs " + std::to_string(need) + ")");
  int nb = (int)nblocks;
  if (nb < 1) nb = R4D_AR_NB_DESIGN;
  if (nb > sg) nb = (int)sg;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  if (nt % TI8_LPG) throw std::runtime_error(std::string(who) + ": nthreads must be a multiple of 4");
  R4DArWidePeers<char, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i]) throw std::runtime_error(std::string(who) + ": null peer pointer");
    peers.scratch[i] = (char*)peer_scratch[i];
    peers.flags[i] = (unsigned int*)peer_flags[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }
  const long slot_bytes = 2L * WS * slot_stride_bytes;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, who, "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, who, "my_flags");
  r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int), who, "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(peer_scratch[i], slot_bytes, who, "peer scratch");
    r4d_ar_check_extent(peer_flags[i], flag_bytes, who, "peer flags");
  }
  hipStream_t st = (hipStream_t)stream_i;
#define R4D_SP_ARGS(T)                                                                                     \
  (T*)buf, peers, (char*)my_scratch, (unsigned int*)my_flags, (unsigned int*)seq_ctrs, (int)n_rows, (int)rg, \
      (long)slot_stride_bytes, (int)rank, (int)drain, (int)acq, (int)pub, (long long*)gate, (unsigned int*)gate_ctr, \
      (long long*)tlp
  if (dtype == 0) {
    if (op == 0) r4d_ar_rs_rows_ti8_kernel<__hip_bfloat16, WS><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__hip_bfloat16));
    else if (op == 3 && xpush) r4d_ar_rs_rows_raw_kernel<__hip_bfloat16, WS, true><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__hip_bfloat16));
    else if (op == 3) r4d_ar_rs_rows_raw_kernel<__hip_bfloat16, WS><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__hip_bfloat16));
    else if (op == 1) r4d_ar_ag_rows_kernel<__hip_bfloat16, WS, false><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__hip_bfloat16));
    else if (op == 4) r4d_ar_tr_rows_kernel<__hip_bfloat16, WS><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__hip_bfloat16));
    else if (op == 5) r4d_ar_ag_rows_kernel<__hip_bfloat16, WS, true, 1><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__hip_bfloat16));
    else r4d_ar_ag_rows_kernel<__hip_bfloat16, WS, true><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__hip_bfloat16));
  } else {
    if (op == 0) r4d_ar_rs_rows_ti8_kernel<__half, WS><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__half));
    else if (op == 3 && xpush) r4d_ar_rs_rows_raw_kernel<__half, WS, true><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__half));
    else if (op == 3) r4d_ar_rs_rows_raw_kernel<__half, WS><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__half));
    else if (op == 1) r4d_ar_ag_rows_kernel<__half, WS, false><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__half));
    else if (op == 4) r4d_ar_tr_rows_kernel<__half, WS><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__half));
    else if (op == 5) r4d_ar_ag_rows_kernel<__half, WS, true, 1><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__half));
    else r4d_ar_ag_rows_kernel<__half, WS, true><<<nb, nt, 0, st>>>(R4D_SP_ARGS(__half));
  }
#undef R4D_SP_ARGS
}

void r4d_ar_sp_rows_4rank(int op, long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_flags0,
                          long peer_flags1, long peer_flags2, long my_scratch, long my_flags, long seq_ctrs,
                          long slot_stride_bytes, long buf, long n_rows, long row, long dtype, long rank, long stream,
                          long nblocks, long nthreads, long drain, long acq, long pub, long gate, long gate_ctr,
                          long xpush, long tl) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  sp_rows_launch<4>(op, ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes, buf, n_rows, row, dtype, rank, stream,
                    nblocks, nthreads, drain, acq, pub, gate, gate_ctr, xpush != 0, tl);
}

/* qwen-amd lever CWE: the raw reduce-scatter (op 3) on the lossless coded wire; staging = this rank's coarse-grained local
 * buffer (the instance's locpack, `stage_bytes` long). Returns 1 when launched, 0 when the form does not apply here (not bf16, a
 * lane width that is not whole waves, a region past the slot or the staging) -- the caller then takes the raw form. */
int r4d_ar_sp_rs_cwe_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_flags0, long peer_flags1,
                           long peer_flags2, long my_scratch, long my_flags, long seq_ctrs, long slot_stride_bytes, long buf,
                           long n_rows, long row, long dtype, long rank, long stream, long nblocks, long nthreads, long drain,
                           long acq, long pub, long gate, long gate_ctr, long stage, long stage_bytes, long tl) {
  constexpr int WS = 4, NPEERS = 3;
  const char* who = "sp rs cwe";
  if (dtype != 0 || !stage || row <= 0 || row % TI8_GROUP || n_rows < WS) return 0;
  if (rank < 0 || rank >= WS) throw std::runtime_error(std::string(who) + ": rank out of range");
  const long rg = row / TI8_GROUP, q = (n_rows + WS - 1) / WS, SLmax = 4 * q * rg;
  if (SLmax > 0x7fffffffL / 4) return 0;
  const long rb = (long)r4d_arc_region_bytes(SLmax);
  if (rb > slot_stride_bytes || NPEERS * rb > stage_bytes) return 0;
  int nb = (int)nblocks;
  if (nb < 1) nb = R4D_AR_NB_DESIGN;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  if (nt % 32) return 0;
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  R4DArWidePeers<char, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!ps[i] || !pf[i]) throw std::runtime_error(std::string(who) + ": null peer pointer");
    peers.scratch[i] = (char*)ps[i];
    peers.flags[i] = (unsigned int*)pf[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }
  const long slot_bytes = 2L * WS * slot_stride_bytes;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, who, "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, who, "my_flags");
  r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int), who, "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(ps[i], slot_bytes, who, "peer scratch");
    r4d_ar_check_extent(pf[i], flag_bytes, who, "peer flags");
  }
  hipStream_t st = (hipStream_t)stream;
  const long nwmax = (SLmax + 31) / 32;
  long nbe = (NPEERS * nwmax + 7) / 8;   /* 8 waves a 256-thread block */
  if (nbe > 2048) nbe = 2048;
  if (nbe < 1) nbe = 1;
  r4d_sp_cwe_enc_kernel<WS><<<(int)nbe, 256, 0, st>>>((const int4*)buf, (char*)stage, rb, (int)n_rows, (int)rg, (int)rank);
  r4d_ar_rs_rows_cwe_kernel<__hip_bfloat16, WS><<<nb, nt, 0, st>>>(
      (__hip_bfloat16*)buf, peers, (char*)my_scratch, (unsigned int*)my_flags, (unsigned int*)seq_ctrs, (int)n_rows, (int)rg,
      slot_stride_bytes, (int)rank, (int)drain, (int)acq, (int)pub, (long long*)gate, (unsigned int*)gate_ctr,
      (const char*)stage, rb, (long long*)tl);
  return 1;
}
