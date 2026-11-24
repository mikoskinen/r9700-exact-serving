// r4d_ar_twoshot_Nrank_exact.hip: r4d_ar_twoshot_{3,4,8}rank_exact -- reduce-scatter +
// all-gather at 3, 4 or 8 ranks, exact bf16/fp16/fp32 wire. Per-block pipelined handshake
// instead of a grid arrival election. Sends 2*(ws-1)/ws*N bytes per rank in two hops, so it
// covers the sizes where the one-shot's (ws-1)*N send is too heavy.
//
// Shard s = a contiguous run of the message's 16-byte words, owned by rank s. Phase 1: push my
// contribution to each peer-owned shard into the owner's slot[me] region A, flag 2s-1; reduce my
// shard fp32 in ascending rank order (own contribution from the input). Phase 2: reduced words go
// to my out and every peer's slot[me] region B, flag 2s; assemble out from region B. Region A at
// 0, B at sh_max; the slot stride must hold 2*sh_max.
//
// The shard table (r4d_ar_shards.h) comes in as a kernel argument. By default it is the even
// split (the first n16 % ws shards one word longer); at 3 ranks engine residuals rarely divide (a
// 2048-wide bf16 row is 256 words). At 8 ranks it is weighted per link (r4d_ar_links.h); a rank with weight 0 owns nothing and only pushes, gathers and
// handshakes. Over both phases a rank moves N + (ws-2)*len_r each way, but phase 1 only sends
// N - len_r (receiving (ws-1)*len_r) and phase 2 the reverse, so a short shard on a slow link pays
// only as far as the phases overlap on that link (docs/GUIDE.md, 4.7). Each word is the same fp32
// fold in ascending rank order whoever owns it, so the bits match the one-shot's.
//
// At 8 ranks the message may also run in pieces (a count from the message size, r4d_ar_shards.h): each block's words split into `pieces` runs pipelined so
// piece j+1's phase 1 shares the link with piece j's phase 2. A rank with a short shard then
// sends and receives at once instead of one direction per phase.
//
// Also at 8 ranks, two more forms of the same work, chosen by the `form` launch parameter to time
// a board (the engine runs lockstep, r4d_ar_entry.hip):
//  * ring sends the first hop to the peers in ring order from rank + 1 instead of ascending, so
//    no card receives from all seven at once, as the lowest rank does when every sender starts
//    at its lowest peer;
//  * split also replaces the one handshake a step, which waits for every peer to finish the whole
//    step, by a flag after each half (the first hop of the next piece, the reduce of this one),
//    each awaited only before its data is read: before reducing piece j the peers' first hop of
//    j, before assembling j their reduce of j. A rank whose own half is done goes on with the
//    next piece's first hop while a slower one still reduces, so the links run at their own pace
//    instead of in lockstep. 2 * pieces + 1 flag values, pieces + 1 steps reserved.
// The words, their owners and their folds are the lockstep form's, so the bits are too.
//
// Shares the wide family's flag/seq/scratch set (r4d_ar_wide.h): it publishes in the 2*seq flag
// space plus the 2s-1 half-step (with pieces: pieces+1 values from 2s-1 on, after reserving one
// step a piece), so one buffer set can carry any mix of one-shot and two-shot launches. The slot
// stride must hold the largest requirement in the mix.
#include "r4d.h"
#include "r4d_ar_wide.h"
#include "r4d_ar_shards.h"
#include "r4d_chain.h"
#include "r4d_ar_hc.h"      // the MoE gather's words (moe_gather_all_reduce's two-shot form)
#include "r4d_ar_xpush.h"   // ds41-int13 XPUSH: the interleaved first hop (R4D_AR8_FORM_XPUSH)
#include <cstring>
#include <stdexcept>
#include <string>

static_assert(R4D_AR_TL_WORDS >= 4 + 2 * R4D_AR_TS_MAX_PIECES,
              "a timeline holds the start, a stamp pair a handshake and the end");

template <int WS>
struct R4DArShardOff {
  int off[WS + 1];
  int sh_max;
};

// PIECED false fixes pieces at 1, so the unpipelined launch keeps the straight-line kernel.
// CHAIN: the chained form's wait (before the sequence take, so a block of the next launch on the
// instance never starts ahead of this one's) and add (r4d_chain.h); no block returns early.
// NOASM (lever ARPN, DRAFTER round 135): the launch ends after its last handshake without the local assemble -- this rank's
// out holds its own reduced shard, every peer shard stays in this rank's region B at the launch's parity; only for a reader
// launched by the same op before this rank's next launch on the instance (r4d_ar_entry.hip ar_pcn_split). One piece only.
template <typename T, int LANES, int WS, bool PIECED, int FORM, bool CHAIN, bool NOASM = false>
__device__ __forceinline__ void r4d_ar_twoshot_wide_exact_body(
    const int4* __restrict__ in4, R4DArWidePeers<int4, WS - 1> peers,
    const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,
    int4* __restrict__ out4, unsigned int* __restrict__ seq_ctrs, R4DArShardOff<WS> sh,
    int slot_stride16, int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr, int pieces_arg, long long* tl_all) {
  static_assert(!NOASM || (!PIECED && FORM != R4D_AR8_FORM_SPLIT && !CHAIN), "ARPN: one piece, lockstep / XPUSH, unchained");
  if (CHAIN) r4d_chain_wait();
  constexpr int NPEERS = WS - 1;
  const int pieces = PIECED ? pieces_arg : 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  // device-resident, replay-safe; `pieces` steps reserve the 2*pieces flag values this launch uses
  // (the split form publishes 2 * pieces + 1 and reserves one step more)
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot,
                  (unsigned int)(FORM == R4D_AR8_FORM_SPLIT ? pieces + 1 : pieces));
  const unsigned int v0 = 2u * s_seq - 1u;
  const int parity = (int)s_slot;
  // the split form awaits 2 * pieces times, which the timeline holds up to 8 pieces
  long long* const tl = tl_all && (FORM != R4D_AR8_FORM_SPLIT || 4 * pieces + 2 <= R4D_AR_TL_WORDS)
                            ? tl_all + (size_t)b * R4D_AR_TL_WORDS : nullptr;
  r4d_ar_tl_stamp(tl, 0);

  const int sh_max = sh.sh_max;
#define R4D_TS_OFF(s) (sh.off[s])
#define R4D_TS_LEN(s) (sh.off[(s) + 1] - sh.off[s])

  const int w = (sh_max + nb - 1) / nb;    // block b owns words [w0,w1) of the SHARD space
  const int w0 = b * w;
  int w1 = w0 + w; if (w1 > sh_max) w1 = sh_max;
  const int pw = (w + pieces - 1) / pieces;  // piece j of the block: [w0 + j*pw, +pw) within w1

  // region A of my slot in every peer's scratch (B sits at +sh_max)
  int4* pa[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pa[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;

  const int4* src[WS];
#pragma unroll
  for (int r = 0; r < WS; ++r)
    src[r] = (r == rank) ? (in4 + (size_t)R4D_TS_OFF(rank))
                         : (my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16);
  int4* my_out = out4 + (size_t)R4D_TS_OFF(rank);

  // phase 1: my contribution to each peer-owned shard -> owner's region A
  auto push1 = [&](int j) {
    const int p0 = w0 + j * pw, p1 = p0 + pw < w1 ? p0 + pw : w1;
    /* ds41-int13 XPUSH (fn4-x3-sp3 808866c2; r4d_ar_xpush.h): the peer loop inside the word loop, so every link
     * carries phase-1 bytes at once; the same stores as the loop below, in another order: the same bits. */
    if constexpr (FORM == R4D_AR8_FORM_XPUSH) {
      r4d_ar_push1_xpush<NPEERS>(in4, pa, peers.rank, sh.off, p0, p1, tid, nt);
      return;
    }
    for (int i = 0; i < NPEERS; ++i) {
      const int p = FORM == R4D_AR8_FORM_LOCKSTEP ? i : (i + rank) % NPEERS;
      const int owner = peers.rank[p];
      const int4* s1 = in4 + (size_t)R4D_TS_OFF(owner);
      int4* dst = pa[p];
      const int lim = p1 < R4D_TS_LEN(owner) ? p1 : R4D_TS_LEN(owner);
      for (int k = p0 + tid; k < lim; k += nt) dst[k] = s1[k];
    }
  };
  // reduce my shard (fp32, ascending rank, own contribution from the input) fused with the phase-2
  // push: the reduced word goes to my out and every peer's region B in the same pass
  auto reduce2 = [&](int j) {
    const int p0 = w0 + j * pw, p1 = p0 + pw < w1 ? p0 + pw : w1;
    const int my_lim = p1 < R4D_TS_LEN(rank) ? p1 : R4D_TS_LEN(rank);
    for (int k = p0 + tid; k < my_lim; k += nt) {
      float acc[LANES];
#pragma unroll
      for (int l = 0; l < LANES; ++l) acc[l] = 0.0f;
#pragma unroll
      for (int r = 0; r < WS; ++r) {
        const int4 v = src[r][k];
        const T* pv = reinterpret_cast<const T*>(&v);
#pragma unroll
        for (int l = 0; l < LANES; ++l) acc[l] += r4d_ar_to_f(pv[l]);
      }
      int4 o;
      T* po = reinterpret_cast<T*>(&o);
#pragma unroll
      for (int l = 0; l < LANES; ++l) r4d_ar_from_f(acc[l], po[l]);
      my_out[k] = o;
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) pa[p][sh_max + k] = o;  // region B
    }
  };
  // every peer-owned shard from my region B copies
  auto assemble = [&](int j) {
    const int p0 = w0 + j * pw, p1 = p0 + pw < w1 ? p0 + pw : w1;
    for (int p = 0; p < NPEERS; ++p) {
      const int owner = peers.rank[p];
      const int4* srcB = my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride16 + sh_max;
      int4* dst = out4 + (size_t)R4D_TS_OFF(owner);
      const int lim = p1 < R4D_TS_LEN(owner) ? p1 : R4D_TS_LEN(owner);
      for (int k = p0 + tid; k < lim; k += nt) dst[k] = srcB[k];
    }
  };

  /* Pieces run as a pipeline so both directions of a link carry bytes at once: step j pushes
   * piece j+1's phase 1 and piece j's phase 2. One flag word per (block, source) is a monotone
   * counter, so a step's single handshake (v0 + 1 + j) also vouches for every earlier one. A rank
   * owning little sends nearly all its bytes in phase 1 and receives them in phase 2; without the
   * overlap one direction idles in each phase. With one piece the sequence is push, flag 2s-1,
   * reduce, flag 2s, assemble. A word is touched by the same thread in all three steps, which keeps
   * the in-place form safe. */
  if constexpr (FORM != R4D_AR8_FORM_SPLIT) {
    push1(0);
    r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0, drain, acq, pub, tl ? tl + 1 : nullptr);
    for (int j = 0; j < pieces; ++j) {
      if (j + 1 < pieces) push1(j + 1);
      reduce2(j);
      if (j > 0) assemble(j - 1);
      r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub,
                           tl ? tl + 3 + 2 * j : nullptr);
    }
    /* The hold ends after the last handshake, not the first: the reduce is fused with the phase-2
     * push (every reduced word goes to each peer's region B), so until then the link still carries
     * this launch's phase-2 bytes. Here every phase-1 and phase-2 remote store has retired behind
     * its flag store and every peer's pushes to this rank have been waited on; only the local
     * assemble of the last piece is left (r4d_ar_seq.h). */
    r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
    if constexpr (!NOASM) assemble(pieces - 1);
    if (tl) {
      __syncthreads();
      r4d_ar_tl_stamp(tl, 3 + 2 * pieces);
    }
  } else {
    /* The same steps with a flag after each half. Published in program order on one monotone
     * word: first hop of piece 0 at v0, of piece j + 1 at v0 + 2j + 1, the reduce of piece j at
     * v0 + 2j + 2; so "peer's first hop of j done" is the word at v0 (j = 0) or v0 + 2j - 1, and
     * "peer's reduce of j done" at v0 + 2j + 2. A launch completes only after every peer has
     * published its last reduce, which it does inside this launch, so the slot parity argument
     * of the lockstep form holds unchanged (r4d_ar_seq.h). */
    int n = 0;
    auto tlp = [&]() { long long* p = tl ? tl + 1 + 2 * n : nullptr; ++n; return p; };
    push1(0);
    r4d_ar_publish<WS>(peers, b, rank, v0, drain, pub);
    for (int j = 0; j < pieces; ++j) {
      if (j + 1 < pieces) {
        push1(j + 1);
        r4d_ar_publish<WS>(peers, b, rank, v0 + 2u * (unsigned int)j + 1u, drain, pub);
      }
      r4d_ar_await<WS>(peers, my_flags, b, j == 0 ? v0 : v0 + 2u * (unsigned int)j - 1u, acq,
                       tlp());
      reduce2(j);
      r4d_ar_publish<WS>(peers, b, rank, v0 + 2u * (unsigned int)j + 2u, drain, pub);
      if (j > 0) {
        r4d_ar_await<WS>(peers, my_flags, b, v0 + 2u * (unsigned int)j, acq, tlp());
        assemble(j - 1);
      }
    }
    r4d_ar_await<WS>(peers, my_flags, b, v0 + 2u * (unsigned int)pieces, acq, tlp());
    r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
    assemble(pieces - 1);
    if (tl) {
      __syncthreads();
      r4d_ar_tl_stamp(tl, 1 + 2 * n);
    }
  }
#undef R4D_TS_OFF
#undef R4D_TS_LEN
  if (CHAIN) r4d_chain_done();
}

// ---- the coded form (its codec: r4d_ar_coded.h, the description there)
#include "r4d_ar_coded.h"

// The coded two-shot, bf16 only; the launcher checks that each shard is a whole number of waves'
// 32 chunks and that a slot holds two regions.
template <int WS, bool CHAIN>
__device__ __forceinline__ void r4d_ar_twoshot_coded_body(
    const int4* __restrict__ in4, R4DArWidePeers<int4, WS - 1> peers,
    const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,
    int4* __restrict__ out4, unsigned int* __restrict__ seq_ctrs, int n16,
    int slot_stride16, int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr) {
  if (CHAIN) r4d_chain_wait();
  constexpr int NPEERS = WS - 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;
  const int SL = n16 / WS;                       /* every shard: a multiple of 32 chunks */
  int w = (SL + nb - 1) / nb;
  w = (w + 31) & ~31;
  const int w0 = b * w;
  int w1 = w0 + w; if (w1 > SL) w1 = SL;
  const size_t RB = r4d_arc_region_bytes(SL);
  const int lane = tid & 31;

  // phase 1: my contribution to each peer-owned shard, coded, into the owner's region A for me
  for (int p = 0; p < NPEERS; ++p) {
    const int owner = peers.rank[p];
    const int4* src = in4 + (size_t)owner * SL;
    R4dArcRegion dst[1] = {r4d_arc_region(peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16, SL)};
    for (int k = w0 + tid; k - lane < w1; k += nt) {
      const bool valid = k < w1;
      const int4 v = valid ? src[k] : make_int4(0, 0, 0, 0);
      r4d_arc_put<1>(dst, k - lane, r4d_arc_enc(v, valid), v, valid);
    }
  }
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s - 1u, drain, acq, pub);

  // reduce my shard (fp32, ascending rank, my own contribution raw from the input), code it once,
  // and push it to every peer's region B
  R4dArcRegion srcA[WS], dstB[NPEERS];
#pragma unroll
  for (int r = 0; r < WS; ++r)
    srcA[r] = r4d_arc_region(my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16, SL);
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    dstB[p] = r4d_arc_region((const char*)(peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16) + RB, SL);
  const int4* own = in4 + (size_t)rank * SL;
  int4* my_out = out4 + (size_t)rank * SL;
  for (int k = w0 + tid; k - lane < w1; k += nt) {
    const bool valid = k < w1;
    const int k0 = k - lane;
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
#pragma unroll
    for (int r = 0; r < WS; ++r) {
      const int4 v = (r == rank) ? (valid ? own[k] : make_int4(0, 0, 0, 0)) : r4d_arc_get(srcA[r], k0, valid);
      const __hip_bfloat16* pv = reinterpret_cast<const __hip_bfloat16*>(&v);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[j] += (float)pv[j];
    }
    int4 o;
    __hip_bfloat16* po = reinterpret_cast<__hip_bfloat16*>(&o);
#pragma unroll
    for (int j = 0; j < 8; ++j) po[j] = (__hip_bfloat16)acc[j];
    if (valid) my_out[k] = o;
    r4d_arc_put<NPEERS>(dstB, k0, r4d_arc_enc(o, valid), o, valid);
  }
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  // assemble: every peer-owned shard from my region B
  for (int p = 0; p < NPEERS; ++p) {
    const int owner = peers.rank[p];
    const R4dArcRegion src = r4d_arc_region((const char*)(my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride16) + RB, SL);
    int4* dst = out4 + (size_t)owner * SL;
    for (int k = w0 + tid; k - lane < w1; k += nt) {
      const bool valid = k < w1;
      const int4 v = r4d_arc_get(src, k - lane, valid);
      if (valid) dst[k] = v;
    }
  }
  if (CHAIN) r4d_chain_done();
}

#define R4D_ARTS_PARAMS const int4* __restrict__ in4, R4DArWidePeers<int4, WS - 1> peers,       \
    const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,                      \
    int4* __restrict__ out4, unsigned int* __restrict__ seq_ctrs, R4DArShardOff<WS> sh,         \
    int slot_stride16, int rank, int drain, int acq, int pub, long long* gate,                  \
    unsigned int* gate_ctr, int pieces_arg, long long* tl_all
#define R4D_ARTS_ARGS in4, peers, my_base, my_flags, out4, seq_ctrs, sh, slot_stride16, rank,    \
    drain, acq, pub, gate, gate_ctr, pieces_arg, tl_all
template <typename T, int LANES, int WS, bool PIECED, int FORM>
__global__ void r4d_ar_twoshot_wide_exact_kernel(R4D_ARTS_PARAMS) {
  r4d_ar_twoshot_wide_exact_body<T, LANES, WS, PIECED, FORM, false>(R4D_ARTS_ARGS);
}
template <typename T, int LANES, int WS, bool PIECED, int FORM>
__global__ void r4dchain_ar_twoshot_wide_exact(R4D_ARTS_PARAMS) {
  r4d_ar_twoshot_wide_exact_body<T, LANES, WS, PIECED, FORM, true>(R4D_ARTS_ARGS);
}
// lever ARPN (DRAFTER round 135): the same launch without its local assemble (NOASM above)
template <typename T, int LANES, int WS, int FORM>
__global__ void r4d_ar_twoshot_wide_exact_noasm_kernel(R4D_ARTS_PARAMS) {
  r4d_ar_twoshot_wide_exact_body<T, LANES, WS, false, FORM, false, true>(R4D_ARTS_ARGS);
}
#undef R4D_ARTS_ARGS
#undef R4D_ARTS_PARAMS
// The coded form keeps the even split (its launcher checks every shard is whole waves' chunks), so
// it takes the message length, not the plain form's shard table and pieces.
#define R4D_ARTC_PARAMS const int4* __restrict__ in4, R4DArWidePeers<int4, WS - 1> peers,       \
    const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,                      \
    int4* __restrict__ out4, unsigned int* __restrict__ seq_ctrs, int n16, int slot_stride16,   \
    int rank, int drain, int acq, int pub, long long* gate, unsigned int* gate_ctr
#define R4D_ARTC_ARGS in4, peers, my_base, my_flags, out4, seq_ctrs, n16, slot_stride16, rank,   \
    drain, acq, pub, gate, gate_ctr
template <int WS>
__global__ void r4d_ar_twoshot_coded_kernel(R4D_ARTC_PARAMS) {
  r4d_ar_twoshot_coded_body<WS, false>(R4D_ARTC_ARGS);
}
template <int WS>
__global__ void r4dchain_ar_twoshot_coded(R4D_ARTC_PARAMS) {
  r4d_ar_twoshot_coded_body<WS, true>(R4D_ARTC_ARGS);
}
#undef R4D_ARTC_ARGS
#undef R4D_ARTC_PARAMS

// ---- lever DAR b (DRAFTER track 21.11.2026 round 58): the FP8 WIRE (r4d_ar_fp8.h, its description there). NOT exact:
// rule B (deterministic, batch-invariant: a codec group is one word of one row, every contribution quantised, the
// owner's own too). Lockstep, one piece, any rank count of the wide family; taken only where a launch asks (`wire` 1).
#define R4D_ARF_BODY 1
#include "r4d_ar_fp8.h"
template <int WS>
__global__ void r4d_ar_twoshot_fp8_kernel(const int4* __restrict__ in4, R4DArWidePeers<int4, WS - 1> peers,
                                          const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,
                                          int4* __restrict__ out4, unsigned int* __restrict__ seq_ctrs,
                                          R4DArShardOff<WS> sh, int slot_stride16, int rank, int drain, int acq,
                                          int pub, long long* gate, unsigned int* gate_ctr) {
  r4d_ar_twoshot_fp8_body<WS>(in4, peers, my_base, my_flags, out4, seq_ctrs, sh, slot_stride16, rank, drain, acq, pub,
                              gate, gate_ctr);
}
// lever ARO (DRAFTER round 174): the fp8 wire's one-shot form, the two-shot's bytes (r4d_ar_fp8.h)
template <int WS>
__global__ void r4d_ar_oneshot_fp8_kernel(const int4* __restrict__ in4, R4DArWidePeers<int4, WS - 1> peers,
                                          const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,
                                          int4* __restrict__ out4, unsigned int* __restrict__ seq_ctrs, int n_words,
                                          int slot_stride16, int rank, int drain, int acq, int pub, long long* gate,
                                          unsigned int* gate_ctr) {
  r4d_ar_oneshot_fp8_body<WS>(in4, peers, my_base, my_flags, out4, seq_ctrs, n_words, slot_stride16, rank, drain, acq,
                              pub, gate, gate_ctr);
}

// ---- moe_gather_all_reduce's two-shot form (four ranks, exact wire, bf16): the MoE gather in
// front of the plain two-shot's reduce and assemble, for a message from the one-shot's `ts_min` on
// (the unfused all-reduce goes two-shot there too).
//
// Phase 1 is the plain kernel's push with the gather as its source: every word of the message is
// gathered once, on this rank, by r4d_ar_gather_word_list over the block's slot list
// (r4d_ar_gather_list: every row's live slots, ascending) -- a word of my own shard into `y4`, where
// the reduce reads my contribution from, a word of a peer's shard straight into that owner's region
// A for me. From the first handshake on it is the plain kernel's lockstep body at one piece: the
// same seq take (one step: handshakes 2s-1 and 2s), slots, block partition of the shard space,
// fold (fp32, ascending rank, one rounding) and region B, so it shares an instance with every other
// launch of the wide family.
//
// The bytes are moe_gather's word (r4d_ar_hc.h) folded as the exact all-reduce folds: the same as
// moe_gather + all_reduce, and as the one-shot form (r4d_ar_gather_hc_write_wide_kernel at hc 0).
// In place is safe: `y4` is written, never read as input (the gather reads ye / ew / sorted / sh /
// sg); my shard's word k is stored in phase 1 and read back in the reduce by the same thread (the
// same k loop over the same block range), then overwritten by it; the assemble writes peer shards'
// words, which phase 1 never stored here.
template <int WS>
__global__ void r4d_ar_gather_twoshot_kernel(
    int4* __restrict__ y4, R4DArWidePeers<int4, WS - 1> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    R4DArShardOff<WS> sh, int wpr, int slot_stride16, int rank, int drain, int acq, int pub,
    R4dArGather G, long long* gate, unsigned int* gate_ctr) {
  constexpr int NPEERS = WS - 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  __shared__ int   s_i[R4D_ARGL_TAB];
  __shared__ float s_w[R4D_ARGL_TAB];
  __shared__ int   s_n[R4D_ARGL_ROWS];
  __shared__ float s_g[R4D_ARGL_ROWS];
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);  // device-resident, replay-safe
  const unsigned int v0 = 2u * s_seq - 1u;
  const int parity = (int)s_slot;

  r4d_ar_gather_list(G, s_i, s_w, s_n, s_g);
  const int K = G.top_k;

  const int sh_max = sh.sh_max;
  const int w = (sh_max + nb - 1) / nb;    // block b owns words [w0,w1) of the SHARD space
  const int w0 = b * w;
  int w1 = w0 + w; if (w1 > sh_max) w1 = sh_max;

  // region A of my slot in every peer's scratch (B sits at +sh_max)
  int4* pa[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pa[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;

  // phase 1: gather every shard's words of my range; mine stay in y4, a peer's go to its region A
  for (int o = 0; o < WS; ++o) {
    const int off = sh.off[o], len = sh.off[o + 1] - off;
    const int lim = w1 < len ? w1 : len;
    int4* dst = o == rank ? y4 + off : pa[o < rank ? o : o - 1];
    for (int k = w0 + tid; k < lim; k += nt) {
      const int gw = off + k, row = gw / wpr, i0 = (gw - row * wpr) * 8;
      dst[k] = r4d_ar_gather_word_list(G, s_i + row * K, s_w + row * K, s_n[row],
                                       G.sh ? s_g[row] : 0.0f, row, i0);
    }
  }
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0, drain, acq, pub);

  // reduce my shard (fp32, ascending rank, my contribution from y4) fused with the phase-2 push:
  // the plain kernel's reduce2 at one piece
  const int4* src[WS];
#pragma unroll
  for (int r = 0; r < WS; ++r)
    src[r] = (r == rank) ? (y4 + (size_t)sh.off[rank])
                         : (my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16);
  int4* my_out = y4 + (size_t)sh.off[rank];
  {
    const int my_len = sh.off[rank + 1] - sh.off[rank];
    const int my_lim = w1 < my_len ? w1 : my_len;
    for (int k = w0 + tid; k < my_lim; k += nt) {
      float acc[8];
#pragma unroll
      for (int l = 0; l < 8; ++l) acc[l] = 0.0f;
#pragma unroll
      for (int r = 0; r < WS; ++r) {
        const int4 v = src[r][k];
        const __hip_bfloat16* pv = reinterpret_cast<const __hip_bfloat16*>(&v);
#pragma unroll
        for (int l = 0; l < 8; ++l) acc[l] += r4d_ar_to_f(pv[l]);
      }
      int4 o;
      __hip_bfloat16* po = reinterpret_cast<__hip_bfloat16*>(&o);
#pragma unroll
      for (int l = 0; l < 8; ++l) r4d_ar_from_f(acc[l], po[l]);
      my_out[k] = o;
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) pa[p][sh_max + k] = o;  // region B
    }
  }
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u, drain, acq, pub);
  // As in the plain kernel: every remote store of both phases has retired behind its flag and every
  // peer's push to this rank has been waited on; only the local assemble is left.
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  // assemble: every peer-owned shard from my region B
  for (int p = 0; p < NPEERS; ++p) {
    const int owner = peers.rank[p];
    const int4* srcB = my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride16 + sh_max;
    int4* dst = y4 + (size_t)sh.off[owner];
    const int len = sh.off[owner + 1] - sh.off[owner];
    const int lim = w1 < len ? w1 : len;
    for (int k = w0 + tid; k < lim; k += nt) dst[k] = srcB[k];
  }
}

// ---- lever DAR b: moe_gather_all_reduce's two-shot form on the FP8 wire (the gather in front of r4d_ar_twoshot_fp8_body's
// reduce and assemble): phase 1 gathers every word of the block's range once, as the exact form does; a word of my own
// shard stays bf16 in y4 (the reduce codes it like every contribution), a peer's word goes coded into that owner's
// region A. Then the fp8 body's reduce, phase-2 push and assemble. = moe_gather + the fp8-wire all-reduce, byte for byte
// (tools/dbench/arf.cpp checks it against the two launches). In place as the exact form: y4 is written, never gathered from.
template <int WS>
__global__ void r4d_ar_gather_twoshot_fp8_kernel(
    int4* __restrict__ y4, R4DArWidePeers<int4, WS - 1> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    R4DArShardOff<WS> sh, int wpr, int slot_stride16, int rank, int drain, int acq, int pub,
    R4dArGather G, long long* gate, unsigned int* gate_ctr) {
  constexpr int NPEERS = WS - 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  __shared__ int   s_i[R4D_ARGL_TAB];
  __shared__ float s_w[R4D_ARGL_TAB];
  __shared__ int   s_n[R4D_ARGL_ROWS];
  __shared__ float s_g[R4D_ARGL_ROWS];
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
  const unsigned int v0 = 2u * s_seq - 1u;
  const int parity = (int)s_slot;
  r4d_ar_gather_list(G, s_i, s_w, s_n, s_g);
  const int K = G.top_k;
  const int sh_max = sh.sh_max;
  const long RB = r4d_arf_rb(sh_max);
  const int w = (sh_max + nb - 1) / nb;
  const int w0 = b * w;
  int w1 = w0 + w; if (w1 > sh_max) w1 = sh_max;
  const size_t slot_b = (size_t)slot_stride16 * 16u;
  unsigned char* pa[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pa[p] = reinterpret_cast<unsigned char*>(peers.scratch[p]) + ((size_t)parity * WS + rank) * slot_b;
  const unsigned char* mb = reinterpret_cast<const unsigned char*>(my_base) + (size_t)parity * WS * slot_b;

  for (int o = 0; o < WS; ++o) {
    const int off = sh.off[o], len = sh.off[o + 1] - off;
    const int lim = w1 < len ? w1 : len;
    if (o == rank) {
      for (int k = w0 + tid; k < lim; k += nt) {
        const int gw = off + k, row = gw / wpr, i0 = (gw - row * wpr) * 8;
        y4[gw] = r4d_ar_gather_word_list(G, s_i + row * K, s_w + row * K, s_n[row], G.sh ? s_g[row] : 0.0f, row, i0);
      }
    } else {
      unsigned char* ra = pa[o < rank ? o : o - 1];
      int2* dd = reinterpret_cast<int2*>(ra);
      unsigned char* ds = ra + (size_t)8 * sh_max;
      for (int k = w0 + tid; k < lim; k += nt) {
        const int gw = off + k, row = gw / wpr, i0 = (gw - row * wpr) * 8;
        float v[8];
        r4d_arf_bf16x8(r4d_ar_gather_word_list(G, s_i + row * K, s_w + row * K, s_n[row], G.sh ? s_g[row] : 0.0f, row, i0), v);
        int2 d; unsigned sc; r4d_arf_enc8(v, d, sc);
        dd[k] = d; ds[k] = (unsigned char)sc;
      }
    }
  }
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0, drain, acq, pub);
  {
    int4* mine = y4 + (size_t)sh.off[rank];
    const int my_len = sh.off[rank + 1] - sh.off[rank];
    const int my_lim = w1 < my_len ? w1 : my_len;
    for (int k = w0 + tid; k < my_lim; k += nt) {
      float acc[8];
#pragma unroll
      for (int l = 0; l < 8; ++l) acc[l] = 0.0f;
#pragma unroll
      for (int r = 0; r < WS; ++r) {
        int2 d; unsigned sc;
        if (r == rank) {
          float v[8]; r4d_arf_bf16x8(mine[k], v);
          r4d_arf_enc8(v, d, sc);
        } else {
          const unsigned char* ra = mb + (size_t)r * slot_b;
          d = reinterpret_cast<const int2*>(ra)[k];
          sc = ra[(size_t)8 * sh_max + k];
        }
        float v[8]; r4d_arf_dec8(d, sc, v);
#pragma unroll
        for (int l = 0; l < 8; ++l) acc[l] += v[l];
      }
      int2 d; unsigned sc; r4d_arf_enc8(acc, d, sc);
      float o[8]; r4d_arf_dec8(d, sc, o);
      mine[k] = r4d_arf_to_bf16x8(o);
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) {
        reinterpret_cast<int2*>(pa[p] + RB)[k] = d;
        pa[p][RB + (size_t)8 * sh_max + k] = (unsigned char)sc;
      }
    }
  }
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u, drain, acq, pub);
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
  for (int i = 0; i < NPEERS; ++i) {
    const int owner = peers.rank[i];
    const unsigned char* rb = mb + (size_t)owner * slot_b + RB;
    int4* dst = y4 + (size_t)sh.off[owner];
    const int len = sh.off[owner + 1] - sh.off[owner];
    const int lim = w1 < len ? w1 : len;
    for (int k = w0 + tid; k < lim; k += nt) {
      float o[8]; r4d_arf_dec8(reinterpret_cast<const int2*>(rb)[k], rb[(size_t)8 * sh_max + k], o);
      dst[k] = r4d_arf_to_bf16x8(o);
    }
  }
}

// --- host side ---
template <int WS>
static void ar_twoshot_launch(const long* peer_scratch, const long* peer_flags, long my_scratch,
                              long my_flags, long seq_ctrs, long slot_stride16, long inp,
                              long out, long n_elem, long dtype, long rank, long stream_i,
                              long nblocks, long nthreads, long drain, long acq, long pub,
                              long gate, long gate_ctr, const int* shard_weights,
                              long pieces, long timeline, long form, bool chain = false,
                              bool noasm = false) {
  constexpr int NPEERS = WS - 1;
  if (rank < 0 || rank >= WS)
    throw std::runtime_error("all_reduce: rank " + std::to_string(rank) +
                             " out of range for the " + std::to_string(WS) +
                             " ranks this entry point is compiled for");
  const int esize = (dtype == 2) ? 4 : 2;
  const long nbytes = (long)n_elem * esize;
  if (nbytes % 16 != 0) throw std::runtime_error("all_reduce: n_elem*esize not 16B-aligned");
  if (n_elem > R4D_AR_TWOSHOT_WIDE_MAX_ELEMS)
    throw std::runtime_error("all_reduce: n_elem " + std::to_string(n_elem) +
                             " exceeds the twoshot band (" +
                             std::to_string(R4D_AR_TWOSHOT_WIDE_MAX_ELEMS) +
                             " elems); use the fallback path");
  const long n16 = nbytes / 16;
  if (!shard_weights && n16 < WS)
    throw std::runtime_error("all_reduce: message (" + std::to_string(n16) +
                             " 16B words) is shorter than one word a rank");
  if (n16 < 1) throw std::runtime_error("all_reduce: empty message");
  if (shard_weights) {
    long wsum = 0;
    for (int s = 0; s < WS; ++s) {
      if (shard_weights[s] < 0 || shard_weights[s] > R4D_AR_SHARD_WEIGHT_MAX)
        throw std::runtime_error("all_reduce: shard weight out of range");
      wsum += shard_weights[s];
    }
    if (wsum <= 0) throw std::runtime_error("all_reduce: shard weights sum to zero");
  }
  long off[WS + 1];
  const long sh_max = r4d_ar_shard_table(n16, WS, shard_weights, off);
  R4DArShardOff<WS> sh{};
  for (int s = 0; s <= WS; ++s) sh.off[s] = (int)off[s];
  sh.sh_max = (int)sh_max;
  // regions A and B each hold the longest shard
  if (2 * sh_max > (long)slot_stride16)
    throw std::runtime_error("all_reduce: shard (" + std::to_string(sh_max) +
                             " 16B words) needs 2x inside the per-source slot stride (" +
                             std::to_string(slot_stride16) + ")");

  int nb = (int)nblocks;
  if (nb < 1) nb = R4D_AR_NB_DESIGN;
  if (nb > sh_max) nb = (int)sh_max;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  if (pieces < 1 || pieces > R4D_AR_TS_MAX_PIECES)
    throw std::runtime_error("all_reduce: pieces " + std::to_string(pieces) + " outside 1.." +
                             std::to_string((int)R4D_AR_TS_MAX_PIECES));
  if (form < R4D_AR8_FORM_LOCKSTEP || form > R4D_AR8_FORM_XPUSH ||
      (WS != 8 && form != R4D_AR8_FORM_LOCKSTEP && form != R4D_AR8_FORM_XPUSH))
    throw std::runtime_error("all_reduce: form " + std::to_string(form) + " at " +
                             std::to_string(WS) + " ranks (ring and split are eight-rank forms)");
  // a block's share of the longest shard bounds the pieces worth a handshake each
  const long words_a_block = (sh_max + nb - 1) / nb;
  const int np = (int)(pieces < words_a_block ? pieces : words_a_block);

  R4DArWidePeers<int4, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("all_reduce: null peer scratch/flag pointer at index " +
                               std::to_string(i));
    peers.scratch[i] = (int4*)peer_scratch[i];
    peers.flags[i] = (unsigned int*)peer_flags[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }

  // Checked against the allocations: scratch backs 2*WS slots of the stride, flags one word per
  // (block, source rank), seq a handshake and a parity word per block of capacity (r4d_ar_seq.h).
  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "all_reduce", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "all_reduce", "my_flags");
  r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "all_reduce", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(peer_scratch[i], slot_bytes, "all_reduce", "peer scratch");
    r4d_ar_check_extent(peer_flags[i], flag_bytes, "all_reduce", "peer flags");
  }

  hipStream_t st = (hipStream_t)stream_i;
  /* lever ARPN: the launch without its assemble -- four ranks, bf16, one piece, unchained, lockstep or XPUSH */
  if (noasm) {
    if constexpr (WS == 4) {
      if (dtype != 0 || np != 1 || chain || timeline ||
          (form != R4D_AR8_FORM_LOCKSTEP && form != R4D_AR8_FORM_XPUSH))
        throw std::runtime_error("all_reduce (ARPN): bf16, one piece, unchained, lockstep / XPUSH only");
#define R4D_AR_TS_NOASM(F)                                                                       \
  r4d_ar_twoshot_wide_exact_noasm_kernel<__hip_bfloat16, 8, WS, F><<<nb, nt, 0, st>>>(           \
      (const int4*)inp, peers, (const int4*)my_scratch, (unsigned int*)my_flags, (int4*)out,     \
      (unsigned int*)seq_ctrs, sh, (int)slot_stride16, (int)rank, (int)drain, (int)acq,          \
      (int)pub, (long long*)gate, (unsigned int*)gate_ctr, 1, (long long*)nullptr)
      if (form == R4D_AR8_FORM_XPUSH) R4D_AR_TS_NOASM(R4D_AR8_FORM_XPUSH);
      else R4D_AR_TS_NOASM(R4D_AR8_FORM_LOCKSTEP);
#undef R4D_AR_TS_NOASM
      return;
    } else {
      throw std::runtime_error("all_reduce (ARPN): four ranks only");
    }
  }
#define R4D_AR_TS_LAUNCH_F(T, LN, P, F)                                               \
  (chain ? r4dchain_ar_twoshot_wide_exact<T, LN, WS, P, F>                            \
         : r4d_ar_twoshot_wide_exact_kernel<T, LN, WS, P, F>)<<<nb, nt, 0, st>>>(     \
      (const int4*)inp, peers, (const int4*)my_scratch, (unsigned int*)my_flags,      \
      (int4*)out, (unsigned int*)seq_ctrs, sh, (int)slot_stride16,                    \
      (int)rank, (int)drain, (int)acq, (int)pub, (long long*)gate,                    \
      (unsigned int*)gate_ctr, np, (long long*)timeline)
#define R4D_AR_TS_LAUNCH_P(T, LN, P)                                                  \
  do {                                                                                \
    if constexpr (WS == 8) {                                                          \
      if (form == R4D_AR8_FORM_RING)                                                  \
        R4D_AR_TS_LAUNCH_F(T, LN, P, R4D_AR8_FORM_RING);                              \
      else if (form == R4D_AR8_FORM_SPLIT)                                            \
        R4D_AR_TS_LAUNCH_F(T, LN, P, R4D_AR8_FORM_SPLIT);                             \
      else if (form == R4D_AR8_FORM_XPUSH)                                            \
        R4D_AR_TS_LAUNCH_F(T, LN, P, R4D_AR8_FORM_XPUSH);                             \
      else                                                                            \
        R4D_AR_TS_LAUNCH_F(T, LN, P, R4D_AR8_FORM_LOCKSTEP);                          \
    } else if (form == R4D_AR8_FORM_XPUSH) {                                          \
      R4D_AR_TS_LAUNCH_F(T, LN, P, R4D_AR8_FORM_XPUSH);                               \
    } else {                                                                          \
      R4D_AR_TS_LAUNCH_F(T, LN, P, R4D_AR8_FORM_LOCKSTEP);                            \
    }                                                                                 \
  } while (0)
#define R4D_AR_TS_LAUNCH(T, LN)                                                       \
  do {                                                                                \
    if (np > 1) R4D_AR_TS_LAUNCH_P(T, LN, true);                                      \
    else R4D_AR_TS_LAUNCH_P(T, LN, false);                                            \
  } while (0)
  if (dtype == 0) R4D_AR_TS_LAUNCH(__hip_bfloat16, 8);
  else if (dtype == 1) R4D_AR_TS_LAUNCH(__half, 8);
  else if (dtype == 2) R4D_AR_TS_LAUNCH(float, 4);
  else throw std::runtime_error("all_reduce: bad dtype");
#undef R4D_AR_TS_LAUNCH
#undef R4D_AR_TS_LAUNCH_P
#undef R4D_AR_TS_LAUNCH_F
}

void r4d_ar_twoshot_3rank_exact(long peer_scratch0, long peer_scratch1, long peer_flags0,
                                long peer_flags1, long my_scratch, long my_flags, long seq_ctrs,
                                long slot_stride16, long inp, long out, long n_elem, long dtype,
                                long rank, long stream, long nblocks, long nthreads, long drain,
                                long acq, long pub) {
  const long ps[2] = {peer_scratch0, peer_scratch1};
  const long pf[2] = {peer_flags0, peer_flags1};
  /* No link gate at three ranks: the row answers 1, the engine releases by barrier. */
  ar_twoshot_launch<3>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                       dtype, rank, stream, nblocks, nthreads, drain, acq, pub, 0L, 0L, nullptr,
                       1L, 0L, 0L);
}

void r4d_ar_twoshot_4rank_exact(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                long peer_flags0, long peer_flags1, long peer_flags2,
                                long my_scratch, long my_flags, long seq_ctrs,
                                long slot_stride16, long inp, long out, long n_elem, long dtype,
                                long rank, long stream, long nblocks, long nthreads, long drain,
                                long acq, long pub, long gate, long gate_ctr, long chain, long form) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  ar_twoshot_launch<4>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                       dtype, rank, stream, nblocks, nthreads, drain, acq, pub, gate, gate_ctr,
                       nullptr, 1L, 0L, form, chain != 0);
}

/* lever ARPN (DRAFTER round 135): r4d_ar_twoshot_4rank_exact without the local assemble (unchained). On return this rank's
 * out holds its own reduced shard only; the peers' reduced shards are in this rank's region B at the launch's parity
 * (my_scratch + ((parity * 4 + owner) * slot_stride16 + sh_max) words, parity = the instance's parity word & 1 once the
 * launch is done) until this rank's next launch on the instance. Its one caller (ar_pcn_split, r4d_ar_entry.hip) launches
 * the reader (r4d_ds41_pcn_rd) right behind it in the same op. */
void r4d_ar_twoshot_4rank_exact_noasm(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                      long peer_flags0, long peer_flags1, long peer_flags2,
                                      long my_scratch, long my_flags, long seq_ctrs,
                                      long slot_stride16, long inp, long out, long n_elem,
                                      long rank, long stream, long nblocks, long nthreads, long drain,
                                      long acq, long pub, long gate, long gate_ctr, long form) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  ar_twoshot_launch<4>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                       0L, rank, stream, nblocks, nthreads, drain, acq, pub, gate, gate_ctr,
                       nullptr, 1L, 0L, form, false, true);
}

/* The coded form's conditions: bf16, a message that shards evenly into whole waves' 32 chunks
 * (256 values) a rank, and a slot that holds two coded regions. */
int r4d_ar_twoshot_coded_ok(long n_elem, long dtype, long world, long slot_stride16) {
  if (dtype != 0 || world <= 0 || n_elem % (world * 256) != 0) return 0;
  const long SL = n_elem / 8 / world;
  return 2 * r4d_arc_region_bytes(SL) <= (size_t)slot_stride16 * 16 ? 1 : 0;
}

void r4d_ar_twoshot_4rank_exact_coded(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                      long peer_flags0, long peer_flags1, long peer_flags2,
                                      long my_scratch, long my_flags, long seq_ctrs,
                                      long slot_stride16, long inp, long out, long n_elem,
                                      long rank, long stream, long nblocks, long nthreads,
                                      long drain, long acq, long pub, long gate, long gate_ctr,
                                      long chain) {
  constexpr int WS = 4;
  if (!r4d_ar_twoshot_coded_ok(n_elem, 0, WS, slot_stride16))
    throw std::runtime_error("all_reduce (coded): message or slot outside the coded form");
  if (rank < 0 || rank >= WS) throw std::runtime_error("all_reduce (coded): rank out of range");
  const long n16 = n_elem / 8, SL = n16 / WS;
  int nb = (int)nblocks;
  if (nb < 1) nb = 4;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  if (nb > SL / 32) nb = (int)(SL / 32);
  int nt = (int)nthreads;
  if (nt < 256) nt = 256;
  if (nt > 1024) nt = 1024;
  nt &= ~31;
  R4DArWidePeers<int4, WS - 1> peers{};
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  for (int i = 0; i < WS - 1; ++i) {
    if (!ps[i] || !pf[i]) throw std::runtime_error("all_reduce (coded): null peer pointer");
    peers.scratch[i] = (int4*)ps[i];
    peers.flags[i] = (unsigned int*)pf[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }
  hipStream_t st = (hipStream_t)stream;
  (chain ? r4dchain_ar_twoshot_coded<WS> : r4d_ar_twoshot_coded_kernel<WS>)<<<nb, nt, 0, st>>>(
      (const int4*)inp, peers, (const int4*)my_scratch, (unsigned int*)my_flags, (int4*)out,
      (unsigned int*)seq_ctrs, (int)n16, (int)slot_stride16, (int)rank, (int)drain, (int)acq,
      (int)pub, (long long*)gate, (unsigned int*)gate_ctr);
}

void r4d_ar_twoshot_8rank_exact(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                long peer_scratch3, long peer_scratch4, long peer_scratch5,
                                long peer_scratch6, long peer_flags0, long peer_flags1,
                                long peer_flags2, long peer_flags3, long peer_flags4,
                                long peer_flags5, long peer_flags6, long my_scratch,
                                long my_flags, long seq_ctrs, long slot_stride16, long inp,
                                long out, long n_elem, long dtype, long rank, long stream,
                                long nblocks, long nthreads, long drain, long acq, long pub,
                                const int* shard_weights, long pieces, long timeline,
                                long form) {
  const long ps[7] = {peer_scratch0, peer_scratch1, peer_scratch2, peer_scratch3,
                      peer_scratch4, peer_scratch5, peer_scratch6};
  const long pf[7] = {peer_flags0, peer_flags1, peer_flags2, peer_flags3,
                      peer_flags4, peer_flags5, peer_flags6};
  /* No link gate at eight ranks: the row answers 1, the engine releases by barrier. */
  ar_twoshot_launch<8>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                       dtype, rank, stream, nblocks, nthreads, drain, acq, pub, 0L, 0L,
                       shard_weights, pieces, timeline, form);
}

/* Lever DAR b's fp8 wire fits: bf16, the wide family at 4 ranks, a word a rank, both fp8 regions of the longest shard
 * in a slot (always where the exact wire's fit: 9 bytes a word against 16). */
int r4d_ar_twoshot_fp8_ok(long n_elem, long dtype, long world, long slot_stride16) {
  if (dtype != 0 || world != 4 || n_elem < 8 * world || n_elem % 8 || n_elem > R4D_AR_TWOSHOT_WIDE_MAX_ELEMS) return 0;
  long off[5];
  const long sh_max = r4d_ar_shard_table(n_elem / 8, 4, nullptr, off);
  return r4d_arf_slot_bytes(sh_max) <= slot_stride16 * 16 ? 1 : 0;
}

void r4d_ar_twoshot_4rank_fp8(long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_flags0,
                              long peer_flags1, long peer_flags2, long my_scratch, long my_flags, long seq_ctrs,
                              long slot_stride16, long inp, long out, long n_elem, long rank, long stream,
                              long nblocks, long nthreads, long drain, long acq, long pub, long gate,
                              long gate_ctr) {
  constexpr int WS = 4, NPEERS = 3;
  if (!r4d_ar_twoshot_fp8_ok(n_elem, 0, WS, slot_stride16))
    throw std::runtime_error("all_reduce (fp8 wire): message or slot outside the form");
  if (rank < 0 || rank >= WS) throw std::runtime_error("all_reduce (fp8 wire): rank out of range");
  long off[WS + 1];
  const long sh_max = r4d_ar_shard_table(n_elem / 8, WS, nullptr, off);
  R4DArShardOff<WS> sh{};
  for (int s = 0; s <= WS; ++s) sh.off[s] = (int)off[s];
  sh.sh_max = (int)sh_max;
  int nb = (int)nblocks;
  if (nb < 1) nb = 16;
  if (nb > sh_max) nb = (int)sh_max;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  R4DArWidePeers<int4, NPEERS> peers{};
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  for (int i = 0; i < NPEERS; ++i) {
    if (!ps[i] || !pf[i]) throw std::runtime_error("all_reduce (fp8 wire): null peer pointer");
    peers.scratch[i] = (int4*)ps[i];
    peers.flags[i] = (unsigned int*)pf[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }
  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "all_reduce (fp8 wire)", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "all_reduce (fp8 wire)", "my_flags");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(ps[i], slot_bytes, "all_reduce (fp8 wire)", "peer scratch");
    r4d_ar_check_extent(pf[i], flag_bytes, "all_reduce (fp8 wire)", "peer flags");
  }
  hipStream_t st = (hipStream_t)stream;
  r4d_ar_twoshot_fp8_kernel<WS><<<nb, nt, 0, st>>>((const int4*)inp, peers, (const int4*)my_scratch,
                                                   (unsigned int*)my_flags, (int4*)out, (unsigned int*)seq_ctrs, sh,
                                                   (int)slot_stride16, (int)rank, (int)drain, (int)acq, (int)pub,
                                                   (long long*)gate, (unsigned int*)gate_ctr);
}

/* Lever ARO (DRAFTER round 174): the fp8 wire's one-shot fits where the two-shot's does and region A holds the whole
 * coded message (9 bytes a word) in a slot. */
int r4d_ar_oneshot_fp8_ok(long n_elem, long dtype, long world, long slot_stride16) {
  if (!r4d_ar_twoshot_fp8_ok(n_elem, dtype, world, slot_stride16)) return 0;
  return r4d_arf_rb(n_elem / 8) <= slot_stride16 * 16 ? 1 : 0;
}

void r4d_ar_oneshot_4rank_fp8(long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_flags0,
                              long peer_flags1, long peer_flags2, long my_scratch, long my_flags, long seq_ctrs,
                              long slot_stride16, long inp, long out, long n_elem, long rank, long stream,
                              long nblocks, long nthreads, long drain, long acq, long pub, long gate,
                              long gate_ctr) {
  constexpr int WS = 4, NPEERS = 3;
  if (!r4d_ar_oneshot_fp8_ok(n_elem, 0, WS, slot_stride16))
    throw std::runtime_error("all_reduce (fp8 wire, one-shot): message or slot outside the form");
  if (rank < 0 || rank >= WS) throw std::runtime_error("all_reduce (fp8 wire, one-shot): rank out of range");
  const long n_words = n_elem / 8;
  int nb = (int)nblocks;
  if (nb < 1) nb = 16;
  if (nb > n_words) nb = (int)n_words;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  R4DArWidePeers<int4, NPEERS> peers{};
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  for (int i = 0; i < NPEERS; ++i) {
    if (!ps[i] || !pf[i]) throw std::runtime_error("all_reduce (fp8 wire, one-shot): null peer pointer");
    peers.scratch[i] = (int4*)ps[i];
    peers.flags[i] = (unsigned int*)pf[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }
  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "all_reduce (fp8 wire, one-shot)", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "all_reduce (fp8 wire, one-shot)", "my_flags");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(ps[i], slot_bytes, "all_reduce (fp8 wire, one-shot)", "peer scratch");
    r4d_ar_check_extent(pf[i], flag_bytes, "all_reduce (fp8 wire, one-shot)", "peer flags");
  }
  hipStream_t st = (hipStream_t)stream;
  r4d_ar_oneshot_fp8_kernel<WS><<<nb, nt, 0, st>>>((const int4*)inp, peers, (const int4*)my_scratch,
                                                   (unsigned int*)my_flags, (int4*)out, (unsigned int*)seq_ctrs,
                                                   (int)n_words, (int)slot_stride16, (int)rank, (int)drain, (int)acq,
                                                   (int)pub, (long long*)gate, (unsigned int*)gate_ctr);
}

/* moe_gather_all_reduce's two-shot form fits: a slot list in the block's LDS (M rows, M * top_k
 * slots), a message of at least a word a rank, and both regions of its longest shard in a slot. */
int r4d_ar_gather_twoshot_ok(long M, long n, long top_k, long slot_stride16) {
  if (M < 1 || n < 8 || n % 8 || top_k < 1 || top_k > R4D_ARG_SLOTS) return 0;
  if (M > R4D_ARGL_ROWS || M * top_k > R4D_ARGL_TAB) return 0;
  const long n16 = M * n / 8;
  if (n16 < 4 || M * n > R4D_AR_TWOSHOT_WIDE_MAX_ELEMS) return 0;
  long off[5];
  const long sh_max = r4d_ar_shard_table(n16, 4, nullptr, off);
  return 2 * sh_max <= slot_stride16 ? 1 : 0;
}

void r4d_ar_gather_twoshot_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                 long peer_flags0, long peer_flags1, long peer_flags2,
                                 long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                                 long y, long M, long n, long ye, long ew, long sorted, long sh,
                                 long sg, long ye_ld, long ew_ld, long sh_ld, long sg_ld,
                                 long top_k, long sig, long rank, long stream, long nblocks,
                                 long nthreads, long drain, long acq, long pub, long gate,
                                 long gate_ctr) {
  constexpr int WS = 4, NPEERS = 3;
  if (rank < 0 || rank >= WS)
    throw std::runtime_error("moe_gather_ar (two-shot): rank " + std::to_string(rank) +
                             " out of range for four ranks");
  if (!r4d_ar_gather_twoshot_ok(M, n, top_k, slot_stride16))
    throw std::runtime_error("moe_gather_ar (two-shot): M " + std::to_string(M) + ", n " +
                             std::to_string(n) + ", top_k " + std::to_string(top_k) +
                             " outside the form (slot list, word a rank, slot stride)");
  if (!ye || !ew || !sorted || ye_ld % 8 || (sh && sh_ld < n) || (sh != 0) != (sg != 0))
    throw std::runtime_error("moe_gather_ar (two-shot): the gather's operands are not 16B rows");
  const long n16 = M * n / 8;
  long off[WS + 1];
  const long sh_max = r4d_ar_shard_table(n16, WS, nullptr, off);
  R4DArShardOff<WS> shd{};
  for (int s = 0; s <= WS; ++s) shd.off[s] = (int)off[s];
  shd.sh_max = (int)sh_max;

  int nb = (int)nblocks;
  if (nb < 1) nb = 2;
  if (nb > sh_max) nb = (int)sh_max;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;

  R4DArWidePeers<int4, NPEERS> peers{};
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  for (int i = 0; i < NPEERS; ++i) {
    if (!ps[i] || !pf[i])
      throw std::runtime_error("moe_gather_ar (two-shot): null peer scratch/flag pointer at index " +
                               std::to_string(i));
    peers.scratch[i] = (int4*)ps[i];
    peers.flags[i] = (unsigned int*)pf[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }
  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "moe_gather_ar", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "moe_gather_ar", "my_flags");
  r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "moe_gather_ar", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(ps[i], slot_bytes, "moe_gather_ar", "peer scratch");
    r4d_ar_check_extent(pf[i], flag_bytes, "moe_gather_ar", "peer flags");
  }

  /* Zeroed including padding: passed by value, so its tail padding is part of the kernel-argument
   * bytes a recorded pass's audit compares (as ar_gather_hc_write_wide_launch's). `sig` bit 0: the
   * shared gate's sigmoid; bit 1: f32 slot weights. */
  R4dArGather G;
  std::memset(&G, 0, sizeof G);
  G.ye = (const unsigned short*)ye;
  G.ew = (const unsigned short*)ew;
  G.sorted = (const int*)sorted;
  G.sh = (const unsigned short*)sh;
  G.sg = (const unsigned short*)sg;
  G.ye_ld = ye_ld; G.ew_ld = ew_ld; G.sh_ld = sh_ld; G.sg_ld = sg_ld;
  G.top_k = (int)top_k; G.T = (int)(M * top_k); G.sig = (int)(sig & 1); G.ew_f32 = (int)((sig >> 1) & 1);

  hipStream_t st = (hipStream_t)stream;
  r4d_ar_gather_twoshot_kernel<WS><<<nb, nt, 0, st>>>(
      (int4*)y, peers, (const int4*)my_scratch, (unsigned int*)my_flags, (unsigned int*)seq_ctrs,
      shd, (int)(n / 8), (int)slot_stride16, (int)rank, (int)drain, (int)acq, (int)pub, G,
      (long long*)gate, (unsigned int*)gate_ctr);
}

/* Lever DAR b: moe_gather_all_reduce's two-shot form on the fp8 wire; the exact form's conditions + the fp8 regions. */
int r4d_ar_gather_twoshot_fp8_ok(long M, long n, long top_k, long slot_stride16) {
  if (!r4d_ar_gather_twoshot_ok(M, n, top_k, slot_stride16)) return 0;
  long off[5];
  const long sh_max = r4d_ar_shard_table(M * n / 8, 4, nullptr, off);
  return r4d_arf_slot_bytes(sh_max) <= slot_stride16 * 16 ? 1 : 0;
}

// ---- lever ARO (DRAFTER round 174): moe_gather_all_reduce's ONE-SHOT form on the fp8 wire -- every word of the block's range
// of the WHOLE message gathered once (r4d_ar_gather_word_list, as the two-shot gathers), kept bf16 in y4 and pushed coded into
// every peer's region A; ONE handshake (2s); then every word folded here with the two-shot owner's arithmetic (own word coded
// from y4, peers' decoded, fp32 ascending rank from 0.0f, dequant(quant(sum))) -> the two-shot gather's bytes on every rank.
template <int WS>
__global__ void r4d_ar_gather_oneshot_fp8_kernel(
    int4* __restrict__ y4, R4DArWidePeers<int4, WS - 1> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs, int n_words, int wpr, int slot_stride16,
    int rank, int drain, int acq, int pub, R4dArGather G, long long* gate, unsigned int* gate_ctr) {
  constexpr int NPEERS = WS - 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  __shared__ int   s_i[R4D_ARGL_TAB];
  __shared__ float s_w[R4D_ARGL_TAB];
  __shared__ int   s_n[R4D_ARGL_ROWS];
  __shared__ float s_g[R4D_ARGL_ROWS];
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
  const unsigned int v = 2u * s_seq;
  const int parity = (int)s_slot;
  r4d_ar_gather_list(G, s_i, s_w, s_n, s_g);
  const int K = G.top_k;
  const int w = (n_words + nb - 1) / nb;
  const int w0 = b * w;
  int w1 = w0 + w; if (w1 > n_words) w1 = n_words;
  const size_t slot_b = (size_t)slot_stride16 * 16u;
  unsigned char* pa[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pa[p] = reinterpret_cast<unsigned char*>(peers.scratch[p]) + ((size_t)parity * WS + rank) * slot_b;
  const unsigned char* mb = reinterpret_cast<const unsigned char*>(my_base) + (size_t)parity * WS * slot_b;
  for (int k = w0 + tid; k < w1; k += nt) {
    const int row = k / wpr, i0 = (k - row * wpr) * 8;
    const int4 g = r4d_ar_gather_word_list(G, s_i + row * K, s_w + row * K, s_n[row], G.sh ? s_g[row] : 0.0f, row, i0);
    y4[k] = g;
    float x[8]; r4d_arf_bf16x8(g, x);
    int2 d; unsigned sc; r4d_arf_enc8(x, d, sc);
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
      reinterpret_cast<int2*>(pa[p])[k] = d;
      pa[p][(size_t)8 * n_words + k] = (unsigned char)sc;
    }
  }
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, v, drain, acq, pub);
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
  for (int k = w0 + tid; k < w1; k += nt) {
    float acc[8];
#pragma unroll
    for (int l = 0; l < 8; ++l) acc[l] = 0.0f;
#pragma unroll
    for (int r = 0; r < WS; ++r) {
      int2 d; unsigned sc;
      if (r == rank) {
        float x[8]; r4d_arf_bf16x8(y4[k], x);
        r4d_arf_enc8(x, d, sc);
      } else {
        const unsigned char* ra = mb + (size_t)r * slot_b;
        d = reinterpret_cast<const int2*>(ra)[k];
        sc = ra[(size_t)8 * n_words + k];
      }
      float x[8]; r4d_arf_dec8(d, sc, x);
#pragma unroll
      for (int l = 0; l < 8; ++l) acc[l] += x[l];
    }
    int2 d; unsigned sc; r4d_arf_enc8(acc, d, sc);
    float o[8]; r4d_arf_dec8(d, sc, o);
    y4[k] = r4d_arf_to_bf16x8(o);
  }
}

int r4d_ar_gather_oneshot_fp8_ok(long M, long n, long top_k, long slot_stride16) {
  if (!r4d_ar_gather_twoshot_fp8_ok(M, n, top_k, slot_stride16)) return 0;
  return r4d_arf_rb(M * n / 8) <= slot_stride16 * 16 ? 1 : 0;
}

void r4d_ar_gather_oneshot_4rank_fp8(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                     long peer_flags0, long peer_flags1, long peer_flags2,
                                     long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                                     long y, long M, long n, long ye, long ew, long sorted, long sh,
                                     long sg, long ye_ld, long ew_ld, long sh_ld, long sg_ld,
                                     long top_k, long sig, long rank, long stream, long nblocks,
                                     long nthreads, long drain, long acq, long pub, long gate,
                                     long gate_ctr) {
  constexpr int WS = 4, NPEERS = 3;
  if (rank < 0 || rank >= WS) throw std::runtime_error("moe_gather_ar (one-shot, fp8 wire): rank out of range");
  if (!r4d_ar_gather_oneshot_fp8_ok(M, n, top_k, slot_stride16))
    throw std::runtime_error("moe_gather_ar (one-shot, fp8 wire): the call is outside the form");
  if (!ye || !ew || !sorted || ye_ld % 8 || (sh && sh_ld < n) || (sh != 0) != (sg != 0))
    throw std::runtime_error("moe_gather_ar (one-shot, fp8 wire): the gather's operands are not 16B rows");
  const long n_words = M * n / 8;
  int nb = (int)nblocks;
  if (nb < 1) nb = 16;
  if (nb > n_words) nb = (int)n_words;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  R4DArWidePeers<int4, NPEERS> peers{};
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  for (int i = 0; i < NPEERS; ++i) {
    if (!ps[i] || !pf[i]) throw std::runtime_error("moe_gather_ar (one-shot, fp8 wire): null peer pointer");
    peers.scratch[i] = (int4*)ps[i];
    peers.flags[i] = (unsigned int*)pf[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }
  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "moe_gather_ar (one-shot, fp8 wire)", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "moe_gather_ar (one-shot, fp8 wire)", "my_flags");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(ps[i], slot_bytes, "moe_gather_ar (one-shot, fp8 wire)", "peer scratch");
    r4d_ar_check_extent(pf[i], flag_bytes, "moe_gather_ar (one-shot, fp8 wire)", "peer flags");
  }
  R4dArGather G;
  std::memset(&G, 0, sizeof G);
  G.ye = (const unsigned short*)ye;
  G.ew = (const unsigned short*)ew;
  G.sorted = (const int*)sorted;
  G.sh = (const unsigned short*)sh;
  G.sg = (const unsigned short*)sg;
  G.ye_ld = ye_ld; G.ew_ld = ew_ld; G.sh_ld = sh_ld; G.sg_ld = sg_ld;
  G.top_k = (int)top_k; G.T = (int)(M * top_k); G.sig = (int)(sig & 1); G.ew_f32 = (int)((sig >> 1) & 1);
  hipStream_t st = (hipStream_t)stream;
  r4d_ar_gather_oneshot_fp8_kernel<WS><<<nb, nt, 0, st>>>(
      (int4*)y, peers, (const int4*)my_scratch, (unsigned int*)my_flags, (unsigned int*)seq_ctrs,
      (int)n_words, (int)(n / 8), (int)slot_stride16, (int)rank, (int)drain, (int)acq, (int)pub, G,
      (long long*)gate, (unsigned int*)gate_ctr);
}

void r4d_ar_gather_twoshot_4rank_fp8(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                     long peer_flags0, long peer_flags1, long peer_flags2,
                                     long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                                     long y, long M, long n, long ye, long ew, long sorted, long sh,
                                     long sg, long ye_ld, long ew_ld, long sh_ld, long sg_ld,
                                     long top_k, long sig, long rank, long stream, long nblocks,
                                     long nthreads, long drain, long acq, long pub, long gate,
                                     long gate_ctr) {
  constexpr int WS = 4, NPEERS = 3;
  if (rank < 0 || rank >= WS) throw std::runtime_error("moe_gather_ar (two-shot, fp8 wire): rank out of range");
  if (!r4d_ar_gather_twoshot_fp8_ok(M, n, top_k, slot_stride16))
    throw std::runtime_error("moe_gather_ar (two-shot, fp8 wire): the call is outside the form");
  if (!ye || !ew || !sorted || ye_ld % 8 || (sh && sh_ld < n) || (sh != 0) != (sg != 0))
    throw std::runtime_error("moe_gather_ar (two-shot, fp8 wire): the gather's operands are not 16B rows");
  long off[WS + 1];
  const long sh_max = r4d_ar_shard_table(M * n / 8, WS, nullptr, off);
  R4DArShardOff<WS> shd{};
  for (int s = 0; s <= WS; ++s) shd.off[s] = (int)off[s];
  shd.sh_max = (int)sh_max;
  int nb = (int)nblocks;
  if (nb < 1) nb = 16;
  if (nb > sh_max) nb = (int)sh_max;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  R4DArWidePeers<int4, NPEERS> peers{};
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  for (int i = 0; i < NPEERS; ++i) {
    if (!ps[i] || !pf[i]) throw std::runtime_error("moe_gather_ar (two-shot, fp8 wire): null peer pointer");
    peers.scratch[i] = (int4*)ps[i];
    peers.flags[i] = (unsigned int*)pf[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }
  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "moe_gather_ar (fp8 wire)", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "moe_gather_ar (fp8 wire)", "my_flags");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(ps[i], slot_bytes, "moe_gather_ar (fp8 wire)", "peer scratch");
    r4d_ar_check_extent(pf[i], flag_bytes, "moe_gather_ar (fp8 wire)", "peer flags");
  }
  R4dArGather G;
  std::memset(&G, 0, sizeof G);
  G.ye = (const unsigned short*)ye;
  G.ew = (const unsigned short*)ew;
  G.sorted = (const int*)sorted;
  G.sh = (const unsigned short*)sh;
  G.sg = (const unsigned short*)sg;
  G.ye_ld = ye_ld; G.ew_ld = ew_ld; G.sh_ld = sh_ld; G.sg_ld = sg_ld;
  G.top_k = (int)top_k; G.T = (int)(M * top_k); G.sig = (int)(sig & 1); G.ew_f32 = (int)((sig >> 1) & 1);
  hipStream_t st = (hipStream_t)stream;
  r4d_ar_gather_twoshot_fp8_kernel<WS><<<nb, nt, 0, st>>>(
      (int4*)y, peers, (const int4*)my_scratch, (unsigned int*)my_flags, (unsigned int*)seq_ctrs,
      shd, (int)(n / 8), (int)slot_stride16, (int)rank, (int)drain, (int)acq, (int)pub, G,
      (long long*)gate, (unsigned int*)gate_ctr);
}
