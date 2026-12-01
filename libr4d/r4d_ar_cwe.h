#pragma once
// r4d_ar_cwe.h (qwen-amd lever CWE, 01.12.2026): the SP rows' raw reduce-scatter on the served LOSSLESS coded wire
// (r4d_ar_coded.h: a bf16 value in 12 bits -- sign, 7 mantissa bits, a 4-bit offset on its 64-value group's base exponent --
// + one base byte a group; a group holding a subnormal, an inf / NaN or an exponent range past 14 travels raw in the region's
// shadow), with the CODING OFF THE LANE. COMM-LANE 228 priced the in-collective coded form at ~+90 % a call (the lane's few
// blocks code too slowly); here
//   (1) cwe_enc_wave  -- a WHOLE-CARD pre-pass codes this rank's contribution to every peer-owned shard into a LOCAL staging
//                        region a peer (r4d_arc_region layout, the instance's coarse-grained locpack);
//   (2) cwe_push_*    -- the lane kernel copies its block's part of each staging region into the owner's slot: the packed
//                        words (12 bytes a chunk), the base words, and the shadow chunks of RAW groups only (the bytes on
//                        the link: ~0.76 of the raw form's on real text, GO23);
//   (3) cwe_fold_range -- the owner folds its own words (raw, from the buffer) and each peer's DECODED words in fp32 in
//                        ascending source rank from 0.0f and rounds once: the raw reduce-scatter's arithmetic on the same bf16
//                        values (decode gives back every input word, r4d_ar_coded.h), so the bytes are the raw form's.
// A block's chunk range is whole 32-chunk waves over the LONGEST shard (cwe_block_range), the same on every rank, so a
// block's fold reads exactly what the same block of every peer pushed before its flag.
#include "r4d_ar_coded.h"
#include <hip/hip_bf16.h>

#define CWE_EPL 8      /* bf16 values a 16-byte chunk */
#define CWE_GROUP 32   /* the SP rows' 32-element groups (TI8_GROUP): a shard is whole groups, 4 chunks a group */
// r4d_ar_ti8.h's ti8_load8 / ti8_store8 for bf16, word for word (the raw kernel's fold widens and rounds with these):
// a lane's 8 consecutive values widened exactly, and the fp32 accumulators rounded to bf16 by the bf16 conversion
__device__ __forceinline__ void cwe_load8(const __hip_bfloat16* p, float* out) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const unsigned int w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[2 * j] = __uint_as_float((w[j] & 0xFFFFu) << 16);
    out[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
  }
}
__device__ __forceinline__ void cwe_store8(__hip_bfloat16* p, const float* v) {
  union {
    uint4 u;
    __hip_bfloat16 t[8];
  } o;
#pragma unroll
  for (int i = 0; i < 8; ++i) o.t[i] = (__hip_bfloat16)v[i];
  *reinterpret_cast<uint4*>(p) = o.u;
}

// chunks (16 bytes = 8 bf16) [c0, c1) of a shard of SLmax chunks for block b of nb: whole waves, the same on every rank
__host__ __device__ __forceinline__ void cwe_block_range(int SLmax, int nb, int b, int& c0, int& c1) {
  int w = (SLmax + nb - 1) / nb;
  w = (w + 31) & ~31;
  c0 = b * w < SLmax ? b * w : SLmax;
  c1 = c0 + w < SLmax ? c0 + w : SLmax;
}

// a wave codes 32 consecutive chunks [32 w, 32 w + 32) of one source shard (SL chunks) into its region; every lane calls
__device__ __forceinline__ void cwe_enc_wave(const int4* __restrict__ src, char* __restrict__ region, int SL, int w) {
  const int lane = (int)(threadIdx.x & 31u);
  const int k = 32 * w + lane;
  const bool valid = k < SL;
  const int4 v = valid ? src[k] : make_int4(0, 0, 0, 0);
  R4dArcRegion dst[1] = {r4d_arc_region(region, SL)};
  r4d_arc_put<1>(dst, 32 * w, r4d_arc_enc(v, valid), v, valid);
}

// the packed words of chunks [c0, c1) are 16-byte units [3 c0 / 4, 3 c1 / 4) (c0 a multiple of 32, c1 one or SL, SL a
// multiple of 4: whole units); their base words [c0 / 32, ceil(c1 / 32)); their groups [c0 / 8, ceil(c1 / 8))
__host__ __device__ __forceinline__ int cwe_pk_lo(int c0) { return (3 * c0) / 4; }
__host__ __device__ __forceinline__ int cwe_pk_hi(int c0, int c1) { return c1 > c0 ? (3 * c1) / 4 : (3 * c0) / 4; }

// the base words and the raw groups' shadow chunks of [c0, c1), thread tid of nt; P16(void* dst, uint4 v), P4(unsigned* dst, unsigned v)
template <typename P16, typename P4>
__device__ __forceinline__ void cwe_push_meta(const char* __restrict__ stage, char* __restrict__ dst, int SL, int c0, int c1,
                                              int tid, int nt, P16 push16, P4 push4, int drop_shadow = 0) {
  if (c1 <= c0) return;
  const R4dArcRegion s = r4d_arc_region(stage, SL), d = r4d_arc_region(dst, SL);
  for (int i = c0 / 32 + tid; i < (c1 + 31) / 32; i += nt) push4(d.bases + i, s.bases[i]);
  const unsigned char* sb = reinterpret_cast<const unsigned char*>(s.bases);
  for (int g = c0 / 8 + tid; g < (c1 + 7) / 8; g += nt) {
    if (sb[g] != 0xFFu || drop_shadow) continue;
    const int e = 8 * g + 8 < c1 ? 8 * g + 8 : c1;
    for (int k = 8 * g; k < e; ++k) push16(d.shadow + k, *reinterpret_cast<const uint4*>(s.shadow + k));
  }
}

// the owner's fold of its shard's chunks [c0, c1) (SL chunks): its own words raw from `mine`, peer r's decoded from regions[r]
// (regions[rank] unused); every lane of a wave iterates together (r4d_arc_get exchanges across the wave)
template <int WS>
__device__ __forceinline__ void cwe_fold_range(__hip_bfloat16* __restrict__ mine, const char* const* regions, int rank, int SL, int c0,
                                               int c1, int tid, int nt, int sl_skew = 0) {
  const int lane = tid & 31;
  R4dArcRegion src[WS];
#pragma unroll
  for (int r = 0; r < WS; ++r) src[r] = r4d_arc_region(r == rank ? regions[(rank + 1) % WS] : regions[r], SL + sl_skew);   /* skew: the host test's control only */
  for (int k = c0 + tid; k - lane < c1; k += nt) {
    const bool valid = k < c1;
    const int k0 = k - lane;
    float acc[CWE_EPL];
#pragma unroll
    for (int i = 0; i < CWE_EPL; ++i) acc[i] = 0.f;
    for (int r = 0; r < WS; ++r) {
      float v[CWE_EPL];
      if (r == rank) {
        if (valid) cwe_load8(mine + (long)k * CWE_EPL, v);
        else for (int i = 0; i < CWE_EPL; ++i) v[i] = 0.f;
      } else {
        const int4 x = r4d_arc_get(src[r], k0, valid);
        cwe_load8(reinterpret_cast<const __hip_bfloat16*>(&x), v);
      }
#pragma unroll
      for (int i = 0; i < CWE_EPL; ++i) acc[i] += v[i];
    }
    if (valid) cwe_store8(mine + (long)k * CWE_EPL, acc);
  }
}
