/* aql_link_w.h -- dev1129 XPF (lever XKP, 29.11.2026): lever SDK's gated link copy (aql_copy_link_gated in aql_blit.hip: one
 * workgroup of 128 threads, 16 loads in flight each = 32 KiB, the link gate polled before each piece) spread over W workgroups.
 *
 * Workgroup b of W copies one contiguous stretch of whole 32-KiB rounds (xkp_chunk: the rounds split as evenly as W allows, the
 * last stretch ends at the copy's end); inside it the loop is aql_copy_link_gated's -- every thread issues its 16 loads before its
 * first store, the copy's last partial round clamps its load indices -- with the piece cut to the workgroup's share of the list's
 * piece (xkp_piece), so all W together move about one piece between two looks at the gate. Each 16-byte word of [0, n) is
 * copied by exactly one thread of one workgroup, once; nothing outside [0, n) is written. The consumer waits for the whole kernel
 * (stream order), so which workgroup lands first does not matter: the same bytes as one workgroup (rule A).
 *
 * A header of its own so tests/r4d_emu/test_xkpcopy.cpp runs this exact kernel on the host emulator. */
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

namespace rad_xkp {

typedef unsigned u32x4w __attribute__((ext_vector_type(4)));
constexpr int kWThreads = 128, kWDepth = 16;
constexpr uint64_t kWRound = (uint64_t)kWThreads * kWDepth;   /* 16-byte words a round: 32 KiB */
constexpr unsigned kWMax = 16;

/* The words [lo, hi) workgroup b of W copies of an n-word copy: whole rounds, contiguous, disjoint, together [0, n). */
__host__ __device__ inline void xkp_chunk(uint64_t n, unsigned W, unsigned b, uint64_t* lo, uint64_t* hi) {
    const uint64_t rounds = (n + kWRound - 1) / kWRound;
    const uint64_t per = W ? (rounds + W - 1) / W : rounds;
    uint64_t l = (uint64_t)b * per * kWRound, h = l + per * kWRound;
    if (l > n) l = n;
    if (h > n) h = n;
    *lo = l;
    *hi = h;
}

/* A workgroup's piece between two looks at the gate: its 1 / W of the list's piece (words), whole rounds, at least one. */
__host__ __device__ inline uint64_t xkp_piece(uint64_t piece_words, unsigned W) {
    const uint64_t p = (W ? piece_words / W : piece_words) / kWRound * kWRound;
    return p ? p : kWRound;
}

__global__ __launch_bounds__(kWThreads) void aql_copy_link_gated_w(const u32x4w* __restrict__ src, u32x4w* __restrict__ dst,
                                                                  uint64_t n, const int64_t* gate, uint64_t piece) {
    uint64_t lo = 0, hi = 0;
    xkp_chunk(n, gridDim.x, blockIdx.x, &lo, &hi);
    for (uint64_t p0 = lo; p0 < hi; p0 += piece) {
        if (gate) {
            if (threadIdx.x == 0)
                while (__hip_atomic_load(gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) & 1) __builtin_amdgcn_s_sleep(8);
            __syncthreads();
        }
        const uint64_t pe = hi - p0 < piece ? hi : p0 + piece;
        uint64_t i = p0 + threadIdx.x;
        for (; i + (uint64_t)(kWDepth - 1) * kWThreads < pe; i += kWRound) {
            u32x4w v[kWDepth];
#pragma unroll
            for (int k = 0; k < kWDepth; ++k) v[k] = src[i + (uint64_t)k * kWThreads];
#pragma unroll
            for (int k = 0; k < kWDepth; ++k) dst[i + (uint64_t)k * kWThreads] = v[k];
        }
        if (i < pe) {   /* the copy's last, partial round (stretches and pieces are whole rounds, so only at n) */
            u32x4w v[kWDepth];
#pragma unroll
            for (int k = 0; k < kWDepth; ++k) {
                const uint64_t j = i + (uint64_t)k * kWThreads;
                v[k] = src[j < pe ? j : pe - 1];
            }
#pragma unroll
            for (int k = 0; k < kWDepth; ++k) {
                const uint64_t j = i + (uint64_t)k * kWThreads;
                if (j < pe) dst[j] = v[k];
            }
        }
    }
}

}  // namespace rad_xkp
