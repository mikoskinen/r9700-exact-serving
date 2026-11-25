/* kvram_apply.hip -- KVRAM's residency records on the card (exec.h): one wave a (record, layer). */
#include <hip/hip_runtime.h>

#include "kvram/exec.h"

namespace {

/* Clears: res[b] = -1. One thread a record. */
__global__ __launch_bounds__(256) void rad_kvram_clear(rad::KvramDesc d, const int32_t* __restrict__ rec, long n) {
    const long i = (long)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int32_t b = rec[2 * i], s = rec[2 * i + 1];
    if (s >= 0 || b < 0 || b >= d.n_blocks) return;
    d.res[b] = -1;
}

/* Promotions: every layer's mirror row of b into slot s (16 bytes a lane), then res[b] = s (layer 0's wave).
 * No reader runs inside this launch, so the order of the stores within it does not matter. */
__global__ __launch_bounds__(256) void rad_kvram_promote(rad::KvramDesc d, const int32_t* __restrict__ rec, long n,
                                                         int skip_copy) {
    const long w = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    if (w >= n * d.layers) return;
    const long i = w / d.layers;
    const int l = (int)(w % d.layers);
    const int32_t b = rec[2 * i], s = rec[2 * i + 1];
    if (s < 0 || b < 0 || b >= d.n_blocks || s >= d.n_slots) return;
    if (!skip_copy) {
        const uint4* src = (const uint4*)(d.host + (long)l * d.host_stride + (long)b * d.row);
        uint4* dst = (uint4*)(d.slots + (long)l * d.slot_stride + (long)s * d.row);
        const long q = d.row / 16;
        for (long k = lane; k < q; k += 32) dst[k] = src[k];
    }
    if (l == 0 && lane == 0) d.res[b] = s;
}

}  // namespace

extern "C" int rad_kvram_apply_launch(const rad::KvramDesc* d, const int32_t* rec, int64_t n, int promote,
                                      int skip_copy, void* stream) {
    if (!d || !rec || n <= 0) return 0;
    if (!promote) {
        hipLaunchKernelGGL(rad_kvram_clear, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, (hipStream_t)stream, *d, rec,
                           (long)n);
    } else {
        const long waves = (long)n * d->layers;
        hipLaunchKernelGGL(rad_kvram_promote, dim3((unsigned)((waves + 7) / 8)), dim3(256), 0, (hipStream_t)stream, *d, rec,
                           (long)n, skip_copy);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
