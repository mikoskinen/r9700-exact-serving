/* xprefetch.hip -- the expert prefetch's kernels. See xprefetch.h. */
#include <hip/hip_runtime.h>
#include <math.h>

#include "xprefetch.h"

namespace {

__device__ __forceinline__ float xp_bf(uint32_t x) { return __uint_as_float(x << 16); }

/* logits[r, e] = h[r, :] . w[e, :], bf16 in, fp32 accumulation. A block takes 16 experts, two per
 * 32-lane group. Each lane issues all its weight loads first (n_embd / 256 16-byte loads per expert,
 * held in registers) so the kernel waits on memory once; rows are staged in LDS in as few 40 KiB
 * chunks as fit (16 rows of 2560 need two). Requires n_embd % 256 == 0 and n_embd <= 4096 (the
 * launcher checks). The grid is wide on purpose: the router input is read in place and overwritten
 * once the block's GEMMs finish, so a narrower grid waiting for CUs reads it too late. */
constexpr uint32_t kLgE = 16, kLgJ = 16, kLgLds = 40u << 10;
/* On gfx9-4-generic LLVM does not unroll the row loop inside the unrolled K loop and warns per
 * copy; other targets unroll it. Silenced for this kernel only. */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
__global__ __launch_bounds__(256) void xp_logits(const uint16_t* __restrict__ h,
                                                 const uint16_t* __restrict__ w, float* __restrict__ lg,
                                                 uint32_t rows, uint32_t n_embd, uint32_t ne) {
    __shared__ uint4 s_h[kLgLds / 16];
    const uint32_t lane = threadIdx.x % 32u, grp = threadIdx.x / 32u;
    const uint32_t e0 = blockIdx.x * kLgE + grp * 2u;
    const uint32_t J = n_embd / 256u;
    uint4 wv[2][kLgJ];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (uint32_t j = 0; j < kLgJ; ++j)
            if (j < J && e0 + a < ne) wv[a][j] = ((const uint4*)(w + (size_t)(e0 + a) * n_embd))[j * 32u + lane];
    float acc[2][rad::kXpRows];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int r = 0; r < rad::kXpRows; ++r) acc[a][r] = 0.f;
    /* A chunk is a whole number of 32-unit columns (one j) for every row. */
    const uint32_t jc = max(1u, min(J, (kLgLds / 16u) / (rows * 32u)));
    for (uint32_t j0 = 0; j0 < J; j0 += jc) {
        const uint32_t j1 = min(J, j0 + jc), w32 = (j1 - j0) * 32u;
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < rows * w32; i += blockDim.x) {
            const uint32_t r = i / w32, c = i % w32;
            s_h[r * w32 + c] = ((const uint4*)(h + (size_t)r * n_embd))[j0 * 32u + c];
        }
        __syncthreads();
#pragma unroll
        for (uint32_t j = 0; j < kLgJ; ++j) {
            if (j < j0 || j >= j1) continue;
            float wf[2][8];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const uint32_t x[4] = { wv[a][j].x, wv[a][j].y, wv[a][j].z, wv[a][j].w };
#pragma unroll
                for (int t = 0; t < 4; ++t) { wf[a][2 * t] = xp_bf(x[t] & 0xffffu); wf[a][2 * t + 1] = xp_bf(x[t] >> 16); }
            }
#pragma unroll
            for (int r = 0; r < rad::kXpRows; ++r) {
                if ((uint32_t)r >= rows) break;
                const uint4 hv = s_h[r * w32 + (j - j0) * 32u + lane];
                const uint32_t y[4] = { hv.x, hv.y, hv.z, hv.w };
                float hf[8];
#pragma unroll
                for (int t = 0; t < 4; ++t) { hf[2 * t] = xp_bf(y[t] & 0xffffu); hf[2 * t + 1] = xp_bf(y[t] >> 16); }
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    float d = 0.f;
#pragma unroll
                    for (int t = 0; t < 8; ++t) d += wf[a][t] * hf[t];
                    acc[a][r] += d;
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const uint32_t e = e0 + (uint32_t)a;
        /* No unroll pragma: the early exit at `rows` makes the compiler refuse it. */
        for (int r = 0; r < rad::kXpRows; ++r) {
            if ((uint32_t)r >= rows) break;
            float v = acc[a][r];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
            if (lane == 0 && e < ne) lg[(size_t)r * ne + e] = v;
        }
    }
}
#pragma clang diagnostic pop

/* The wide form (rad_xp_logits2_launch): logits[r, e] = h[r, :] . w[e, :] for up to kXpMaxRows rows and
 * n_embd % 256 == 0 up to 8192 (DeepSeek-V4.1: 5120), the projection bf16 or f32, fp32 accumulation. A wave
 * takes one expert, a block eight. Rows go in chunks of kL2Rows (the accumulators stay in registers: a fully
 * unrolled 16), each chunk's rows through LDS 256 columns at a time (16 x 512 bytes), each lane holding its
 * 8 columns of the expert's weights while it runs over the chunk's rows. The values only rank experts for a
 * copy, so nothing here has a bit-for-bit duty. */
constexpr uint32_t kL2Cols = 256, kL2Rows = 16;
template <bool F32>
__global__ __launch_bounds__(256) void xp_logits2(const uint16_t* __restrict__ h, const void* __restrict__ wv,
                                                  float* __restrict__ lg, uint32_t rows, uint32_t n_embd,
                                                  uint32_t ne) {
    __shared__ uint4 s_h[kL2Rows * (kL2Cols / 8u)];
    const uint32_t lane = threadIdx.x % 32u, wave = threadIdx.x / 32u;
    const uint32_t e = blockIdx.x * 8u + wave;
    for (uint32_t rb = 0; rb < rows; rb += kL2Rows) {
        const uint32_t nr = min(kL2Rows, rows - rb);
        float acc[kL2Rows];
#pragma unroll
        for (uint32_t r = 0; r < kL2Rows; ++r) acc[r] = 0.f;
        for (uint32_t c0 = 0; c0 < n_embd; c0 += kL2Cols) {
            __syncthreads();
            for (uint32_t i = threadIdx.x; i < nr * (kL2Cols / 8u); i += blockDim.x) {
                const uint32_t r = i / (kL2Cols / 8u), c = i % (kL2Cols / 8u);
                s_h[i] = ((const uint4*)(h + (size_t)(rb + r) * n_embd + c0))[c];
            }
            __syncthreads();
            float wf[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) wf[t] = 0.f;
            if (e < ne) {
                if (F32) {
                    const float4* wp = (const float4*)((const float*)wv + (size_t)e * n_embd + c0 + lane * 8u);
                    const float4 a = wp[0], b = wp[1];
                    wf[0] = a.x; wf[1] = a.y; wf[2] = a.z; wf[3] = a.w; wf[4] = b.x; wf[5] = b.y; wf[6] = b.z; wf[7] = b.w;
                } else {
                    const uint4 x = ((const uint4*)((const uint16_t*)wv + (size_t)e * n_embd + c0))[lane];
                    const uint32_t q[4] = { x.x, x.y, x.z, x.w };
#pragma unroll
                    for (int t = 0; t < 4; ++t) { wf[2 * t] = xp_bf(q[t] & 0xffffu); wf[2 * t + 1] = xp_bf(q[t] >> 16); }
                }
            }
#pragma unroll
            for (uint32_t r = 0; r < kL2Rows; ++r) {
                const uint4 hv = s_h[(r < nr ? r : 0u) * (kL2Cols / 8u) + lane];
                const uint32_t y[4] = { hv.x, hv.y, hv.z, hv.w };
                float d = 0.f;
#pragma unroll
                for (int t = 0; t < 4; ++t) d += wf[2 * t] * xp_bf(y[t] & 0xffffu) + wf[2 * t + 1] * xp_bf(y[t] >> 16);
                acc[r] += d;
            }
        }
#pragma unroll
        for (uint32_t r = 0; r < kL2Rows; ++r) {
            float v = acc[r];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
            if (lane == 0 && e < ne && r < nr) lg[(size_t)(rb + r) * ne + e] = v;
        }
    }
}

/* One block. Counts whether the step routed the group's previous records, takes each row's top-k
 * with softmax probabilities, keeps distinct experts whose entries all sit in one pinned pool slot,
 * scores each by its highest probability (x1.5 if the previous pass routed it at this layer), and
 * writes the `slots` best as jobs, then the mailbox number. xp_step has already restored the
 * previous records' entries. */
constexpr float kXpPrevBoost = 0.5f;
__global__ __launch_bounds__(256) void xp_plan(const float* __restrict__ lg, uint32_t rows, uint32_t ne,
                                               uint32_t k, void** const* __restrict__ map,
                                               const int32_t* __restrict__ place,
                                               const int32_t* __restrict__ cnt, rad::XpPools pools,
                                               uint64_t ring, uint64_t rs, rad::XpRec* rec, int32_t* nrec,
                                               rad::XpBox* box, uint32_t seq, rad::XpStats* stats,
                                               int score, const float* __restrict__ bias, int slots) {
    constexpr int NC = rad::kXpMaxRows * rad::kXpMaxK;
    __shared__ int      s_e[NC];
    __shared__ float    s_pr[NC];
    __shared__ int      s_pool[NC];
    __shared__ uint64_t s_p[NC];
    __shared__ float    s_sc[NC];      /* the candidate's score, or -1 */
    __shared__ int      s_sel[rad::kXpSlotsMax];
    __shared__ int      s_n;
    const uint32_t tid = threadIdx.x, lane = tid % warpSize, wave = tid / warpSize;
    const uint32_t nw = blockDim.x / warpSize;

    if (tid == 0) {
        const int nr = *nrec;
        for (int t = 0; t < nr; ++t) {
            const rad::XpRec& rc = rec[t];
            atomicAdd(&stats->copied, 1u);
            if (rc.cnt && rc.place >= 0 && rc.cnt[rc.place] > 0) atomicAdd(&stats->routed, 1u);
        }
    }

    /* Rank-major order: o = j * rows + r, every row's first choice before any second one. */
    if (score != 0) {
        /* The router's own choice (router_scored_topk / router_sigmoid_topk): top k of score(logit) +
         * bias, each pick's priority its score over the picks' sum (the routing weight before scaling). */
        for (uint32_t r = wave; r < rows; r += nw) {
            float v[16];
#pragma unroll
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t e = lane + i * warpSize;
                if (e < ne) {
                    const float x = lg[(size_t)r * ne + e];
                    const float sc = score == 1 ? 1.f / (1.f + expf(-x)) : sqrtf(x > 20.f ? x : log1pf(expf(x)));
                    v[i] = sc + (bias ? bias[e] : 0.f);
                } else {
                    v[i] = -INFINITY;
                }
            }
            for (uint32_t j = 0; j < k; ++j) {
                float bv = -INFINITY;
                int bi = -1;
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    if (v[i] > bv) { bv = v[i]; bi = i; }
                const int be = bi >= 0 ? (int)(lane + (uint32_t)bi * warpSize) : 0x7fffffff;
                float rv = bv;
                int re = be;
                for (int o = warpSize / 2; o > 0; o >>= 1) {
                    const float ov = __shfl_xor(rv, o);
                    const int oe = __shfl_xor(re, o);
                    if (ov > rv || (ov == rv && oe < re)) { rv = ov; re = oe; }
                }
                if (lane == 0) {
                    const bool ok = rv > -INFINITY && re >= 0 && (uint32_t)re < ne;
                    float sc = 0.f;
                    if (ok) {
                        const float x = lg[(size_t)r * ne + re];
                        sc = score == 1 ? 1.f / (1.f + expf(-x)) : sqrtf(x > 20.f ? x : log1pf(expf(x)));
                    }
                    s_e[j * rows + r] = ok ? re : -1;
                    s_pr[j * rows + r] = sc;
                }
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    if (i == bi && re == be) v[i] = -INFINITY;
            }
            if (lane == 0) {
                float sum = 0.f;
                for (uint32_t j = 0; j < k; ++j) sum += s_pr[j * rows + r];
                if (sum > 0.f)
                    for (uint32_t j = 0; j < k; ++j) s_pr[j * rows + r] /= sum;
            }
        }
    } else
    for (uint32_t r = wave; r < rows; r += nw) {
        float v[16];
        float m = -INFINITY;
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t e = lane + i * warpSize;
            v[i] = e < ne ? lg[(size_t)r * ne + e] : -INFINITY;
            m = fmaxf(m, v[i]);
        }
        for (int o = warpSize / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
        float sum = 0.f;
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) sum += v[i] > -INFINITY ? __expf(v[i] - m) : 0.f;
        for (int o = warpSize / 2; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
        for (uint32_t j = 0; j < k; ++j) {
            float bv = -INFINITY;
            int bi = -1;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (v[i] > bv) { bv = v[i]; bi = i; }
            const int be = bi >= 0 ? (int)(lane + (uint32_t)bi * warpSize) : 0x7fffffff;
            float rv = bv;
            int re = be;
            for (int o = warpSize / 2; o > 0; o >>= 1) {
                const float ov = __shfl_xor(rv, o);
                const int oe = __shfl_xor(re, o);
                if (ov > rv || (ov == rv && oe < re)) { rv = ov; re = oe; }
            }
            if (lane == 0) {
                s_e[j * rows + r] = re;
                s_pr[j * rows + r] = __expf(rv - m) / sum;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (i == bi && re == be) v[i] = -INFINITY;
        }
    }
    __syncthreads();

    const uint32_t nc = rows * k;
    for (uint32_t o = tid; o < nc; o += blockDim.x) {
        const int e = s_e[o];
        s_pool[o] = -1;
        s_p[o] = 0;
        if (e >= 0 && (uint32_t)e < ne) {
            void** ent = map[(size_t)e * rad::kXpParts];
            if (ent) {
                const uint64_t p = (uint64_t)*(void* volatile*)ent;
                s_p[o] = p;
                int pi = -1;
                for (int i = 0; i < pools.n; ++i)
                    if (p >= pools.lo[i] && p < pools.hi[i]) { pi = i; break; }
                /* All entries of the unit must sit in one pool slot: the mover patches tables one
                 * at a time, so skip a unit caught between two of its patches. */
                if (pi >= 0) {
                    const uint64_t lo = pools.lo[pi], st = pools.stride[pi];
                    const uint64_t base = lo + ((p - lo) / st) * st;
                    for (int q = 1; q < rad::kXpParts && pi >= 0; ++q) {
                        void** eq = map[(size_t)e * rad::kXpParts + q];
                        if (!eq) continue;
                        const uint64_t v = (uint64_t)*(void* volatile*)eq;
                        if (v < base || v >= base + st) pi = -1;
                    }
                }
                s_pool[o] = pi;
            }
        }
    }
    __syncthreads();
    /* The first occurrence of an expert carries its highest probability; the rest drop out. */
    for (uint32_t o = tid; o < nc; o += blockDim.x) {
        const int e = s_e[o];
        float best = s_pr[o];
        bool first = true;
        for (uint32_t u = 0; u < nc; ++u)
            if (s_e[u] == e) {
                if (u < o) first = false;
                best = fmaxf(best, s_pr[u]);
            }
        /* The counts row holds the previous pass until this layer's router runs. */
        if (first && cnt && place && e >= 0 && (uint32_t)e < ne) {
            const int pl = place[e];
            if (pl >= 0 && cnt[pl] > 0) best *= 1.f + kXpPrevBoost;
        }
        s_sc[o] = (first && s_pool[o] >= 0) ? best : -1.f;
    }
    if (tid == 0) s_n = 0;
    __syncthreads();
    for (uint32_t o = tid; o < nc; o += blockDim.x) {
        const float sc = s_sc[o];
        if (sc < 0.f) continue;
        uint32_t rank = 0;
        for (uint32_t u = 0; u < nc; ++u) {
            const float su = s_sc[u];
            if (su > sc || (su == sc && u < o)) ++rank;
        }
        if (rank < (uint32_t)slots) { s_sel[rank] = (int)o; atomicAdd(&s_n, 1); }
    }
    __syncthreads();
    const int n = s_n;
    for (int t = (int)tid; t < n * rad::kXpParts; t += (int)blockDim.x) {
        const int j = t / rad::kXpParts, q = t % rad::kXpParts, o = s_sel[j], e = s_e[o], pi = s_pool[o];
        const uint64_t lo = pools.lo[pi], st = pools.stride[pi];
        const uint64_t base = lo + ((s_p[o] - lo) / st) * st;
        const uint64_t dst = ring + (uint64_t)j * rs;
        if (q == 0) {
            /* System-scope stores write through to host memory, so the tag needs only their
             * completion, not a full L2 writeback (which would flush the compute stream's dirty
             * lines every layer). */
            __hip_atomic_store(&box->jobs[j].src, base, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&box->jobs[j].dst, dst, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&box->jobs[j].bytes, st, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            rec[j].cnt = cnt;
            rec[j].place = place ? place[e] : -1;
        }
        void** ent = map[(size_t)e * rad::kXpParts + q];
        rec[j].ent[q] = ent;
        if (ent) {
            const uint64_t old = (uint64_t)*(void* volatile*)ent;
            rec[j].oldv[q] = (void*)old;
            rec[j].newv[q] = (void*)(dst + (old - base));
        }
        /* Tag after the job's stores complete, so a visible tag implies a complete job. */
        if (q == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __hip_atomic_store(&box->jobs[j].tag, (uint64_t)seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    __syncthreads();
    if (tid == 0) {
        *nrec = n;
        __hip_atomic_store(&box->n, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        atomicAdd(&stats->planned, (unsigned)n);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __hip_atomic_store((uint32_t*)&box->seq, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

/* Compute stream, before a layer's routed GEMMs. Restores the previous layer's patches (its GEMMs
 * are earlier in the stream), then points this layer's units at the ring, only where an entry still
 * holds what the plan read (a later heat-engine move wins) and only if the copy's `done` word holds
 * the request number, which its DMA list writes after the copy (one list a copy: a late copy leaves
 * the earlier ones usable). */
__global__ __launch_bounds__(128) void xp_step(const rad::XpRec* __restrict__ rrec, const int32_t* __restrict__ rn,
                                               const rad::XpRec* __restrict__ prec, const int32_t* __restrict__ pn,
                                               const uint32_t* done, uint32_t seq) {
    const int t = (int)threadIdx.x;
    if (rrec && t < *rn * rad::kXpParts) {
        const rad::XpRec& r = rrec[t / rad::kXpParts];
        const int q = t % rad::kXpParts;
        if (r.ent[q])
            atomicCAS((unsigned long long*)r.ent[q], (unsigned long long)r.newv[q], (unsigned long long)r.oldv[q]);
    }
    if (!prec) return;
    if (t >= *pn * rad::kXpParts) return;
    if (__hip_atomic_load((uint32_t*)done + t / rad::kXpParts, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != seq) return;
    const rad::XpRec& r = prec[t / rad::kXpParts];
    const int q = t % rad::kXpParts;
    if (r.ent[q])
        atomicCAS((unsigned long long*)r.ent[q], (unsigned long long)r.oldv[q], (unsigned long long)r.newv[q]);
}

/* ---- lever XO (rad_expert_stage): a routed layer's own pooled experts, staged inside the layer ------------------------
 * One thread an expert. A unit is pooled when its gate_up code entry (part 0) lies in a pinned pool with all four parts in
 * one slot; its code entries (parts 0 and 2) are nulled by compare-and-swap, their values kept in `saved`. */
#ifndef XO_FENCE
#define XO_FENCE() __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent")
#endif
__device__ __forceinline__ int xo_pool_of(const rad::XpPools& pools, uint64_t p) {
    for (int i = 0; i < pools.n; ++i)
        if (p >= pools.lo[i] && p < pools.hi[i]) return i;
    return -1;
}
__device__ __forceinline__ uint64_t xo_ld(void** ent) { return (uint64_t)*(void* volatile*)ent; }
__device__ __forceinline__ uint64_t xo_cas(void** ent, uint64_t from, uint64_t to) {
    return (uint64_t)atomicCAS((unsigned long long*)ent, (unsigned long long)from, (unsigned long long)to);
}

/* After the router: classify every expert (scls: -1 no entry, 0 resident, 1 pooled), null the pooled ones' code entries,
 * and plan the `slots` routed pooled units with the most rows (ties: the lower expert) as copies into the ring: jobs in
 * the mailbox, records of every part's entry, old and new value, the expert's slot in `sidx`. */
__global__ __launch_bounds__(512) void xo_begin(const int32_t* __restrict__ cnt, const int32_t* __restrict__ place,
                                                uint32_t ne, void** const* __restrict__ map, rad::XpPools pools,
                                                uint64_t ring, uint64_t rs, rad::XpRec* rec, int32_t* nrec, rad::XpBox* box,
                                                uint32_t seq, int slots, int32_t* sidx, uint64_t* saved, int32_t* scls,
                                                rad::XoStats* stats, uint64_t cut_align) {
    __shared__ int      s_c[rad::kXpMaxNe];
    __shared__ int      s_pi[rad::kXpMaxNe];
    __shared__ uint64_t s_base[rad::kXpMaxNe];
    __shared__ int      s_sel[rad::kXpSlotsMax];
    __shared__ int      s_cand[rad::kXpMaxNe];   /* the routed pooled units, compacted */
    __shared__ int      s_n, s_routed, s_nc;
    const uint32_t tid = threadIdx.x;
    if (tid == 0) { s_n = 0; s_routed = 0; s_nc = 0; }
    __syncthreads();
    for (uint32_t e = tid; e < ne; e += blockDim.x) {
        int cls = -1, c = -1, pi = -1;
        uint64_t base = 0;
        void** e0 = map[(size_t)e * rad::kXpParts];
        if (e0) {
            const uint64_t v0 = xo_ld(e0);
            pi = xo_pool_of(pools, v0);
            if (pi >= 0) {
                const uint64_t lo = pools.lo[pi], st = pools.stride[pi];
                base = lo + ((v0 - lo) / st) * st;
                for (int q = 1; q < rad::kXpParts && pi >= 0; ++q) {
                    void** eq = map[(size_t)e * rad::kXpParts + q];
                    if (!eq) continue;
                    const uint64_t v = xo_ld(eq);
                    if (v < base || v >= base + st) pi = -1;
                }
            }
            cls = pi >= 0 ? 1 : 0;
            if (cls == 1) {
                bool both = true;
                for (int q = 0; q < rad::kXpParts; q += 2) {
                    void** eq = map[(size_t)e * rad::kXpParts + q];
                    uint64_t sv = 0;
                    if (eq) {
                        const uint64_t v = xo_ld(eq);
                        sv = (v && xo_cas(eq, v, 0) == v) ? v : 0;
                    }
                    saved[(size_t)e * 4 + q] = sv;
                    both = both && (sv != 0 || !eq);
                }
                const int pl = place ? place[e] : (int)e;
                if (pl >= 0 && cnt[pl] > 0) {
                    atomicAdd(&s_routed, 1);
                    if (both) { c = cnt[pl]; s_cand[atomicAdd(&s_nc, 1)] = (int)e; }
                }
            }
        }
        scls[e] = cls;
        sidx[e] = -1;
        s_c[e] = c;
        s_pi[e] = pi;
        s_base[e] = base;
    }
    __syncthreads();
    const int nc = s_nc;
    for (int i = (int)tid; i < nc; i += (int)blockDim.x) {
        const int e = s_cand[i], c = s_c[e];
        uint32_t rank = 0;
        for (int v = 0; v < nc; ++v) {
            const int u = s_cand[v], cu = s_c[u];
            if (cu > c || (cu == c && u < e)) ++rank;
        }
        if (rank < (uint32_t)slots) { s_sel[rank] = e; atomicAdd(&s_n, 1); }
    }
    __syncthreads();
    const int n = s_n;
    for (int t = (int)tid; t < n * rad::kXpParts; t += (int)blockDim.x) {
        const int j = t / rad::kXpParts, q = t % rad::kXpParts, e = s_sel[j];
        const uint64_t base = s_base[e], dst = ring + (uint64_t)j * rs;
        void** ent = map[(size_t)e * rad::kXpParts + q];
        if (q == 0) {
            rec[j].cnt = nullptr;
            rec[j].place = e;
            sidx[e] = j;
        }
        rec[j].ent[q] = ent;
        const uint64_t old = !ent ? 0 : (q == 0 || q == 2) ? saved[(size_t)e * 4 + q] : xo_ld(ent);
        rec[j].oldv[q] = (void*)old;
        rec[j].newv[q] = ent ? (void*)(dst + (old - base)) : nullptr;
    }
    __syncthreads();
    /* The jobs, one thread (at most 2 x 8): every unit's gate_up region first, then the down regions, so the gate_up parts
     * land early (the pooled gate_up runs before the resident down). A unit whose two down parts do not both follow its
     * two gate_up parts goes whole as its gate_up job. rec[j].pad = the job whose done word says the down parts landed. */
    if (tid == 0) {
        int nj = n;
        for (int jj = 0; jj < n; ++jj) {
            const int e = s_sel[jj], pi = s_pi[e];
            const uint64_t base = s_base[e], st = pools.stride[pi], dst = ring + (uint64_t)jj * rs;
            uint64_t o[rad::kXpParts];
            bool have[rad::kXpParts];
            for (int q = 0; q < rad::kXpParts; ++q) {
                have[q] = rec[jj].ent[q] != nullptr;
                o[q] = have[q] ? (uint64_t)rec[jj].oldv[q] - base : 0;
            }
            const uint64_t gu_end = have[1] ? (o[0] > o[1] ? o[0] : o[1]) : o[0];
            const uint64_t dn_lo = have[3] ? (o[2] < o[3] ? o[2] : o[3]) : o[2];
            /* tp8 loop D158 (fn4 pp_xo_skip bit 4, DECODE round 127): cut_align > 0 = the cut at the next multiple of it above
             * the down codes' start, so the bytes right after the gate_up region land with it; 0 = today's cut (rad::xo_cut) */
            bool split = false;
            const uint64_t cut = rad::xo_cut(have[0], have[2], gu_end, dn_lo, st, cut_align, &split);
            __hip_atomic_store(&box->jobs[jj].src, base, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&box->jobs[jj].dst, dst, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&box->jobs[jj].bytes, cut, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            rec[jj].pad = split ? nj : jj;
            if (split) {
                __hip_atomic_store(&box->jobs[nj].src, base + cut, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&box->jobs[nj].dst, dst + cut, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&box->jobs[nj].bytes, st - cut, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                ++nj;
            }
        }
        XO_FENCE();
        for (int jj = 0; jj < nj; ++jj) __hip_atomic_store(&box->jobs[jj].tag, (uint64_t)seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        *nrec = n;
        atomicAdd(&stats->routed, (unsigned)s_routed);
        atomicAdd(&stats->planned, (unsigned)n);
        __hip_atomic_store(&box->n, nj, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        XO_FENCE();
        __hip_atomic_store((uint32_t*)&box->seq, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

/* The table states around the routed GEMMs, issued in the declared order so every buffer stays inside its declared life
 * (the arena shares transients by that order): gate_up A (resident) -> [xo_gub] gate_up B (pooled) -> gate quant (all rows)
 * -> down A (resident) -> [xo_dnb] down B (pooled) -> [xo_end]. The gate_up tables (parts 0, 1) and the down tables
 * (parts 2, 3) are different tables, so each GEMM sees its own state. scls: -1 no entry, bit 0 pooled, bit 2 the gate_up
 * copy patched in, bit 3 the down copy patched in. */
__global__ __launch_bounds__(512) void xo_gub(void** const* __restrict__ map, uint32_t ne, const rad::XpRec* __restrict__ rec,
                                              const uint32_t* done, uint32_t seq, const int32_t* __restrict__ sidx,
                                              uint64_t* saved, int32_t* scls, rad::XoStats* stats) {
    for (uint32_t e = threadIdx.x; e < ne; e += blockDim.x) {
        const int c = scls[e];
        if (c < 0) continue;
        void** e0 = map[(size_t)e * rad::kXpParts + 0];
        if (c & 1) {
            const int j = sidx[e];
            const bool gl = j >= 0 && __hip_atomic_load((uint32_t*)done + j, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == seq;
            const uint64_t sv = saved[(size_t)e * 4 + 0];
            if (e0 && sv) xo_cas(e0, 0, gl ? (uint64_t)rec[j].newv[0] : sv);
            if (gl) {
                void** e1 = map[(size_t)e * rad::kXpParts + 1];
                if (e1) xo_cas(e1, (uint64_t)rec[j].oldv[1], (uint64_t)rec[j].newv[1]);
                scls[e] = c | 4;
                atomicAdd(&stats->landed, 1u);
            }
        } else if (e0) {
            const uint64_t v = xo_ld(e0);
            saved[(size_t)e * 4 + 0] = (v && xo_cas(e0, v, 0) == v) ? v : 0;
        }
    }
}

__global__ __launch_bounds__(512) void xo_dnb(void** const* __restrict__ map, uint32_t ne, const rad::XpRec* __restrict__ rec,
                                              const uint32_t* done, uint32_t seq, const int32_t* __restrict__ sidx,
                                              uint64_t* saved, int32_t* scls, rad::XoStats* stats) {
    for (uint32_t e = threadIdx.x; e < ne; e += blockDim.x) {
        const int c = scls[e];
        if (c < 0) continue;
        void** e0 = map[(size_t)e * rad::kXpParts + 0];
        void** e2 = map[(size_t)e * rad::kXpParts + 2];
        if (c & 1) {
            const int j = sidx[e];
            if (c & 4) {   /* the gate_up table back at the pool */
                for (int q = 0; q < 2; ++q) {
                    void** eq = map[(size_t)e * rad::kXpParts + q];
                    if (eq) xo_cas(eq, (uint64_t)rec[j].newv[q], (uint64_t)rec[j].oldv[q]);
                }
            }
            const bool dl = j >= 0 && __hip_atomic_load((uint32_t*)done + rec[j].pad, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == seq;
            const uint64_t sv = saved[(size_t)e * 4 + 2];
            if (e2 && sv) xo_cas(e2, 0, dl ? (uint64_t)rec[j].newv[2] : sv);
            if (dl) {
                void** e3 = map[(size_t)e * rad::kXpParts + 3];
                if (e3) xo_cas(e3, (uint64_t)rec[j].oldv[3], (uint64_t)rec[j].newv[3]);
                atomicAdd(&stats->landed_dn, 1u);
            }
            scls[e] = (c & ~4) | (dl ? 8 : 0);
        } else {
            const uint64_t sv0 = saved[(size_t)e * 4 + 0];
            if (e0 && sv0) xo_cas(e0, 0, sv0);
            if (e2) {
                const uint64_t v = xo_ld(e2);
                saved[(size_t)e * 4 + 2] = (v && xo_cas(e2, v, 0) == v) ? v : 0;
            }
        }
    }
}

/* After the pooled down: the down table back -- the resident experts' code entries, the patched-in copies' two parts. */
__global__ __launch_bounds__(512) void xo_end(void** const* __restrict__ map, uint32_t ne, const rad::XpRec* __restrict__ rec,
                                              const int32_t* __restrict__ sidx, const uint64_t* __restrict__ saved,
                                              const int32_t* __restrict__ scls) {
    for (uint32_t e = threadIdx.x; e < ne; e += blockDim.x) {
        const int c = scls[e];
        if (c < 0) continue;
        if (c & 1) {
            if (c & 8) {
                const int j = sidx[e];
                for (int q = 2; q < 4; ++q) {
                    void** eq = map[(size_t)e * rad::kXpParts + q];
                    if (eq) xo_cas(eq, (uint64_t)rec[j].newv[q], (uint64_t)rec[j].oldv[q]);
                }
            }
        } else {
            void** e2 = map[(size_t)e * rad::kXpParts + 2];
            const uint64_t sv = saved[(size_t)e * 4 + 2];
            if (e2 && sv) xo_cas(e2, 0, sv);
        }
    }
}

}  // namespace

extern "C" int rad_xp_logits_launch(const uint16_t* h, const uint16_t* w, float* logits, uint32_t rows,
                                    uint32_t n_embd, uint32_t ne, void* stream) {
    if (rows == 0 || rows > (uint32_t)rad::kXpRows || n_embd % 256u || n_embd > 256u * kLgJ) return -1;
    hipLaunchKernelGGL(xp_logits, dim3((ne + kLgE - 1) / kLgE), dim3(256), 0, (hipStream_t)stream, h, w,
                       logits, rows, n_embd, ne);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_xp_logits2_launch(const uint16_t* h, const void* w, int w_f32, float* logits, uint32_t rows,
                                     uint32_t n_embd, uint32_t ne, void* stream) {
    if (rows == 0 || rows > (uint32_t)rad::kXpMaxRows || n_embd % kL2Cols || n_embd > 8192u || ne == 0) return -1;
    if (w_f32)
        hipLaunchKernelGGL(xp_logits2<true>, dim3((ne + 7u) / 8u), dim3(256), 0, (hipStream_t)stream, h, w, logits,
                           rows, n_embd, ne);
    else
        hipLaunchKernelGGL(xp_logits2<false>, dim3((ne + 7u) / 8u), dim3(256), 0, (hipStream_t)stream, h, w, logits,
                           rows, n_embd, ne);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_xp_plan_launch(const float* logits, uint32_t rows, uint32_t ne, uint32_t k,
                                  void** const* map, const int32_t* place, const int32_t* cnt,
                                  rad::XpPools pools, uint64_t ring, uint64_t ring_stride, rad::XpRec* rec,
                                  int32_t* nrec, rad::XpBox* box, uint32_t seq, rad::XpStats* stats,
                                  int score, const float* bias, int slots, void* stream) {
    if (k == 0 || k > (uint32_t)rad::kXpMaxK || ne > (uint32_t)rad::kXpMaxNe || rows == 0 ||
        rows > (uint32_t)rad::kXpMaxRows || slots < 1 || slots > rad::kXpSlotsMax || score < 0 || score > 2)
        return -1;
    hipLaunchKernelGGL(xp_plan, dim3(1), dim3(256), 0, (hipStream_t)stream, logits, rows, ne, k, map, place,
                       cnt, pools, ring, ring_stride, rec, nrec, box, seq, stats, score, bias, slots);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_xp_step_launch(const rad::XpRec* rrec, const int32_t* rn, const rad::XpRec* prec,
                                  const int32_t* pn, const uint32_t* done, uint32_t seq, void* stream) {
    hipLaunchKernelGGL(xp_step, dim3(1), dim3(128), 0, (hipStream_t)stream, rrec, rn, prec, pn, done, seq);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_xo_begin_launch(const int32_t* cnt, const int32_t* place, uint32_t ne, void** const* map,
                                   rad::XpPools pools, uint64_t ring, uint64_t ring_stride, rad::XpRec* rec, int32_t* nrec,
                                   rad::XpBox* box, uint32_t seq, int slots, int32_t* sidx, uint64_t* saved, int32_t* scls,
                                   rad::XoStats* stats, uint64_t cut_align, void* stream) {
    if (ne == 0 || ne > (uint32_t)rad::kXpMaxNe || slots < 1 || 2 * slots > rad::kXpSlotsMax || !cnt || !map) return -1;
    if (cut_align & (cut_align - 1)) return -1;   /* 0 or a power of two */
    hipLaunchKernelGGL(xo_begin, dim3(1), dim3(512), 0, (hipStream_t)stream, cnt, place, ne, map, pools, ring, ring_stride,
                       rec, nrec, box, seq, slots, sidx, saved, scls, stats, cut_align);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
extern "C" int rad_xo_mid_launch(void** const* map, uint32_t ne, const rad::XpRec* rec, const uint32_t* done, uint32_t seq,
                                 const int32_t* sidx, uint64_t* saved, int32_t* scls, rad::XoStats* stats, int down, void* stream) {
    if (ne == 0 || ne > (uint32_t)rad::kXpMaxNe) return -1;
    if (down)
        hipLaunchKernelGGL(xo_dnb, dim3(1), dim3(512), 0, (hipStream_t)stream, map, ne, rec, done, seq, sidx, saved, scls, stats);
    else
        hipLaunchKernelGGL(xo_gub, dim3(1), dim3(512), 0, (hipStream_t)stream, map, ne, rec, done, seq, sidx, saved, scls, stats);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
extern "C" int rad_xo_end_launch(void** const* map, uint32_t ne, const rad::XpRec* rec, const int32_t* sidx,
                                 const uint64_t* saved, const int32_t* scls, void* stream) {
    if (ne == 0 || ne > (uint32_t)rad::kXpMaxNe) return -1;
    hipLaunchKernelGGL(xo_end, dim3(1), dim3(512), 0, (hipStream_t)stream, map, ne, rec, sidx, saved, scls);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
