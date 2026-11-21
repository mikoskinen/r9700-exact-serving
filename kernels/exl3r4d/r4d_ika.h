// r4d_ika.h -- lever IKA (DRAFTER track round 50, 21.11.2026): a kernel that acquires and releases at agent scope ITSELF, so the
// engine may play its AQL packet without the packet processor's acquire and release (core/device/aql.cpp ika_kernel, RADIANCE_AQL_IKA=1).
//
// Why: between two dependent kernels on one queue the packet's agent-scope acquire (every CU's caches invalidated by the
// packet processor) and release cost 1.2-2.2 us on the R9700 (drafter/kit/mes/mesp.cpp, 200-packet chains, host-timed:
// acquire + release agent 3.86 / 4.84 us a tiny kernel (two modes), none / none 2.63 us; 64 x 256 threads 6.05 / 7.09 -> 4.75).
// LLVM's agent acquire fence (global_inv scope:SCOPE_DEV in each wave, ~0.04-0.26 us a kernel) and agent release fence
// (s_wait_storecnt 0 before the wave ends) do the same work for the CUs the kernel runs on. The scalar cache is not covered (LLVM's
// acquire does not invalidate it): the engine keeps the packet acquire where a line the kernel reads could be stale there
// (Ctx::haz_mark, lines read and then written since the last packet acquire). cohbench3 (drafter/kit/mes): 0 stale elements in
// 300 trials x 3 sizes with this entry and the packets' acquire + release none, vs 1.2 M - 1.9 G stale without it.
//
// (exl3r4d copy of radiance libr4d/r4d_ika.h, DRAFTER track round 50.) R4D_IKA_ENTRY() is the first statement of a converted kernel's body (drafter/kit/ika_apply.py); the release runs at every exit
// (a local's destructor). Built in only with -DR4D_IKA=ON (CMake option; default OFF = the kernels as before, and an empty
// r4d_ika_kernels list, so the engine never treats a kernel as self-acquiring).
#pragma once
#ifndef R4D_IKA
#define R4D_IKA 0
#endif
#ifndef R4D_IKA_CHAIN
#define R4D_IKA_CHAIN 0
#endif
#if R4D_IKA && defined(__HIP__) && defined(__HIP_DEVICE_COMPILE__)
struct R4dIkaRel {
    __device__ __forceinline__ ~R4dIkaRel() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent"); }
};
#if R4D_IKA_CHAIN
/* Lever CIK on this plugin (DRAFTER track round 65; = radiance libr4d/r4d_ika.h R4D_IKA_CHAIN_ENTRY, round 62): the entry is
 * CHAIN-CAPABLE -- when the engine wrote a chain record at RAD_CHAIN_KARG_OFF of the argument slot (it does so only under
 * RADIANCE_AQL_CIK=1 for a module exporting r4d_ika_chain() = 1: exl3r4d_ika.hip), the block waits at entry for the queue's chain
 * counter to reach the record's target and every lane adds 1 at its exit (after the release fence; record unit = LANES, core aql.cpp
 * lanes_of). No record (a HIP launch into a >= 1,024-B argument segment, or the engine with chaining off): the IKA entry plus one
 * scalar check at each end. A HIP-runtime launch reads 32 B at +992 past a smaller argument segment: engine-only build, as the
 * CHAIN libr4d (round 63 DEFECT r63gch). */
#include "r4d_chain_cik.h"
/* WHAT THE WAIT DOES TO THE BODY'S CODE (round 65; kit/tucg.sh = a device-only compile of exl3r4d.hip, exl3r4d_gemm_x3d_kernel<1,1,false>,
 * instructions / v_readfirstlane / s_cbranch_execnz; kit/r65b-g.sh = perfmoe-e engine tapes, us a 3-dispatch layer-chain at M 16):
 *   IKA entry                                                   1,846 /  2 /  4    436-443 us
 *   form 1 = libr4d's wait (lane 0 atomic poll + s_sleep, barrier) 2,127-2,146 / 52 / 16    734-739 (+68 %), no record 688-692 (+57 %)
 *   any wait holding an atomic load, an s_sleep, a volatile asm or __builtin_amdgcn_s_dcache_inv: the same waterfall form
 *   form 6 = buffer-load poll, no sleep, built with -fno-finite-loops  1,934 /  2 /  4    451-454 chained, 443-445 no record
 * The uniform-load analysis takes atomic loads, s_sleep, volatile asm and s_dcache_inv as memory clobbers (fences and s_barrier
 * not): behind one, the body's loads of the expert pointer tables are vector loads, the buffer resources built from them sit in
 * VGPRs, and every trellis buffer_load runs in a waterfall loop behind s_wait_loadcnt 0. Form 6 keeps those loads scalar, so behind
 * a REAL wait it carries the stale scalar-cache path of PREFILL NOTE 10:52 (1) / DECODE ANSWER 11:54 (an s_dcache_inv would be a
 * clobber again): a MEASUREMENT form only. Without -fno-finite-loops form 6's loop has no side effect and is DELETED (no wait).
 * Default: form 1 (= the CHAIN libr4d's semantics). */
#ifndef R4D_CIK_FORM
#define R4D_CIK_FORM 1
#endif
#if R4D_CIK_FORM == 7
/* Form 7 (round 66): a CODEGEN-NEUTRAL wait WITH the scalar-cache invalidate. Lane 0 of the block polls the counter by a raw
 * buffer load at device scope (a read-only intrinsic: a MemoryUse, never a clobber); the loop is kept by a sched_barrier in its
 * body (a side effect, so not a deletable finite loop; the uniform-load analysis ignores sched_barrier as it does fences and
 * s_barrier). Behind the loop the same wave empties the scalar data cache by a NON-volatile asm with an SGPR output and the last
 * polled word as input: no memory clobber (readnone to the IR, so no MemoryDef), ordered after the loop by that input, kept by a
 * never-taken use of its output, waited (s_wait_kmcnt) before the block barrier, so every wave of the block reads after it. */
__device__ __forceinline__ unsigned long long r4d_cik_peek(unsigned long long* ctr, unsigned k) {
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void*)ctr, (short)0, 8, 0x31004000);
    const auto v = __builtin_amdgcn_raw_buffer_load_b64(rs, 0, (int)(k >> 31), 0x10 /* SCOPE_DEV */);
    return (unsigned long long)v[0] | ((unsigned long long)v[1] << 32);
}
__device__ __forceinline__ void r4d_cik_wait() {
    const R4dChainRec* r = r4d_chain_rec();
    const unsigned long long target = r ? r->target : 0ull;
    if (target != 0) {
        if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
            unsigned long long* ctr = r->ctr;
            unsigned long long v;
            unsigned k = 0;
#if defined(R4D_CIK_DBG) && R4D_CIK_DBG == 7   /* bisect: no sched_barrier (the loop may be deleted) */
            while ((v = r4d_cik_peek(ctr, k)) < target) ++k;
#else
            while ((v = r4d_cik_peek(ctr, k)) < target) { ++k; __builtin_amdgcn_sched_barrier(0); }
#endif
#if !(defined(R4D_CIK_DBG) && R4D_CIK_DBG == 8)   /* bisect 8: no invalidate */
            unsigned z;
            asm("s_dcache_inv\n\ts_wait_kmcnt 0x0\n\ts_mov_b32 %0, 0" : "=s"(z) : "s"((unsigned)v));
#if defined(R4D_CIK_DBG) && R4D_CIK_DBG == 9   /* bisect 9: the output used by a trap (llvm.trap: a MemoryDef) */
            if (z) __builtin_trap();
#else
            if (z) __builtin_amdgcn_sched_barrier(0);   /* keeps the asm: a branch on its output; ignored by the uniform-load analysis */
#endif
#else
            (void)v;
#endif
        }
        __syncthreads();
    }
}
struct R4dIkaChainRel {
    __device__ __forceinline__ ~R4dIkaChainRel() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const R4dChainRec* r = r4d_chain_rec();
        if (r) __hip_atomic_fetch_add(r->ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
};
#define R4D_CIK_WAIT() r4d_cik_wait()
#elif R4D_CIK_FORM == 6
static __device__ unsigned long long r4d_cik_sink;
/* The poll: a raw buffer load at device scope (L2, where the agent-scope adds land) -- a read-only intrinsic, not a clobber; its
 * soffset (k >> 31) of the unsigned poll count is 0 for 2^31 polls but not provably so (unbounded trip count), so the load is not
 * loop-invariant; past it the 8-byte bound returns 0 (one more poll). */
__device__ __forceinline__ unsigned long long r4d_cik_peek(unsigned long long* ctr, unsigned k) {
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void*)ctr, (short)0, 8, 0x31004000);
    const auto v = __builtin_amdgcn_raw_buffer_load_b64(rs, 0, (int)(k >> 31), 0x10 /* SCOPE_DEV */);
    return (unsigned long long)v[0] | ((unsigned long long)v[1] << 32);
}
/* every wave polls (no block barrier); each turn waits for its load (~0.5-1 us), which is the back-off */
__device__ __forceinline__ void r4d_cik_wait() {
    const R4dChainRec* r = r4d_chain_rec();
    const unsigned long long target = r ? r->target : 0ull;
    if (target != 0) {
        unsigned long long* ctr = r->ctr;
#if defined(R4D_CIK_DBG) && R4D_CIK_DBG == 6   /* bisect: a memory-free loop with s_sleep (the waterfall form) */
        (void)ctr;
        for (unsigned k = 0; (unsigned long long)k < target; ++k) __builtin_amdgcn_s_sleep(1);
#else
        for (unsigned k = 0; r4d_cik_peek(ctr, k) < target; ++k) {}
#endif
    }
}
/* the exit add is unconditional: onto the record's counter, or with no record onto this object's sink word */
struct R4dIkaChainRel {
    __device__ __forceinline__ ~R4dIkaChainRel() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const R4dChainRec* r = r4d_chain_rec();
        unsigned long long* c = r ? r->ctr : &r4d_cik_sink;
        __hip_atomic_fetch_add(c, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
};
#if defined(R4D_CIK_DBG) && (R4D_CIK_DBG == 1 || R4D_CIK_DBG == 3)   /* bisect only: no wait */
#define R4D_CIK_WAIT() do {} while (0)
#else
#define R4D_CIK_WAIT() r4d_cik_wait()
#endif
#else
struct R4dIkaChainRel {
    __device__ __forceinline__ ~R4dIkaChainRel() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const R4dChainRec* r = r4d_chain_rec();
        if (r) __hip_atomic_fetch_add(r->ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
};
#define R4D_CIK_WAIT() r4d_chain_wait()
#endif
#endif
// Round 51: the entry also declares a TAG, a function-local static `r4d_ika_tag` (no code): the code object's symbol table then names
// it `_ZZ<the kernel's encoding>E11r4d_ika_tag`, and radiance takes a kernel as IKA only when that symbol exists (core/device/aql.cpp
// ika_marked). An inline-asm marker in the code (0081467) moved register allocation: x3d layer-chain 941 -> 1,393 us (round 51).
#define R4D_IKA_TAG() static __device__ __attribute__((used)) const unsigned r4d_ika_tag = 0x494b4121u; (void)r4d_ika_tag
#if R4D_IKA == 2
/* form 2: the entry's invalidate at workgroup scope (global_inv scope:SCOPE_SE in WGP mode: the CU's L0 only, ~0 a wave vs SCOPE_DEV's
 * +0.26 us at 64 x 256 threads, r50d); stale-read safety of this form is MEASURED (cohbench3 m2 arms: 0 stale), not the compiler's agent rule */
#define R4D_IKA_ENTRY() __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); R4D_IKA_TAG(); const R4dIkaRel r4d_ika_rel_ {}; (void)r4d_ika_rel_
#elif R4D_IKA_CHAIN && (R4D_CIK_DBG == 2 || R4D_CIK_DBG == 3)   /* round-65 codegen bisect only: the plain IKA exit */
#define R4D_IKA_ENTRY() R4D_CIK_WAIT(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); R4D_IKA_TAG(); \
    const R4dIkaRel r4d_ika_rel_ {}; (void)r4d_ika_rel_
#elif R4D_IKA_CHAIN
#define R4D_IKA_ENTRY() R4D_CIK_WAIT(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); R4D_IKA_TAG(); \
    const R4dIkaChainRel r4d_ika_rel_ {}; (void)r4d_ika_rel_
#else
#define R4D_IKA_ENTRY() __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); R4D_IKA_TAG(); const R4dIkaRel r4d_ika_rel_ {}; (void)r4d_ika_rel_
#endif
#else
#define R4D_IKA_ENTRY() do {} while (0)
#endif
