/* tests/r4d_emu: SIMT emulator shim that runs libr4d kernel source on the host. Each GPU thread
 * is a fiber on one OS thread; __syncthreads and cross-lane ops are barriers the scheduler
 * enforces, a barrier some threads never reach is reported as a deadlock, and lanes of a wave
 * that meet at different cross-lane ops as a divergence. Test-only. */
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <vector>

/* a unit that names its dynamic LDS at file scope (extern __shared__, which the host lacks) reads
 * the launch's instead when this is defined (r4d_ds41_sparse.hip) */
#define R4D_EMU_HOST 1
#define __global__
#define __device__
#define __host__
#define __shared__ static
#define __constant__
#define __forceinline__ inline
#define __launch_bounds__(n)
/* R4D_WAVES (r4d_common.h) names a kernel attribute; on the host it becomes an empty attribute */
/* variadic: lever XWO (DRAFTER round 28) names one argument, amdgpu_waves_per_eu(12) */
#define amdgpu_waves_per_eu(...)
#define __align__(n) __attribute__((aligned(n)))

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
typedef void* hipStream_t;
typedef int hipError_t;
enum { hipSuccess = 0 };
inline hipError_t hipGetLastError() { return 0; }
/* every launch here succeeds; a unit that names the error in a throw still compiles */
inline const char* hipGetErrorString(hipError_t) { return "hipSuccess"; }
/* one device, with the R9700's 64 KiB of LDS a workgroup, which launchers size dynamic LDS by */
struct hipDeviceProp_t { size_t sharedMemPerBlock; int multiProcessorCount; };
inline hipError_t hipGetDevice(int* d) { *d = 0; return hipSuccess; }
/* no graphs: a stream never captures */
enum hipStreamCaptureStatus { hipStreamCaptureStatusNone = 0 };
inline hipError_t hipStreamIsCapturing(hipStream_t, hipStreamCaptureStatus* s) {
    *s = hipStreamCaptureStatusNone;
    return hipSuccess;
}
/* every launch runs to completion before it returns */
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
/* lever XPG (DRAFTER round 28, r4d_ds41_mxfp4_mr.hip xm_pg_grid): the IL forms' grid capped at the resident blocks. The emu
 * answers 4 blocks a CU (the card's gate_up form) so a capped grid -- each block looping over its items -- is what the emu runs */
template <class K>
inline hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(int* nb, K, int, size_t) { *nb = 4; return hipSuccess; }
/* __device__ variables are host globals, so a symbol copy is a memcpy */
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2, hipMemcpyDeviceToDevice = 3 };
#define HIP_SYMBOL(s) (&(s))
inline hipError_t hipMemcpyFromSymbol(void* dst, const void* sym, size_t n, size_t off, hipMemcpyKind) {
    std::memcpy(dst, (const char*)sym + off, n);
    return hipSuccess;
}
inline hipError_t hipMemcpyToSymbol(const void* sym, const void* src, size_t n, size_t off, hipMemcpyKind) {
    std::memcpy((char*)sym + off, src, n);
    return hipSuccess;
}
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int) {
    *p = hipDeviceProp_t{};
    p->sharedMemPerBlock = 64 * 1024;
    p->multiProcessorCount = 40;   /* gfx1151's 40 CUs, for launchers that size grids by them */
    return hipSuccess;
}

struct EmuIdx { unsigned x, y, z; };
EmuIdx& emu_thread_idx();
EmuIdx& emu_block_idx();
EmuIdx& emu_block_dim();
EmuIdx& emu_grid_dim();
#define threadIdx (emu_thread_idx())
#define blockIdx (emu_block_idx())
#define blockDim (emu_block_dim())
#define gridDim (emu_grid_dim())
void __syncthreads();
/* the block barrier, returning whether any thread passed a nonzero predicate */
int __syncthreads_or(int p);
int emu_bpermute(int addr, int v);
int emu_readlane(int v, int lane);
#define __builtin_amdgcn_ds_bpermute(a, v) emu_bpermute((a), (v))
#define __builtin_amdgcn_readlane(v, l) emu_readlane((v), (l))
unsigned emu_ballot(bool p);
#define __builtin_amdgcn_ballot_w32(p) emu_ballot((p))
/* HIP's __ballot: the wave32 mask, zero-extended */
inline unsigned long long __ballot(int p) { return emu_ballot(p != 0); }
inline int __popcll(unsigned long long v) { return __builtin_popcountll(v); }
/* v_readfirstlane_b32: a cross-lane op is a wave barrier here, so every lane is active, lane 0 first */
#define __builtin_amdgcn_readfirstlane(v) emu_readlane((v), 0)
/* DPP16 quad_perm, row_shl, row_shr and row_xmask with every row and bank written; a source outside the row
 * reads 0 under bound_ctrl, else leaves `old`. Other controls and masks are reported. */
int emu_update_dpp(int old, int src, int ctrl, int row_mask, int bank_mask, bool bound_ctrl);
#define __builtin_amdgcn_update_dpp(o, s, c, rm, bm, bc) emu_update_dpp((o), (s), (c), (rm), (bm), (bc))
/* v_mov_b32 with DPP (every row and bank written, so `old` is never read) */
#define __builtin_amdgcn_mov_dpp(s, c, rm, bm, bc) emu_update_dpp(0, (s), (c), (rm), (bm), (bc))
/* s_prefetch_data: an L2 hint, nothing to emulate */
#define __builtin_amdgcn_s_prefetch_data(p, n) ((void)(p), (void)(n))
/* v_permlanex16_b32: lane L reads the lane of the other row of sixteen that L's selector names */
int emu_permlanex16(int old, int src, unsigned sel_lo, unsigned sel_hi, bool fi, bool bc);
#define __builtin_amdgcn_permlanex16(o, s, lo, hi, fi, bc) emu_permlanex16((o), (s), (lo), (hi), (fi), (bc))
/* v_perm_b32: result byte i is the byte of {a, b} (b low) that selector byte i names; 8-11 a sign
 * byte (bit 15 or 31 of b, then of a), 12 zero, 13 and up 0xff */
inline unsigned emu_perm(unsigned a, unsigned b, unsigned sel) {
    const unsigned long long d = ((unsigned long long)a << 32) | b;
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned s = (sel >> (8 * i)) & 0xffu;
        unsigned v = s >= 13 ? 0xffu : s == 12 ? 0u : s >= 8 ? ((d >> (16 * (s - 8) + 15)) & 1u) * 0xffu
                                                           : (unsigned)(d >> (8 * s)) & 0xffu;
        r |= v << (8 * i);
    }
    return r;
}
#define __builtin_amdgcn_perm(a, b, s) emu_perm((a), (b), (s))
/* v_alignbyte_b32: the 64-bit {a, b} (b low) shifted right by 8 x (s & 3) bits' bytes, its low 32 bits (the drafter's
 * MXFP4 forms, r4d_ds41_mxfp4_mr.hip) */
inline unsigned emu_alignbyte(unsigned a, unsigned b, unsigned s) {
    const unsigned long long d = ((unsigned long long)a << 32) | b;
    return (unsigned)(d >> (8u * (s & 3u)));
}
#define __builtin_amdgcn_alignbyte(a, b, s) emu_alignbyte((a), (b), (s))
/* HIP's __byte_perm: result byte i is the byte of {y, x} (x low) that the low three bits of
 * nibble i of s name; only the low four nibbles are read */
inline unsigned __byte_perm(unsigned x, unsigned y, unsigned s) {
    const unsigned long long d = ((unsigned long long)y << 32) | x;
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) r |= (unsigned)((d >> (8 * ((s >> (4 * i)) & 7u))) & 0xffu) << (8 * i);
    return r;
}
/* s_barrier is the workgroup barrier. Fibers share one memory and switch only at barriers, so a
 * fence or a scheduling barrier orders nothing more. */
#define __builtin_amdgcn_s_barrier() __syncthreads()
#define __builtin_amdgcn_fence(...) ((void)0)
#define __builtin_amdgcn_sched_barrier(m) ((void)0)
/* LDS atomics: fibers switch only at barriers, so a plain read-modify-write is indivisible */
template <class T>
inline T atomicAdd(T* p, T v) { const T o = *p; *p = o + v; return o; }
template <class T>
inline T atomicMin(T* p, T v) { const T o = *p; if (v < o) *p = v; return o; }
template <class T>
inline T atomicMax(T* p, T v) { const T o = *p; if (v > o) *p = v; return o; }
template <class T>
inline T atomicCAS(T* p, T expect, T v) { const T o = *p; if (o == expect) *p = v; return o; }
template <class T>
inline T atomicExch(T* p, T v) { const T o = *p; *p = v; return o; }
/* v_wmma_f32_16x16x16_bf16 (gfx12, wave32): A[M][K] lane M + 16 * (K / 8) element K % 8; B[K][N]
 * lane N + 16 * (K / 8) element K % 8; D[M][N] lane N + 16 * (M / 8) element M % 8 */
typedef short emu_v8s __attribute__((ext_vector_type(8)));
typedef float emu_v8f __attribute__((ext_vector_type(8)));
emu_v8f emu_wmma_bf16(emu_v8s a, emu_v8s b, emu_v8f c);
/* the __bf16 fragments of r4d_gdn_wmma.h, the same bits */
typedef __bf16 emu_v8bf __attribute__((ext_vector_type(8)));
inline emu_v8f emu_wmma_bf16(emu_v8bf a, emu_v8bf b, emu_v8f c) {
    return emu_wmma_bf16(__builtin_bit_cast(emu_v8s, a), __builtin_bit_cast(emu_v8s, b), c);
}
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c) emu_wmma_bf16((a), (b), (c))
typedef _Float16 emu_v8h __attribute__((ext_vector_type(8)));
emu_v8f emu_wmma_f16(emu_v8h a, emu_v8h b, emu_v8f c);
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c) emu_wmma_f16((a), (b), (c))
/* v_wmma_f32_16x16x16_fp8_fp8 (gfx12, wave32): the bf16 form's layout with eight E4M3 bytes a
 * lane, element e in byte e. Each output is c plus its 16 products in k order: not the hardware's
 * internal order, but a function of the output's own row, column and c alone, as the hardware's
 * is, which is what a comparison of two kernels over the same fragments relies on. */
typedef int emu_v2i __attribute__((ext_vector_type(2)));
emu_v8f emu_wmma_fp8(emu_v2i a, emu_v2i b, emu_v8f c);
#define __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c) emu_wmma_fp8((a), (b), (c))
/* v_wmma_i32_16x16x16_iu8 (gfx12): the fp8 form's layout, exact int32 sums (emu.cpp) */
typedef int emu_v8i __attribute__((ext_vector_type(8)));
emu_v8i emu_wmma_iu8(bool sa, emu_v2i a, bool sb, emu_v2i b, emu_v8i c, bool clamp);
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(sa, a, sb, b, c, cl) \
    emu_wmma_iu8((sa), (a), (sb), (b), (c), (cl))
/* ---- gfx11 (gfx1151) forms, for tests/halo_emu's libhalo sources (halo_wmma.h's layout):
 * v_wmma_f32_16x16x16_bf16/f16 take sixteen consecutive k a lane -- A lane l is row l & 15,
 * B lane l column l & 15, lanes 16-31 replicate -- and D lane l element e is D[2e + (l >> 4)][l & 15].
 * Each half-wave reads only its own lanes (D's odd rows come from lanes 16-31; emu.cpp).
 * Each output is c plus its 16 products in k order, as for the gfx12 forms above. */
typedef __bf16 emu_v16bf __attribute__((ext_vector_type(16)));
typedef __fp16 emu_v16h __attribute__((ext_vector_type(16)));
emu_v8f emu_wmma11_bf16(emu_v16bf a, emu_v16bf b, emu_v8f c);
emu_v8f emu_wmma11_f16(emu_v16h a, emu_v16h b, emu_v8f c);
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c) emu_wmma11_bf16((a), (b), (c))
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c) emu_wmma11_f16((a), (b), (c))
/* v_wmma_i32_16x16x16_iu8 (gfx11): sixteen bytes a lane in four dwords, exact int32 sums */
typedef int emu_v4i __attribute__((ext_vector_type(4)));
emu_v8i emu_wmma11_iu8(bool sa, emu_v4i a, bool sb, emu_v4i b, emu_v8i c, bool clamp);
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(sa, a, sb, b, c, cl) \
    emu_wmma11_iu8((sa), (a), (sb), (b), (c), (cl))
/* v_cvt_pkrtz_f16_f32: two floats to f16, rounded toward zero */
typedef __fp16 emu_v2hf __attribute__((ext_vector_type(2)));
emu_v2hf emu_cvt_pkrtz(float a, float b);
#define __builtin_amdgcn_cvt_pkrtz(a, b) emu_cvt_pkrtz((a), (b))
/* v_dot2_f32_f16: c + a.x*b.x + a.y*b.y, rounded once (the f16 products are exact in f32) */
template <class V>
inline float emu_fdot2(V a, V b, float c, bool) {
    return (float)((double)c + (double)(float)a[0] * (double)(float)b[0] +
                   (double)(float)a[1] * (double)(float)b[1]);
}
#define __builtin_amdgcn_fdot2(a, b, c, cl) emu_fdot2((a), (b), (c), (cl))
/* scheduling hints and sleeps order nothing between fibers */
#define __builtin_amdgcn_sched_group_barrier(m, n, g) ((void)0)
#define __builtin_amdgcn_s_sleep(n) ((void)0)
/* libhalo's spellings of the launch hooks (halo_launch.h, halo_emit.h): the emulator's, as for
 * libr4d's R4D_KLAUNCH, R4D_EMIT and R4D_DYN_LDS */
#define HALO_DYN_LDS(type, name) type* const name = (type*)emu_dyn_lds()
#define HALO_KLAUNCH(kernel, grid, block, stream, ...) emu_launch(&kernel, grid, block, __VA_ARGS__)
#define HALO_EMIT(stream, kernel, grid, block, lds, ...) \
    emu_emit(#kernel, (kernel), (grid), (block), (size_t)(lds), __VA_ARGS__)
/* global_load_tr_b128: emulated by exchanges (emu.cpp) */
emu_v8s emu_load_tr_b128(const void* p);
#define __builtin_amdgcn_global_load_tr_b128_v8i16(p) emu_load_tr_b128((const void*)(p))
/* v_cvt_pk_fp8_f32 (gfx12, OCP E4M3): converts a and b into the low half of `old` (hi false) or
 * its high half, keeping the other half; round to nearest even. Matches the saturating encoder
 * rad_f32_to_fp8e4m3 on inputs a kernel has already clamped to +-448. */
int emu_cvt_pk_fp8(float a, float b, int old, bool hi);
#define __builtin_amdgcn_cvt_pk_fp8_f32(a, b, old, hi) emu_cvt_pk_fp8((a), (b), (old), (hi))
extern int emu_last_block;     /* threads a block of the last grid had: which kernel ran */

/* Blocks run one after another on one OS thread, so a fence orders nothing that is not already in
 * order and an atomic is a plain read-modify-write. Enough for the split-K arrival pattern
 * (r4d_lora_bf16.hip): the last block of a group in launch order is the one that reduces. */
inline void __threadfence() {}
#define __HIP_MEMORY_SCOPE_AGENT 3
#define __hip_atomic_fetch_add(p, v, order, scope) emu_atomic_fetch_add((p), (v))
template <typename T> inline T emu_atomic_fetch_add(T* p, T v) { const T o = *p; *p = o + v; return o; }
/* The wide all-gather's transport (libr4d r4d_ar_wide.h / r4d_ar_seq.h), which lever W1P's walk step (r4d_ds41_walk.hip
 * walk_ag_tail) runs in its last block (DECODE review W46, 23.11.2026): its flag words are read and written at system scope.
 * Here a real (sequentially consistent) host atomic, so ranks emulated in separate PROCESSES over shared memory
 * (test_ds41walk's W1P twin) see each other's flags and the pushes stored before them; in one process it is a plain load /
 * store. wall_clock64 (the transport's trap deadline) is the host's monotonic clock at the card's 100 MHz. */
#define __HIP_MEMORY_SCOPE_SYSTEM 5
#define __hip_atomic_load(p, order, scope) __atomic_load_n((p), __ATOMIC_SEQ_CST)
#define __hip_atomic_store(p, v, order, scope) __atomic_store_n((p), (v), __ATOMIC_SEQ_CST)
unsigned long long wall_clock64();
/* the transport's host half names these (r4d_ar_check_extent: never called by an emulated kernel) */
typedef void* hipDeviceptr_t;
inline hipError_t hipMemGetAddressRange(hipDeviceptr_t* base, size_t* sz, hipDeviceptr_t p) {
    *base = p;
    *sz = (size_t)1 << 40;
    return hipSuccess;
}
/* r4d_ar_wide.h's f16 overloads (the f16 wires; no emulated walk reads them) */
typedef _Float16 __half;
inline float __half2float(__half x) { return (float)x; }
inline __half __float2half(float v) { return (__half)v; }
/* The device allocations a unit makes for itself (counter blocks): host memory here. */
inline hipError_t hipMalloc(void** p, size_t n) { *p = std::calloc(n ? n : 1, 1); return *p ? 0 : 2; }
inline hipError_t hipMemset(void* p, int v, size_t n) { std::memset(p, v, n); return 0; }
inline hipError_t hipMemsetAsync(void* p, int v, size_t n, hipStream_t) { std::memset(p, v, n); return 0; }
inline hipError_t hipFree(void* p) { std::free(p); return 0; }

struct alignas(8)  uint2  { unsigned x, y; };
struct alignas(16) uint4  { unsigned x, y, z, w; };
struct alignas(16) int4   { int x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return uint4{a, b, c, d}; }
inline int4 make_int4(int a, int b, int c, int d) { return int4{a, b, c, d}; }
inline uint2 make_uint2(unsigned a, unsigned b) { return uint2{a, b}; }
inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }
inline float __uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }   /* v_rsq_f32 is within an ulp of it */
/* The device's fast exponential is not bit-exact to expf; here it is expf, so a test compares two
 * kernels that both take it, never a kernel against a host value of it. */
inline float __expf(float x) { return std::exp(x); }
inline unsigned __float_as_uint(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
inline float __int_as_float(int u) { float f; std::memcpy(&f, &u, 4); return f; }
inline int __float_as_int(float f) { int u; std::memcpy(&u, &f, 4); return u; }
/* The float shuffles over ds_bpermute, for one-dimensional blocks, within groups of `width`
 * lanes: __shfl_xor reads lane L ^ mask, __shfl lane `src`, __shfl_down lane L + delta (its own
 * value past the group's end) */
inline float emu_shfl_from(float v, int src) {
    return __int_as_float(emu_bpermute(src << 2, __float_as_int(v)));
}
inline float __shfl_xor(float v, int mask, int width = 32) {
    const int lane = (int)threadIdx.x & 31;
    return emu_shfl_from(v, (lane & ~(width - 1)) | ((lane ^ mask) & (width - 1)));
}
inline float __shfl(float v, int src, int width = 32) {
    const int lane = (int)threadIdx.x & 31;
    return emu_shfl_from(v, (lane & ~(width - 1)) | (src & (width - 1)));
}
inline float __shfl_down(float v, unsigned delta, int width = 32) {
    const int lane = (int)threadIdx.x & 31, in_group = lane & (width - 1);
    return emu_shfl_from(v, in_group + (int)delta < width ? lane + (int)delta : lane);
}
/* HIP's integer shuffles move the 32 bits as they are (ds_bpermute). Without these, an int or
 * unsigned argument would convert to float and back through the overloads above, keeping 24
 * significant bits: a dword of two packed 16-bit values would lose the low one's mantissa. */
inline int emu_shfl_from_i(int v, int src) { return emu_bpermute(src << 2, v); }
inline int __shfl_xor(int v, int mask, int width = 32) {
    const int lane = (int)threadIdx.x & 31;
    return emu_shfl_from_i(v, (lane & ~(width - 1)) | ((lane ^ mask) & (width - 1)));
}
inline unsigned __shfl_xor(unsigned v, int mask, int width = 32) {
    return (unsigned)__shfl_xor((int)v, mask, width);
}
inline int __shfl(int v, int src, int width = 32) {
    const int lane = (int)threadIdx.x & 31;
    return emu_shfl_from_i(v, (lane & ~(width - 1)) | (src & (width - 1)));
}
inline unsigned __shfl(unsigned v, int src, int width = 32) { return (unsigned)__shfl((int)v, src, width); }
inline int __shfl_down(int v, unsigned delta, int width = 32) {
    const int lane = (int)threadIdx.x & 31, in_group = lane & (width - 1);
    return emu_shfl_from_i(v, in_group + (int)delta < width ? lane + (int)delta : lane);
}
inline unsigned __shfl_down(unsigned v, unsigned delta, int width = 32) {
    return (unsigned)__shfl_down((int)v, delta, width);
}
/* HIP declares the classification functions in the global namespace */
using std::isfinite;
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }

/* one block at a time, every thread a fiber; `dyn_lds` bytes of dynamic LDS */
void emu_run_grid(dim3 grid, dim3 block, void (*body)(void*), void* ctx, size_t dyn_lds = 0);
template <typename K, typename A>
struct EmuCall { K k; A a; static void run(void* p) { auto* c = (EmuCall*)p; c->k(c->a); } };
template <typename A>
void emu_launch(void (*k)(A), dim3 g, dim3 b, A a) {
    EmuCall<void (*)(A), A> c{k, a};
    emu_run_grid(g, b, &EmuCall<void (*)(A), A>::run, &c);
}
#define R4D_KLAUNCH(kernel, grid, block, stream, ...) emu_launch(&kernel, grid, block, __VA_ARGS__)

/* R4D_EMIT (r4d_emit.h): every argument converted to its parameter's type, as r4d_emit does, and
 * `lds` bytes of dynamic LDS; the kernel's name is kept in emu_last_kernel. Returns RAD_OK. */
extern const char* emu_last_kernel;
template <class... P, class... A>
int emu_emit(const char* name, void (*k)(P...), dim3 g, dim3 b, size_t lds, const A&... a) {
    static_assert(sizeof...(P) == sizeof...(A),
                  "a kernel argument list must match the kernel's parameter list");
    struct Call {
        void (*k)(P...);
        std::tuple<P...> v;
        static void run(void* p) { Call* c = (Call*)p; std::apply(c->k, c->v); }
    };
    Call c{k, std::tuple<P...>(static_cast<P>(a)...)};
    emu_last_kernel = name;
    emu_run_grid(g, b, &Call::run, &c, lds);
    return 0;
}
#define R4D_EMIT(stream, kernel, grid, block, lds, ...) \
    emu_emit(#kernel, (kernel), (grid), (block), (size_t)(lds), __VA_ARGS__)
/* hipLaunchKernelGGL, for units that launch with it directly: the same call as R4D_EMIT. */
#define hipLaunchKernelGGL(kernel, grid, block, lds, stream, ...) \
    ((void)(stream), (void)emu_emit(#kernel, (kernel), (grid), (block), (size_t)(lds), ##__VA_ARGS__))
/* R4D_DYN_LDS (r4d_launch.h): the launch's dynamic LDS, poisoned at each block's start and ending
 * at an inaccessible page (its start 16-byte aligned), so a read before any write shows and one
 * past the end faults */
void* emu_dyn_lds();
#define R4D_DYN_LDS(type, name) type* const name = (type*)emu_dyn_lds()

/* HIP's fused multiply-add, round to nearest; the masked shuffle and the wave vote (the full mask
 * only: every lane takes part in a cross-lane op here) */
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
template <class T>
inline T __shfl_sync(unsigned long long, T v, int src, int width = 32) {
    static_assert(sizeof(T) == 4, "a 32-bit shuffle");
    return __builtin_bit_cast(T, __shfl(__builtin_bit_cast(int, v), src, width));
}
inline int __any(int p) { return emu_ballot(p != 0) != 0; }

/* IEEE single arithmetic, round to nearest (HIP's explicitly-rounded forms) */
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsqrt_rn(float a) { return std::sqrt(a); }
struct alignas(8) float2 { float x, y; };
inline float2 make_float2(float a, float b) { return float2{a, b}; }
struct alignas(4) uchar4 { unsigned char x, y, z, w; };
inline uchar4 make_uchar4(unsigned char a, unsigned char b, unsigned char c, unsigned char d) {
    return uchar4{a, b, c, d};
}
/* v_cvt_pk_f32_fp8 (gfx12): two E4M3 codes of `w`'s low (hi false) or high half to f32, exact */
typedef float emu_v2f __attribute__((ext_vector_type(2)));
emu_v2f emu_cvt_pk_f32_fp8(int w, bool hi);
#define __builtin_amdgcn_cvt_pk_f32_fp8(w, hi) emu_cvt_pk_f32_fp8((w), (hi))
/* the double <-> 64-bit reinterpretations (r4d_ds41_sparse.hip's expf) */
inline long long __double_as_longlong(double d) { long long u; std::memcpy(&u, &d, 8); return u; }
inline double __longlong_as_double(long long u) { double d; std::memcpy(&d, &u, 8); return d; }
/* s_barrier's wave-scope form, after a wavefront fence: here a cross-lane op, so a wave barrier */
#define __builtin_amdgcn_wave_barrier() ((void)emu_ballot(true))
/* v_exp_f32: 2^x within an ulp on the card; exp2 here (no test compares it with a host value) */
#define __builtin_amdgcn_exp2f(x) std::exp2((float)(x))
/* gfx12 raw buffer loads (r4d_moe_mxf.hip; dev1129 XPF round 2, lever XSP's r4d_emu test): a resource is a base and a record
 * count in bytes (stride 0, the raw form); a byte of a load past num_records reads 0, as the card's range check returns 0 for a
 * raw load out of range. The offset is voffset + soffset in 32 bits; the cache-policy word orders nothing here. */
struct emu_buffer_rsrc { const unsigned char* base; unsigned n; };
typedef emu_buffer_rsrc __amdgpu_buffer_rsrc_t;
inline __amdgpu_buffer_rsrc_t emu_make_buffer_rsrc(const void* p, int stride, int n, int flags) {
    (void)stride; (void)flags;
    return emu_buffer_rsrc{ (const unsigned char*)p, (unsigned)n };
}
#define __builtin_amdgcn_make_buffer_rsrc(p, stride, n, flags) emu_make_buffer_rsrc((p), (stride), (n), (flags))
inline void emu_buf_bytes(const __amdgpu_buffer_rsrc_t& r, unsigned voff, int soff, void* dst, unsigned n) {
    const unsigned off = voff + (unsigned)soff;
    unsigned char* d = (unsigned char*)dst;
    for (unsigned i = 0; i < n; ++i) d[i] = (unsigned long long)off + i < (unsigned long long)r.n ? r.base[(unsigned long long)off + i] : 0;
}
typedef unsigned emu_v4u __attribute__((ext_vector_type(4)));
inline unsigned char emu_rbl_b8(const __amdgpu_buffer_rsrc_t& r, unsigned v, int s) { unsigned char x; emu_buf_bytes(r, v, s, &x, 1); return x; }
inline unsigned emu_rbl_b32(const __amdgpu_buffer_rsrc_t& r, unsigned v, int s) { unsigned x; emu_buf_bytes(r, v, s, &x, 4); return x; }
inline emu_v4u emu_rbl_b128(const __amdgpu_buffer_rsrc_t& r, unsigned v, int s) { emu_v4u x; emu_buf_bytes(r, v, s, &x, 16); return x; }
#define __builtin_amdgcn_raw_buffer_load_b8(r, v, s, aux) emu_rbl_b8((r), (unsigned)(v), (int)(s))
#define __builtin_amdgcn_raw_buffer_load_b32(r, v, s, aux) emu_rbl_b32((r), (unsigned)(v), (int)(s))
#define __builtin_amdgcn_raw_buffer_load_b128(r, v, s, aux) emu_rbl_b128((r), (unsigned)(v), (int)(s))
/* v_rcp_f32: within an ulp on the card; 1 / x here (no test compares it with a host value: two kernels that both take it) */
#define __builtin_amdgcn_rcpf(x) (1.0f / (float)(x))
/* __shfl_up: lane L reads lane L - delta of its group (its own value below the group's start) */
inline int __shfl_up(int v, unsigned delta, int width = 32) {
    const int lane = (int)threadIdx.x & 31, in_group = lane & (width - 1);
    return emu_shfl_from_i(v, in_group >= (int)delta ? lane - (int)delta : lane);
}
inline unsigned __shfl_up(unsigned v, unsigned delta, int width = 32) { return (unsigned)__shfl_up((int)v, delta, width); }
/* a copy completes before it returns */
inline hipError_t hipMemcpy(void* dst, const void* src, size_t n, hipMemcpyKind) { std::memmove(dst, src, n); return hipSuccess; }
/* a system-scope fence orders nothing more between fibers on one thread */
inline void __threadfence_system() {}
/* every copy completes before it returns, as every launch does */
inline hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                   size_t width, size_t height, hipMemcpyKind, hipStream_t) {
    for (size_t r = 0; r < height; ++r)
        std::memmove((char*)dst + r * dpitch, (const char*)src + r * spitch, width);
    return hipSuccess;
}
