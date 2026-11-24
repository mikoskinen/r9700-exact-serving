/* r4d_ds41_psf.h -- lever PSF W1 (DRAFTER track rounds 166-168): ds41_q_window, the DSpark stage's attention q segment
 * (gemm_nt_ggml_pair q_a + kv -> rmsnorm of q_a -> gemm_nt_ggml q_b -> ds41_rope_rows over q_b's output) as ONE launch
 * (r4d_ds41_psf.hip). Its own header, included only by the declaration sources (r4d_rows.cpp, r4d_shapes.cpp, r4d_fuse.cpp,
 * r4d_ds41_ggml_layout.cpp) and its unit, so adding it rebuilds no other device unit. Built only with R4D_HAVE_PSF
 * (CMakeLists.txt: a Python 3 interpreter generates the phases' bodies from the library's own sources). */
#ifndef R4D_DS41_PSF_H
#define R4D_DS41_PSF_H
#include "rad_abi.h"
#ifdef __cplusplus
extern "C" {
#endif
/* The launch (r4d_ds41_psf.hip) and its instance (the grid barrier's words a resolved op). */
int  r4d_rad_ds41_q_window(const RadArgs*, RadStream);
int  r4d_rad_ds41_q_window_init(const RadParam* p, int n_p, int rank, int world, void** out);
void r4d_rad_ds41_q_window_fini(void* inst);
/* Operands (r4d_ds41_psf_decl.cpp): the shapes, the three GGUF weights' layout (each as gemm_nt_ggml stores it at its own K:
 * operands 1 and 2 at K, operand 4 at N), the chain it replaces (r4d_fuse.cpp). */
int r4d_shape_ds41_q_window(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_ds41_q_window_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                             const RadTensor* planes, int n_planes, RadLayout* out);
int r4d_ds41_q_window_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                               const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes);
int r4d_ds41_q_window_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                                 const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes);
int r4d_fuse_ds41_q_window(const RadParam* p, int n_p, uint64_t present, int step, RadFuseStep* out);
/* Bench / check access: the window's form at a height (0 = the chain), its declines, and the barrier's bounded-wait reports. */
long long r4d_ds41_psf_windows(void);
long long r4d_ds41_psf_chains(void);
long long r4d_ds41_psf_errors(void);
#ifdef __cplusplus
}
#endif
#endif
