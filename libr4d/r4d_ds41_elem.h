/* r4d_ds41_elem.h -- launches and shape hooks of DeepSeek-V4.1's elem ops; included by r4d_plugin.h
 * inside its extern "C". */
#ifndef R4D_DS41_ELEM_H
#define R4D_DS41_ELEM_H

/* Launches (r4d_ds41_elem.hip). */
int r4d_rad_token_map(const RadArgs* a, RadStream stream);
/* lever BI's tracer: a 64-bit fingerprint a row (debug, RADIANCE_DS41_BITRACE) */
int r4d_rad_bi_rowhash(const RadArgs* a, RadStream stream);
int r4d_rad_stream_gate_add(const RadArgs* a, RadStream stream);
int r4d_rad_ds41_rope_rows(const RadArgs* a, RadStream stream);
int r4d_rad_quant_roundtrip(const RadArgs* a, RadStream stream);
int r4d_rad_mhc_mix(const RadArgs* a, RadStream stream);
int64_t r4d_rad_mhc_mix_scratch(const RadArgs* a);
int r4d_rad_mhc_mix_fin(const RadArgs* a, RadStream stream);   /* lever MXA: mhc_mix in its FIN form */
/* tests: pin mhc_mix's one-launch form (1), the split and finish kernels (0), or the environment (-1) */
void r4d_ds41_mix_fuse_force(int on);
int r4d_rad_mhc_collapse(const RadArgs* a, RadStream stream);
int r4d_rad_softmax_pool(const RadArgs* a, RadStream stream);
int r4d_rad_entry_store(const RadArgs* a, RadStream stream);
/* lever KVWIN: a key row packed into the fp8 window slot */
int r4d_rad_window_store(const RadArgs* a, RadStream stream);
int r4d_rad_add_fold4(const RadArgs* a, RadStream stream);   /* tp8 loop P108c */
int r4d_rad_router_scored_topk(const RadArgs* a, RadStream stream);
int r4d_rad_router_scored_topk_scatter(const RadArgs* a, RadStream stream);
/* lever FUSE-R (ds41-fuse): gemm_nt_f32 + router_scored_topk + moe_scatter in one launch (the GEMM's last arriver ranks and
 * sorts), its op instance's arrival counter taken at init */
int r4d_rad_router_gemm_scored_scatter(const RadArgs* a, RadStream stream);
int r4d_rad_router_gemm_scored_scatter_init(const RadParam*, int, int rank, int world, void** out);
void r4d_rad_router_gemm_scored_scatter_fini(void* inst);
int r4d_rad_embed_lookup_planes(const RadArgs* a, RadStream stream);
/* The fused chains (one launch each, byte-identical to the chain r4d_fuse.cpp declares). */
int r4d_rad_rmsnorm_rope_roundtrip(const RadArgs* a, RadStream stream);
/* rmsnorm_rope_roundtrip + kv_store of its row (lever K1 fold c) */
int r4d_rad_rmsnorm_rope_roundtrip_kv_store(const RadArgs* a, RadStream stream);
int r4d_rad_rope_rows_roundtrip(const RadArgs* a, RadStream stream);
int r4d_rad_rope_rows_roundtrip_i8g(const RadArgs* a, RadStream stream);   /* lever A8D */
int r4d_rad_mhc_collapse_rmsnorm(const RadArgs* a, RadStream stream);
int r4d_rad_mhc_post_collapse_rmsnorm(const RadArgs* a, RadStream stream);
/* lever DPH (DRAFTER track round 68): the same op with the norm in rmsnorm_bf16's 256-lane partition (the chain's bytes) */
int r4d_rad_mhc_post_collapse_rmsnorm_l256(const RadArgs* a, RadStream stream);
/* lever CNL (DRAFTER track round 153): mhc_collapse_rmsnorm with the norm in rmsnorm_bf16's 256-lane partition */
int r4d_rad_mhc_collapse_rmsnorm_l256(const RadArgs* a, RadStream stream);
/* lever BIW (DRAFTER track round 75): the fused norms at the 1024-thread form at every M (the <= 32-row pieces' bytes in one launch) */
int r4d_rad_mhc_post_collapse_rmsnorm_w1k(const RadArgs* a, RadStream stream);
int r4d_rad_mhc_collapse_rmsnorm_w1k(const RadArgs* a, RadStream stream);
int r4d_rad_rmsnorm_rope_roundtrip_kv_store_w1k(const RadArgs* a, RadStream stream);
/* lever M1 (ds41-int9b): mhc_post_collapse_rmsnorm + mhc_mix over its out, one op (three launches), and its scratch */
int r4d_rad_mhc_post_collapse_rmsnorm_mix(const RadArgs* a, RadStream stream);
int64_t r4d_rad_mhc_post_collapse_rmsnorm_mix_scratch(const RadArgs* a);
/* tests only (r4d_selftest's mutation controls): 0 the production forms, else a deliberately NOT exact variant */
void r4d_i9b_mutate(int which);

/* Shapes (r4d_ds41_elem_shapes.inc), libref's ref_<op>_shape operand for operand. */
int r4d_shape_token_map(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_stream_gate_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_rope_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_quant_roundtrip(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_mhc_mix(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_mhc_collapse(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_softmax_pool(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_entry_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_window_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_add_fold4(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_router_scored_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_router_scored_topk_scatter(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_router_gemm_f32_scored_topk_scatter(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_embed_lookup_planes(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_rmsnorm_rope_roundtrip(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_rmsnorm_rope_roundtrip_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_rope_rows_roundtrip(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_rope_rows_roundtrip_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);   /* lever A8D */
int r4d_shape_mhc_collapse_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_mhc_post_collapse_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_mhc_post_collapse_rmsnorm_mix(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* The chains the fused rows replace (r4d_fuse.cpp). */
int r4d_fuse_rmsnorm_rope_roundtrip(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r4d_fuse_rope_rows_roundtrip(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r4d_fuse_mhc_collapse_rmsnorm(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r4d_fuse_mhc_post_collapse_rmsnorm(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r4d_fuse_router_scored_topk_scatter(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r4d_fuse_router_gemm_f32_scored_topk_scatter(const RadParam*, int, uint64_t, int, RadFuseStep*);

#endif
