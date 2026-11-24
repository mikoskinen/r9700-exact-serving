/* r4d_ds41_psf.inc -- lever PSF W1's op ds41_q_window in r4d_rows.cpp, included three times as r4d_ds41_ggml.inc is
 * (R4D_DS41_SPECS, R4D_DS41_SCHEMAS, R4D_DS41_ROWS). No include guard, on purpose. Declared only where its unit is built
 * (R4D_HAVE_PSF: CMakeLists.txt found the Python 3 the unit's generated bodies need) and the GGUF layout is (R4D_HAVE_GGML). */
#if defined(R4D_HAVE_PSF) && defined(R4D_HAVE_GGML)
#if defined(R4D_DS41_SPECS)

/* ds41_q_window: x [M, K] -> y = x . w^T [M, N], y2 = x . w2^T [M, N2] (gemm_nt_ggml_pair), h = rmsnorm(y; g, eps, wadd, mult)
 * [M, N], q = rope(h . wb^T) [M, Nb] (gemm_nt_ggml at K = N, then ds41_rope_rows over n_head x head_dim, in place). */
static const RadParamSpec pDs41QWindow[] = { P_INT("M"), P_INT("N"), P_INT("N2"), P_INT("K"), P_INT("Nb"), P_STR("type"),
    P_STR("dtype"), P_F64("eps"), P_F64O("wadd"), P_F64O("mult"), P_INTO("n_head"), P_INTO("head_dim"), P_INTO("rot"), P_INTO("off"),
    P_STRO("mode"), P_INTO("inverse") };
static const RadOperandSpec oDs41QWindow[] = {
    { "x", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WEIGHT, 0 }, { "w2", RAD_OPD_WEIGHT, 0 }, { "g", RAD_OPD_WEIGHT, 0 },
    { "wb", RAD_OPD_WEIGHT, 0 }, { "cos_sin", RAD_OPD_IN, 1 }, { "positions", RAD_OPD_IN, 1 }, { "y", RAD_OPD_OUT, 0 },
    { "y2", RAD_OPD_OUT, 0 }, { "h", RAD_OPD_OUT, 0 }, { "q", RAD_OPD_OUT, 0 },
};
static const RadConstraint cDs41QWindow[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("N2", 1), C_GE("Nb", 1), C_GE("K", 256), C_DIV("K", 256), C_DIV("N", 128),
    C_IN("type", "q8_0_il16b"), C_IN("dtype", "bf16"),   /* the rope's parameters are optional (absent: no rope): the launch checks them */
};

#elif defined(R4D_DS41_SCHEMAS)

SCHEMA("ds41_q_window", pDs41QWindow, oDs41QWindow,
       "gemm_nt_ggml_pair (x, w, w2 -> y, y2; type, N, N2, K) then rmsnorm (y, g -> h; n = N, eps, wadd, mult) then gemm_nt_ggml "
       "(h, wb -> q; N = Nb, K = N) then, where cos_sin and positions are given, ds41_rope_rows (q, cos_sin, positions; n_head, "
       "head_dim, rot, off, mode, inverse) in place: y, y2, h and q as the three or four ops leave them. A DeepSeek-V4.1 attention's query chain with its window key's "
       "projection (q_a + kv, q_a_norm, q_b, the query rope)."),

#elif defined(R4D_DS41_ROWS)

/* Lever PSF W1 (DRAFTER track round 168): one launch with a grid barrier between the four library bodies where lever WMK's plan
 * at the height is one of the unit's instances, else the four launches (r4d_ds41_psf.hip). */
{ "ds41_q_window_q8il", "ds41_q_window", "gemm",
  "gemm_nt_ggml_pair, rmsnorm, gemm_nt_ggml and ds41_rope_rows as ONE launch: G resident blocks run each op's library body over "
  "its own library grid with an agent-scope grid barrier between; heights the window has no instance for run the four launches",
  "any M (the window at 1..48 rows), K a multiple of 256, N a multiple of 128; q8_0_il16b weights", "bf16 x, y, y2, h and q, f32 gain and cos_sin, i32 "
  "positions",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDs41QWindow), NOTUNE,
  r4d_rad_ds41_q_window_init, r4d_rad_ds41_q_window_fini, r4d_rad_ds41_q_window, nullptr, r4d_ds41_q_window_layout,
  r4d_ds41_q_window_relayout, r4d_shape_ds41_q_window, r4d_ds41_q_window_unrelayout, r4d_fuse_ds41_q_window },

#endif
#endif  /* R4D_HAVE_PSF && R4D_HAVE_GGML */
