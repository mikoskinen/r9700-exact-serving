/* r4d_ds41_psf.inc -- lever PSF W1's op ds41_q_window in r4d_rows.cpp, included three times as r4d_ds41_ggml.inc is
 * (R4D_DS41_SPECS, R4D_DS41_SCHEMAS, R4D_DS41_ROWS). No include guard, on purpose. Declared only where its unit is built
 * (R4D_HAVE_PSF: CMakeLists.txt found the Python 3 the unit's generated bodies need) and the GGUF layout is (R4D_HAVE_GGML). */
#if defined(R4D_HAVE_PSF) && defined(R4D_HAVE_GGML)
#if defined(R4D_DS41_SPECS)

/* ds41_q_window: x [M, K] -> y = x . w^T [M, N], y2 = x . w2^T [M, N2] (gemm_nt_ggml_pair), h = rmsnorm(y; g, eps, wadd, mult)
 * [M, N], q = rope(h . wb^T) [M, Nb] (gemm_nt_ggml at K = N, then ds41_rope_rows over n_head x head_dim, in place). */
static const RadParamSpec pDs41QWindow[] = { P_INT("M"), P_INT("N"), P_INT("N2"), P_INT("K"), P_INT("Nb"), P_STR("type"),
    P_STR("dtype"), P_F64("eps"), P_F64O("wadd"), P_F64O("mult"), P_INTO("n_head"), P_INTO("head_dim"), P_INTO("rot"), P_INTO("off"),
    P_STRO("mode"), P_INTO("inverse"), P_F64O("kv_eps"), P_INTO("kv_rot"), P_INTO("kv_off"), P_INTO("block_size"), P_STRO("kv_dtype") };
static const RadOperandSpec oDs41QWindow[] = {
    { "x", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WEIGHT, 0 }, { "w2", RAD_OPD_WEIGHT, 0 }, { "g", RAD_OPD_WEIGHT, 0 },
    { "wb", RAD_OPD_WEIGHT, 0 }, { "cos_sin", RAD_OPD_IN, 1 }, { "positions", RAD_OPD_IN, 1 }, { "y", RAD_OPD_OUT, 0 },
    { "y2", RAD_OPD_OUT, 0 }, { "h", RAD_OPD_OUT, 0 }, { "q", RAD_OPD_OUT, 0 },
    /* lever PSF W1k (round 170): the window key's fold over y2, all six or none */
    { "kv_w", RAD_OPD_WEIGHT, 1 }, { "kv_y", RAD_OPD_OUT, 1 }, { "slot_mapping", RAD_OPD_IN, 1 }, { "kv_cache", RAD_OPD_INOUT, 1 },
    { "kv_cos_sin", RAD_OPD_IN, 1 }, { "kv_positions", RAD_OPD_IN, 1 },
};
static const RadConstraint cDs41QWindow[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("N2", 1), C_GE("Nb", 1), C_GE("K", 256), C_DIV("K", 256), C_DIV("N", 128),
    C_IN("type", "q8_0_il16b"), C_IN("dtype", "bf16"),   /* the rope's parameters are optional (absent: no rope): the launch checks them */
};

/* ds41_o_window (lever PSF W1o, DRAFTER round 170): o [M, n_head x head_dim] roped in place (rope_rows_roundtrip: rot, off, mode,
 * inverse, block, format, scale), oa = [o[:, :K] . w0^T | o[:, K:] . w1^T] [M, N + N2] (gemm_nt_ggml_pair), out = oa . wb^T [M, Nb]
 * (gemm_nt_ggml at K = N + N2), and mhc_mix (h, fn, hc_scale, hc_base -> pre, post, comb; n, hc, iterations, eps, hc_eps). */
static const RadParamSpec pDs41OWindow[] = { P_INT("M"), P_INT("n_head"), P_INT("head_dim"), P_INT("rot"), P_INT("off"), P_STR("mode"),
    P_INT("inverse"), P_INT("block"), P_STR("format"), P_STR("scale"), P_INT("N"), P_INT("N2"), P_INT("K"), P_INT("Nb"), P_STR("type"),
    P_STR("dtype"), P_INT("n"), P_INT("hc"), P_INT("iterations"), P_F64("eps"), P_F64("hc_eps") };
static const RadOperandSpec oDs41OWindow[] = {
    { "o", RAD_OPD_INOUT, 0 }, { "cos_sin", RAD_OPD_IN, 0 }, { "positions", RAD_OPD_IN, 0 }, { "w0", RAD_OPD_WEIGHT, 0 },
    { "w1", RAD_OPD_WEIGHT, 0 }, { "wb", RAD_OPD_WEIGHT, 0 }, { "h", RAD_OPD_IN, 0 }, { "fn", RAD_OPD_WEIGHT, 0 },
    { "hc_scale", RAD_OPD_WEIGHT, 0 }, { "hc_base", RAD_OPD_WEIGHT, 0 }, { "oa", RAD_OPD_OUT, 0 }, { "out", RAD_OPD_OUT, 0 },
    { "pre", RAD_OPD_OUT, 0 }, { "post", RAD_OPD_OUT, 0 }, { "comb", RAD_OPD_OUT, 0 },
};
static const RadConstraint cDs41OWindow[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("N2", 1), C_GE("Nb", 1), C_GE("K", 256), C_DIV("K", 256), C_DIV("N", 128), C_DIV("N2", 128),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("iterations", 1), C_LE("iterations", 256), C_GE("block", 1),
    C_IN("type", "q8_0_il16b"), C_IN("dtype", "bf16"), C_IN("format", "fp8_e4m3"), C_IN("scale", "ue8m0"), C_IN("mode", "gptj"),
};

#elif defined(R4D_DS41_SCHEMAS)

SCHEMA("ds41_q_window", pDs41QWindow, oDs41QWindow,
       "gemm_nt_ggml_pair (x, w, w2 -> y, y2; type, N, N2, K) then rmsnorm (y, g -> h; n = N, eps, wadd, mult) then gemm_nt_ggml "
       "(h, wb -> q; N = Nb, K = N) then, where cos_sin and positions are given, ds41_rope_rows (q, cos_sin, positions; n_head, "
       "head_dim, rot, off, mode, inverse) in place: y, y2, h and q as the three or four ops leave them. A DeepSeek-V4.1 attention's query chain with its window key's "
       "projection (q_a + kv, q_a_norm, q_b, the query rope). Where kv_w, kv_y, slot_mapping, kv_cache, kv_cos_sin and kv_positions are "
       "given, then rmsnorm_rope_roundtrip_kv_store (y2, kv_w -> kv_y, the cache rows; n = N2, kv_eps, one head of N2, kv_rot, kv_off, "
       "gptj, inverse 0, blocks of 32 fp8_e4m3 / ue8m0, block_size, kv_dtype): the window key's fold."),
SCHEMA("ds41_o_window", pDs41OWindow, oDs41OWindow,
       "rope_rows_roundtrip (o, cos_sin, positions; n_head, head_dim, rot, off, mode, inverse, block, format, scale) in place, then "
       "gemm_nt_ggml_pair (o's columns [0, K) and [K, 2K), w0, w1 -> oa's columns [0, N) and [N, N + N2); type, K) and gemm_nt_ggml "
       "(oa, wb -> out; N = Nb, K = N + N2), and mhc_mix (h, fn, hc_scale, hc_base -> pre, post, comb; n, hc, iterations, eps, "
       "hc_eps): o, oa, out, pre, post and comb as the five launches leave them. A DeepSeek-V4.1 attention's output chain (the "
       "inverse rope, its fp8 round trip, the two grouped output projections, the output projection) with the next mHC mix."),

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

/* Lever PSF W1o (DRAFTER track round 170): one launch with two grid barriers (split || rope | o_a pair || split | o_b || finish) where
 * lever WMK's plans at the height are the unit's instances, the rope takes its rope_rt8 form and mhc_mix its stock split (1..32 rows),
 * else the five launches (r4d_ds41_psf.hip). No `replaces` hook: the pair's operands are column views of o and oa, which a fusion
 * step's wiring cannot name. */
{ "ds41_o_window_q8il", "ds41_o_window", "gemm",
  "rope_rows_roundtrip, gemm_nt_ggml_pair, mhc_mix and gemm_nt_ggml as ONE launch: G resident blocks run each op's library body "
  "over its own library grid, three phases between two agent-scope grid barriers; heights the window has no instance for run the "
  "five launches",
  "any M (the window at 1..32 rows), K a multiple of 256, N and N2 multiples of 128; q8_0_il16b weights, hc 2..8",
  "bf16 o, h, oa and out, f32 cos_sin, fn, hc_scale, hc_base, pre, post and comb, i32 positions",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDs41OWindow), NOTUNE,
  r4d_rad_ds41_o_window_init, r4d_rad_ds41_o_window_fini, r4d_rad_ds41_o_window, r4d_rad_ds41_o_window_scratch,
  r4d_ds41_o_window_layout, r4d_ds41_o_window_relayout, r4d_shape_ds41_o_window, r4d_ds41_o_window_unrelayout, nullptr },

#endif
#endif  /* R4D_HAVE_PSF && R4D_HAVE_GGML */
