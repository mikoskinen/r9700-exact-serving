/* r4d_ds41_psf_shapes.inc -- operand descriptions of lever PSF W1's ds41_q_window (r4d_ds41_psf.hip); included at the end of
 * r4d_shapes.cpp for its helpers, beside r4d_ds41_ggml_shapes.inc. Each GGUF weight in its float logical form, as
 * gemm_nt_ggml's: w [N, K], w2 [N2, K], wb [Nb, N]; the gain f32 [N]; cos_sin a rope_table plane of M rows. */
#if defined(R4D_HAVE_PSF) && defined(R4D_HAVE_GGML)
extern "C" int r4d_shape_ds41_q_window(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const char* ty = r4d_pgets(p, n_p, "type");
    const int64_t M = pi(p, n_p, "M"), N = pi(p, n_p, "N"), N2 = pi(p, n_p, "N2"), K = pi(p, n_p, "K"), Nb = pi(p, n_p, "Nb");
    const int64_t nh = pi(p, n_p, "n_head"), hd = pi(p, n_p, "head_dim"), rot = pi(p, n_p, "rot"), off = pi(p, n_p, "off", -1);
    const bool rope = rot > 0;   /* the rope's parameters given: cos_sin and positions are operands */
    if (!ty || std::strcmp(ty, "q8_0_il16b") || M <= 0 || N <= 0 || N2 <= 0 || K <= 0 || Nb <= 0 || K % 32 || N % 32 ||
        (rope && (nh * hd != Nb || rot < 2 || (rot & 1) || off < 0 || off + rot > hd)))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, K),                       /* x */
        opd((uint32_t)RAD_F32, N, K),       /* w (q_a), the logical form */
        opd((uint32_t)RAD_F32, N2, K),      /* w2 (kv) */
        opd((uint32_t)RAD_F32, N),          /* g, q_a's norm gain */
        opd((uint32_t)RAD_F32, Nb, N),      /* wb (q_b) */
        rope ? opd((uint32_t)RAD_F32, M, rot) : opd_none(),   /* cos_sin */
        rope ? opd_idx(M, 0, M) : opd_none(),                 /* positions */
        opd(D, M, N),                       /* y */
        opd(D, M, N2),                      /* y2 */
        opd(D, M, N),                       /* h */
        opd(D, M, Nb),                      /* q */
    };
    R4D_PICK(l);
}
#endif
