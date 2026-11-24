/* r4d_ds41_psf_shapes.inc -- operand descriptions of lever PSF W1's ds41_q_window (r4d_ds41_psf.hip); included at the end of
 * r4d_shapes.cpp for its helpers, beside r4d_ds41_ggml_shapes.inc. Each GGUF weight in its float logical form, as
 * gemm_nt_ggml's: w [N, K], w2 [N2, K], wb [Nb, N]; the gain f32 [N]; cos_sin a rope_table plane of M rows. */
#if defined(R4D_HAVE_PSF) && defined(R4D_HAVE_GGML)
extern "C" int r4d_shape_ds41_q_window(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const char* ty = r4d_pgets(p, n_p, "type");
    const int64_t M = pi(p, n_p, "M"), N = pi(p, n_p, "N"), N2 = pi(p, n_p, "N2"), K = pi(p, n_p, "K"), Nb = pi(p, n_p, "Nb");
    const int64_t nh = pi(p, n_p, "n_head"), hd = pi(p, n_p, "head_dim"), rot = pi(p, n_p, "rot"), off = pi(p, n_p, "off", -1);
    const bool rope = rot > 0;   /* the rope's parameters given: cos_sin and positions are operands */
    const int64_t bs = pi(p, n_p, "block_size"), krot = pi(p, n_p, "kv_rot"), koff = pi(p, n_p, "kv_off", -1);
    const int64_t nb = bs > 0 ? (M + bs - 1) / bs + 2 : 0;
    if (bs > 0 && (krot < 2 || (krot & 1) || koff < 0 || koff + krot > N2)) return RAD_E_UNSUPPORTED;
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
        /* lever PSF W1k (round 170): the window key's fold, where block_size is given */
        bs > 0 ? opd((uint32_t)RAD_F32, N2) : opd_none(),                      /* kv_w */
        bs > 0 ? opd(D, M, N2) : opd_none(),                                    /* kv_y */
        bs > 0 ? opd_idx(M, 0, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE) : opd_none(), /* slot_mapping */
        bs > 0 ? opd(dt_act(p, n_p, "kv_dtype"), nb, 1, bs, N2) : opd_none(),  /* kv_cache */
        bs > 0 ? opd((uint32_t)RAD_F32, M, krot) : opd_none(),                  /* kv_cos_sin */
        bs > 0 ? opd_idx(M, 0, M) : opd_none(),                                 /* kv_positions */
    };
    R4D_PICK(l);
}
/* ds41_o_window (lever PSF W1o, DRAFTER round 170): o [M, nh x hd] in place, cos_sin [M, rot] (a rope_table plane), positions [M],
 * the GGUF weights in their float logical forms (w0 [N, K], w1 [N2, K], wb [Nb, N + N2]), mhc_mix's (fn [hc (hc + 2), hc n], hc_scale
 * [3], hc_base [hc (hc + 2)]), oa [M, N + N2], out [M, Nb], pre / post [M, hc], comb [M, hc x hc]. */
extern "C" int r4d_shape_ds41_o_window(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const char* ty = r4d_pgets(p, n_p, "type");
    const int64_t M = pi(p, n_p, "M"), N = pi(p, n_p, "N"), N2 = pi(p, n_p, "N2"), K = pi(p, n_p, "K"), Nb = pi(p, n_p, "Nb");
    const int64_t nh = pi(p, n_p, "n_head"), hd = pi(p, n_p, "head_dim"), rot = pi(p, n_p, "rot"), off = pi(p, n_p, "off", -1);
    const int64_t n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    if (!ty || std::strcmp(ty, "q8_0_il16b") || M <= 0 || N <= 0 || N2 <= 0 || K <= 0 || Nb <= 0 || K % 32 || (N + N2) % 32 ||
        nh * hd != 2 * K || rot < 2 || (rot & 1) || off < 0 || off + rot > hd || n <= 0 || hc < 2 || hc > 8)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, nh * hd),                             /* o, in place */
        opd((uint32_t)RAD_F32, M, rot),                 /* cos_sin */
        opd_idx(M, 0, M),                               /* positions */
        opd((uint32_t)RAD_F32, N, K),                   /* w0 (o_a group 0), the logical form */
        opd((uint32_t)RAD_F32, N2, K),                  /* w1 (o_a group 1) */
        opd((uint32_t)RAD_F32, Nb, N + N2),             /* wb (o_b) */
        opd(D, M, hc * n),                              /* h */
        opd((uint32_t)RAD_F32, hc * (hc + 2), hc * n),  /* fn */
        opd((uint32_t)RAD_F32, 3),                      /* hc_scale */
        opd((uint32_t)RAD_F32, hc * (hc + 2)),          /* hc_base */
        opd(D, M, N + N2),                              /* oa */
        opd(D, M, Nb),                                  /* out */
        opd((uint32_t)RAD_F32, M, hc),                  /* pre */
        opd((uint32_t)RAD_F32, M, hc),                  /* post */
        opd((uint32_t)RAD_F32, M, hc * hc),             /* comb */
    };
    R4D_PICK(l);
}
#endif
