/* r4d_ds41_walk_shapes.inc -- operand descriptions of dspark_walk_step (lever W1); included at the end of
 * r4d_shapes.cpp for its helpers (opd, opd_idx, R4D_PICK, pi).
 *
 * In schema order: logits [M * steps, N] f32, anchor (ids < n_vocab at anchor_stride), prev [M, 4 * world]
 * (the previous step's gathered key slots: a u64 key and 8 bytes of padding each), pred / succ [n_vocab, rank] bf16, keys [M, 4] (this
 * step's key slot a sequence, its u64 max-ed into), tokens [M, steps] i32. Random keys are legal input:
 * a key decodes to some id, and an id outside [0, n_vocab) contributes zeros. */
extern "C" int r4d_shape_dspark_walk_step(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), steps = pi(p, n_p, "steps"), R = pi(p, n_p, "rank");
    const int64_t V = pi(p, n_p, "n_vocab"), N = pi(p, n_p, "N"), voff = pi(p, n_p, "vocab_off", 0);
    const int64_t world = pi(p, n_p, "world"), astr = pi(p, n_p, "anchor_stride", 1);
    if (M <= 0 || steps <= 0 || R <= 0 || V <= 0 || N <= 0 || voff < 0 || voff + N > V || world <= 0 || astr < 1)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M * steps, N),           /* logits, this rank's shard */
        opd_idx((M - 1) * astr + 1, 0, V),              /* anchor */
        opd((uint32_t)RAD_F32, M, 4 * world),           /* prev, gathered key slots */
        opd((uint32_t)RAD_BF16, V, R),                  /* pred */
        opd((uint32_t)RAD_BF16, V, R),                  /* succ */
        opd((uint32_t)RAD_F32, M, 4),                   /* keys, one slot a sequence */
        opd_idx(M, steps, V),                           /* tokens */
    };
    R4D_PICK(l);
}

/* lever W8S (DRAFTER track round 112): dspark_walk_step_w8 = dspark_walk_step's operands + succ8 [n_vocab, rank] i8 + sscale
 * [n_vocab, 1] bf16. */
extern "C" int r4d_shape_dspark_walk_step_w8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), steps = pi(p, n_p, "steps"), R = pi(p, n_p, "rank");
    const int64_t V = pi(p, n_p, "n_vocab"), N = pi(p, n_p, "N"), voff = pi(p, n_p, "vocab_off", 0);
    const int64_t world = pi(p, n_p, "world"), astr = pi(p, n_p, "anchor_stride", 1);
    if (M <= 0 || steps <= 0 || R <= 0 || V <= 0 || N <= 0 || voff < 0 || voff + N > V || world <= 0 || astr < 1)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M * steps, N),           /* logits, this rank's shard */
        opd_idx((M - 1) * astr + 1, 0, V),              /* anchor */
        opd((uint32_t)RAD_F32, M, 4 * world),           /* prev, gathered key slots */
        opd((uint32_t)RAD_BF16, V, R),                  /* pred */
        opd((uint32_t)RAD_BF16, V, R),                  /* succ */
        opd((uint32_t)RAD_F32, M, 4),                   /* keys, one slot a sequence */
        opd_idx(M, steps, V),                           /* tokens */
        opd((uint32_t)RAD_I8, V, R),                    /* succ8, the codes */
        opd((uint32_t)RAD_BF16, V, 1),                  /* sscale, one a row */
    };
    R4D_PICK(l);
}

/* lever WSP (DRAFTER track round 84): dspark_walk_part, in schema order: logits [M * steps, N] f32 (part 2), anchor (part 1),
 * pred / succ [n_vocab, rank] bf16, acc [M, N] f32, keys [M, 4] (part 2). */
extern "C" int r4d_shape_dspark_walk_part(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), steps = pi(p, n_p, "steps"), R = pi(p, n_p, "rank");
    const int64_t V = pi(p, n_p, "n_vocab"), N = pi(p, n_p, "N"), voff = pi(p, n_p, "vocab_off", 0);
    const int64_t astr = pi(p, n_p, "anchor_stride", 1);
    if (M <= 0 || steps <= 0 || R <= 0 || V <= 0 || N <= 0 || voff < 0 || voff + N > V || astr < 1) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M * steps, N),           /* logits, this rank's shard */
        opd_idx((M - 1) * astr + 1, 0, V),              /* anchor */
        opd((uint32_t)RAD_BF16, V, R),                  /* pred */
        opd((uint32_t)RAD_BF16, V, R),                  /* succ */
        opd((uint32_t)RAD_F32, M, N),                   /* acc */
        opd((uint32_t)RAD_F32, M, 4),                   /* keys, one slot a sequence */
    };
    R4D_PICK(l);
}

/* lever W1P (DRAFTER track round 127): dspark_walk_step_ag, in schema order: dspark_walk_step's seven, then gath [M, 4 * world_size]
 * f32 (the gathered key slots). */
extern "C" int r4d_shape_dspark_walk_step_ag(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t world = pi(p, n_p, "world_size"), M = pi(p, n_p, "M");
    if (world <= 0 || M <= 0) return RAD_E_UNSUPPORTED;
    if (operand == 7) {
        const RadOpdDesc l[] = { opd((uint32_t)RAD_F32, M, 4 * world) };
        if (!out) return RAD_E_INVAL;
        *out = l[0];
        return RAD_OK;
    }
    return r4d_shape_dspark_walk_step(p, n_p, operand, out);
}

/* lever W1P on W8S (DRAFTER round 145): dspark_walk_step_ag_w8, in schema order: dspark_walk_step_ag's eight, then succ8
 * [n_vocab, rank] i8 and sscale [n_vocab, 1] bf16 (dspark_walk_step_w8's operands 7 / 8). */
extern "C" int r4d_shape_dspark_walk_step_ag_w8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand == 8 || operand == 9) return r4d_shape_dspark_walk_step_w8(p, n_p, operand - 1, out);
    return r4d_shape_dspark_walk_step_ag(p, n_p, operand, out);
}

/* lever WRP (DRAFTER track round 173): dspark_walk_run_ag_w8, in schema order: logits [M * steps, N] f32, anchor, pred / succ
 * [n_vocab, rank] bf16, keys [steps * wseqs, 4] f32, tokens [M, steps], gath [steps * wseqs, 4 * world_size] f32, succ8 [n_vocab,
 * rank] i8, sscale [n_vocab, 1] bf16. */
extern "C" int r4d_shape_dspark_walk_run_ag_w8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), steps = pi(p, n_p, "steps"), R = pi(p, n_p, "rank");
    const int64_t V = pi(p, n_p, "n_vocab"), N = pi(p, n_p, "N"), voff = pi(p, n_p, "vocab_off", 0);
    const int64_t world = pi(p, n_p, "world_size"), astr = pi(p, n_p, "anchor_stride", 1), ws = pi(p, n_p, "wseqs");
    if (M <= 0 || steps <= 0 || R <= 0 || V <= 0 || N <= 0 || voff < 0 || voff + N > V || world <= 0 || astr < 1 || ws < M)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M * steps, N),           /* logits, this rank's shard */
        opd_idx((M - 1) * astr + 1, 0, V),              /* anchor */
        opd((uint32_t)RAD_BF16, V, R),                  /* pred */
        opd((uint32_t)RAD_BF16, V, R),                  /* succ */
        opd((uint32_t)RAD_F32, steps * ws, 4),          /* keys, every step's slots */
        opd_idx(M, steps, V),                           /* tokens */
        opd((uint32_t)RAD_F32, steps * ws, 4 * world),  /* gath, every step's gathered slots */
        opd((uint32_t)RAD_I8, V, R),                    /* succ8, the codes */
        opd((uint32_t)RAD_BF16, V, 1),                  /* sscale, one a row */
    };
    R4D_PICK(l);
}
