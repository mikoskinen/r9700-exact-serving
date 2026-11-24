/* r4d_ds41_walk.inc -- lever W1's op, dspark_walk_step, in r4d_rows.cpp, included three times: R4D_DS41_SPECS
 * (parameter/operand specs and constraints, file scope), R4D_DS41_SCHEMAS (its kSchemas entry) and R4D_DS41_ROWS
 * (its kKernels entry). No include guard, on purpose.
 *
 * One step of DeepSeek-V4.1's DSpark Markov walk over the whole vocabulary on one rank's vocabulary shard
 * (r4d_ds41_walk.hip says the arithmetic and the key). Declared by deepseek41 only under
 * RADIANCE_DS41_DSPARK_WALK; libr4d is its only implementation (no libref oracle: tests/r4d_emu/test_ds41walk
 * holds the kernel to a host reference walk bit for bit). */
#if defined(R4D_DS41_SPECS)

static const RadParamSpec pDs41Walk[] = {
    P_INT("M"), P_INT("step"), P_INT("steps"), P_INT("rank"), P_INT("n_vocab"), P_INT("N"),
    P_INT("vocab_off"), P_INT("world"), P_INTO("anchor_stride"), P_STR("dtype"), P_INTO("form"),
};
static const RadOperandSpec oDs41Walk[] = {
    { "logits", RAD_OPD_IN, 0 },     { "anchor", RAD_OPD_IN, 0 }, { "prev", RAD_OPD_IN, 1 },
    { "pred", RAD_OPD_WEIGHT, 0 },   { "succ", RAD_OPD_WEIGHT, 0 }, { "keys", RAD_OPD_INOUT, 1 },
    { "tokens", RAD_OPD_OUT, 0 },
};
static const RadConstraint cDs41Walk[] = {
    C_GE("M", 1), C_GE("steps", 1), C_GE("step", 0), C_GE("rank", 32), C_LE("rank", 512), C_DIV("rank", 32),
    C_GE("n_vocab", 1), C_GE("N", 0), C_GE("vocab_off", 0), C_GE("world", 1), C_LE("world", 64),
    C_IN("dtype", "f32"),
};
/* lever W8S (DRAFTER track round 112): dspark_walk_step_w8 = dspark_walk_step + succ's int8 codes [n_vocab, rank] i8 and their row
 * scales [n_vocab, 1] bf16 (a weight sidecar's twin 'dspark.markov_w2.weight#pf', rtn i8 * bf16 [1 x 256]) as weights 7 / 8. Its own
 * op, so dspark_walk_step's schema -- and the hazard record of every walk issued without the codes -- stay as they were. */
extern "C" int r4d_shape_dspark_walk_step_w8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);   /* r4d_ds41_walk_shapes.inc
                                                                                                         (declared here, not in r4d_ds41_walk.h:
                                                                                                         every libr4d unit includes that) */
static const RadOperandSpec oDs41WalkW8[] = {
    { "logits", RAD_OPD_IN, 0 },     { "anchor", RAD_OPD_IN, 0 }, { "prev", RAD_OPD_IN, 1 },
    { "pred", RAD_OPD_WEIGHT, 0 },   { "succ", RAD_OPD_WEIGHT, 0 }, { "keys", RAD_OPD_INOUT, 1 },
    { "tokens", RAD_OPD_OUT, 0 },    { "succ8", RAD_OPD_WEIGHT, 0 }, { "sscale", RAD_OPD_WEIGHT, 0 },
};
static const RadConstraint cDs41WalkW8[] = {
    C_GE("M", 1), C_GE("steps", 1), C_GE("step", 0), C_GE("rank", 256), C_LE("rank", 256),
    C_GE("n_vocab", 1), C_GE("N", 0), C_GE("vocab_off", 0), C_GE("world", 1), C_LE("world", 64),
    C_IN("dtype", "f32"),
};
/* lever WSP (DRAFTER track round 84): dspark_walk_part, the WMMA form's step 0 in two parts */
static const RadParamSpec pDs41WalkPart[] = {
    P_INT("M"), P_INT("part"), P_INT("steps"), P_INT("rank"), P_INT("n_vocab"), P_INT("N"), P_INT("vocab_off"),
    P_INTO("anchor_stride"), P_STR("dtype"),
};
static const RadOperandSpec oDs41WalkPart[] = {
    { "logits", RAD_OPD_IN, 1 },     { "anchor", RAD_OPD_IN, 1 }, { "pred", RAD_OPD_WEIGHT, 0 },
    { "succ", RAD_OPD_WEIGHT, 0 },   { "acc", RAD_OPD_INOUT, 0 }, { "keys", RAD_OPD_INOUT, 1 },
};
/* lever W1P (DRAFTER track round 127): dspark_walk_step_ag = dspark_walk_step's parameters and operands + the all-gather's
 * (world_size, numel: the instance's key; the gathered rows `gath`) */
static const RadParamSpec pDs41WalkAg[] = {
    P_INT("M"), P_INT("step"), P_INT("steps"), P_INT("rank"), P_INT("n_vocab"), P_INT("N"),
    P_INT("vocab_off"), P_INT("world"), P_INTO("anchor_stride"), P_STR("dtype"), P_INTO("form"),
    P_INT("world_size"), P_INT("numel"),
};
static const RadOperandSpec oDs41WalkAg[] = {
    { "logits", RAD_OPD_IN, 0 },     { "anchor", RAD_OPD_IN, 0 }, { "prev", RAD_OPD_IN, 1 },
    { "pred", RAD_OPD_WEIGHT, 0 },   { "succ", RAD_OPD_WEIGHT, 0 }, { "keys", RAD_OPD_INOUT, 0 },
    { "tokens", RAD_OPD_OUT, 0 },    { "gath", RAD_OPD_OUT, 0 },
};
/* lever W1P on W8S (DRAFTER round 145): dspark_walk_step_ag_w8 = dspark_walk_step_ag + the codes / scales as weights 8 / 9 */
extern "C" int r4d_shape_dspark_walk_step_ag_w8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);   /* r4d_ds41_walk_shapes.inc */
static const RadOperandSpec oDs41WalkAgW8[] = {
    { "logits", RAD_OPD_IN, 0 },     { "anchor", RAD_OPD_IN, 0 }, { "prev", RAD_OPD_IN, 1 },
    { "pred", RAD_OPD_WEIGHT, 0 },   { "succ", RAD_OPD_WEIGHT, 0 }, { "keys", RAD_OPD_INOUT, 0 },
    { "tokens", RAD_OPD_OUT, 0 },    { "gath", RAD_OPD_OUT, 0 },    { "succ8", RAD_OPD_WEIGHT, 0 },
    { "sscale", RAD_OPD_WEIGHT, 0 },
};
static const RadConstraint cDs41WalkAg[] = {
    C_GE("M", 1), C_GE("steps", 1), C_GE("step", 0), C_EQ("rank", 256), C_GE("n_vocab", 1), C_GE("N", 0), C_GE("vocab_off", 0),
    C_EQ("world", 4), C_EQ("world_size", 4), C_GE("numel", 4), C_IN("dtype", "f32"), C_P2P,
};
/* lever WRP (DRAFTER track round 173): dspark_walk_run_ag_w8 = the W8S walk's scoring steps 0 .. steps - 1 (each with W1P's gather
 * tail) and the last token's merge as ONE launch, over every step's planes (wseqs rows a step) */
extern "C" int r4d_rad_dspark_walk_run_4rank(const RadArgs*, RadStream);   /* r4d_ar_entry.hip (declared here, not in
                                                                             r4d_ds41_walk.h: every libr4d unit includes that) */
extern "C" int r4d_shape_dspark_walk_run_ag_w8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);   /* r4d_ds41_walk_shapes.inc */
static const RadParamSpec pDs41WalkRun[] = {
    P_INT("M"), P_INT("steps"), P_INT("rank"), P_INT("n_vocab"), P_INT("N"), P_INT("vocab_off"), P_INT("world"),
    P_INTO("anchor_stride"), P_INT("wseqs"), P_STR("dtype"), P_INT("world_size"), P_INT("numel"),
};
static const RadOperandSpec oDs41WalkRun[] = {
    { "logits", RAD_OPD_IN, 0 },     { "anchor", RAD_OPD_IN, 0 },   { "pred", RAD_OPD_WEIGHT, 0 },
    { "succ", RAD_OPD_WEIGHT, 0 },   { "keys", RAD_OPD_INOUT, 0 },  { "tokens", RAD_OPD_OUT, 0 },
    { "gath", RAD_OPD_OUT, 0 },      { "succ8", RAD_OPD_WEIGHT, 0 }, { "sscale", RAD_OPD_WEIGHT, 0 },
};
static const RadConstraint cDs41WalkRun[] = {
    C_GE("M", 1), C_GE("steps", 1), C_LE("steps", 64), C_EQ("rank", 256), C_GE("n_vocab", 1), C_GE("N", 1), C_GE("vocab_off", 0),
    C_GE("wseqs", 1), C_EQ("world", 4), C_EQ("world_size", 4), C_GE("numel", 4), C_IN("dtype", "f32"), C_P2P,
};
static const RadConstraint cDs41WalkPart[] = {
    C_GE("M", 1), C_GE("part", 1), C_LE("part", 2), C_GE("steps", 1), C_GE("rank", 256), C_LE("rank", 256), C_GE("n_vocab", 1),
    C_GE("N", 1), C_GE("vocab_off", 0), C_IN("dtype", "f32"),
};

#elif defined(R4D_DS41_SCHEMAS)

SCHEMA("dspark_walk_step", pDs41Walk, oDs41Walk,
       "One step of DSpark's greedy Markov walk over the whole vocabulary, on one rank's vocabulary shard "
       "[vocab_off, vocab_off + N): step l's predecessor is the max of step l-1's gathered keys `prev` "
       "(16-byte slots, the u64 key first: an f32 [M, 4 * world] plane; the anchor at l = 0), written to tokens[s][l-1]; every "
       "column's score logits[s * steps + l][j] + sum_r pred[prev][r] * succ[vocab_off + j][r] (fma, r "
       "ascending) is keyed (ordered score bits << 32 | ~id: ties to the lower id, NaN never) and the shard's "
       "best max-ed into keys[s] (the u64 of a 16-byte slot, an f32 [M, 4] plane, zeroed before). step = steps only merges the "
       "last token. `form` (default 0) picks how a block reads succ (1: through LDS as whole lines); the bits are the "
       "same."),
SCHEMA("dspark_walk_step_ag", pDs41WalkAg, oDs41WalkAg,
       "lever W1P: dspark_walk_step at a scoring step (step < steps) followed by the all_gather of its keys, in one launch: keys "
       "[M, 4] as dspark_walk_step leaves them, then gath [M, 4 * world_size] = all_gather(keys, row 4) -- rank w's 16-byte slot "
       "of sequence s at gath[s][4 w .. 4 w + 3], its bytes 8..15 zero (the slot as the walk's fill leaves it). keys' first slot's "
       "bytes 8..11 serve the launch as a block ticket (they must be zero before it; nobody reads them). The same keys, gathered "
       "bytes and tokens as the two ops."),
SCHEMA("dspark_walk_step_w8", pDs41Walk, oDs41WalkW8,
       "dspark_walk_step (the same parameters, operands 0-6 and keys) with succ's int8 codes [n_vocab, rank] i8 and their row "
       "scales [n_vocab, 1] bf16 as two more weights (lever W8S; rank 256): while the walk's W8S switch is on (RADIANCE_DS41_WALK_W8=1 "
       "at load, or fn4 drafter_bf + 100) a WMMA-form step scores logits + scale[v] * (pred[prev] . codes[v]) (the codes widened "
       "exactly to bf16, the same 16 WMMAs in the same K order) -- rule B for the proposals; otherwise the bf16 succ, the plain "
       "op's bits."),
SCHEMA("dspark_walk_step_ag_w8", pDs41WalkAg, oDs41WalkAgW8,
       "lever W1P on lever W8S (DRAFTER round 145): dspark_walk_step_ag (the same parameters, operands 0-7) with succ's int8 codes "
       "[n_vocab, rank] i8 and their row scales [n_vocab, 1] bf16 as weights 8 / 9: while the walk's W8S switch is on "
       "(RADIANCE_DS41_WALK_W8=1 at load, or fn4 drafter_bf + 100) the scoring step is dspark_walk_step_w8's, then the same "
       "gather of its keys; otherwise dspark_walk_step_ag's bits."),
SCHEMA("dspark_walk_run_ag_w8", pDs41WalkRun, oDs41WalkRun,
       "lever WRP (DRAFTER round 173): a whole W8S walk in one launch -- the key fill of every step's slots (keys [steps * wseqs, 4] "
       "f32, step l's at rows l * wseqs ..), dspark_walk_step_ag_w8's scoring step + gather for l = 0 .. steps - 1 (gath [steps * "
       "wseqs, 4 * world_size] f32, step l's gathered rows at rows l * wseqs ..; step l > 0 reads step l - 1's) and dspark_walk_step's "
       "merge (tokens[s][steps - 1]); tokens[s][l - 1] as each step writes it. W8S WMMA form only (RADIANCE_DS41_WALK_WM=1 and the W8S "
       "switch on, rank 256; else refused). The same keys, gathered bytes and tokens as the fill + the steps + the merge."),
SCHEMA("dspark_walk_part", pDs41WalkPart, oDs41WalkPart,
       "dspark_walk_step's step 0 in two parts (lever WSP), the WMMA form (rank 256) only: part 1 stores the products "
       "sum_r pred[anchor][r] * succ[vocab_off + j][r] of every sequence and shard column (the WMMA form's accumulator, f32) in "
       "acc [M, N] (and, keys given, zeros in all its [rows, 4] slots: the walk's fill); part 2 keys logits[s * steps][j] + acc[s][j] and max-es the shard's best into keys[s] (pre-zeroed) as step "
       "0 does. The same keys as dspark_walk_step's step 0 in the WMMA form, bit for bit."),

#elif defined(R4D_DS41_ROWS)

{ "dspark_walk_step_f32", "dspark_walk_step", "dflash",
  "one step of the full-vocabulary DSpark Markov walk on a vocabulary shard: a thread a column, 128 a block, "
  "every sequence in passes of eight (their predecessor rows in LDS), the shard's best key a sequence by a wave "
  "max and one atomicMax a block; form 0 a thread reads its succ row in 16-byte pieces, form 1 the block's rows "
  "come through LDS as whole 128-byte lines (the same fma chain a thread)",
  "rank a multiple of 32 up to 512, vocab_off + N <= n_vocab, succ 16-byte aligned, keys [M, 4] / prev [M, 4 * world] "
  "f32 planes of 16-byte key slots, keys zeroed before the step",
  "f32 logits, bf16 pred / succ (widened exactly), f32 fma in rank order, u64 keys in 16-byte slots of f32 planes, i32 tokens",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41Walk), NOTUNE,
  nullptr, nullptr, r4d_rad_dspark_walk_step, nullptr, nullptr, nullptr,
  r4d_shape_dspark_walk_step },
{ "dspark_walk_step_ag_4rank", "dspark_walk_step_ag", "dflash",
  "lever W1P: the WMMA walk step (dspark_walk_wm_kernel) whose last block, found by a ticket in the first key slot's padding, "
  "runs ar_gather_4rank's one-shot push / handshake / placement for the step's key slots as a one-block launch on the "
  "all-gather's instance -- no all_gather dispatch between two steps",
  "rank 256 and RADIANCE_DS41_WALK_WM=1 at load (the WMMA form; else refused at launch), exactly 4 ranks, all peer-accessible, "
  "step < steps, M <= the instance's slot (numel / 4), keys' slots zeroed before the step (the ticket), gath [M, >= 16] f32 "
  "16-byte rows",
  "the WMMA walk step's keys bit for bit (the same kernel body); the gather moves bytes, never sums: gath = all_gather's",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41WalkAg), NOTUNE,
  r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_dspark_walk_step_ag_4rank, nullptr, nullptr, nullptr,
  r4d_shape_dspark_walk_step_ag },
{ "dspark_walk_step_w8_f32", "dspark_walk_step_w8", "dflash",
  "lever W8S: dspark_walk_step's row with succ's int8 codes + bf16 row scales beside the bf16 succ -- under the W8S switch the "
  "WMMA form reads the codes (dspark_walk_w8_kernel: half the bytes a step), else the bf16 form as the plain op",
  "rank 256, vocab_off + N <= n_vocab, succ / codes 16-byte aligned, codes [n_vocab, 256] i8, scales [n_vocab, 1] bf16, keys [M, 4] / "
  "prev [M, 4 * world] f32 planes of 16-byte key slots, keys zeroed before the step",
  "f32 logits, bf16 pred / succ, i8 codes widened exactly to bf16, bf16 scale widened to f32, WMMA bf16 x bf16 -> f32, u64 keys",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41WalkW8), NOTUNE,
  nullptr, nullptr, r4d_rad_dspark_walk_step, nullptr, nullptr, nullptr,
  r4d_shape_dspark_walk_step_w8 },
{ "dspark_walk_step_ag_w8_4rank", "dspark_walk_step_ag_w8", "dflash",
  "lever W1P on lever W8S: dspark_walk_step_ag_4rank's row with succ's int8 codes + bf16 row scales beside the bf16 succ -- under "
  "the W8S switch the scoring step reads the codes (dspark_walk_w8_kernel with the W1P tail: half the bytes a step), else the "
  "bf16 WMMA step; then the last block gathers the keys on the all-gather's instance",
  "rank 256 and RADIANCE_DS41_WALK_WM=1 at load, exactly 4 ranks, all peer-accessible, step < steps, M <= the instance's slot "
  "(numel / 4), keys' slots zeroed before the step, gath [M, >= 16] f32 16-byte rows, codes [n_vocab, 256] i8 16-byte aligned, "
  "scales [n_vocab, 1] bf16",
  "i8 codes widened exactly to bf16, bf16 scale widened to f32, WMMA bf16 x bf16 -> f32, u64 keys; the gather moves bytes: "
  "gath = all_gather's of the W8S step's keys",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41WalkAg), NOTUNE,
  r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_dspark_walk_step_ag_4rank, nullptr, nullptr, nullptr,
  r4d_shape_dspark_walk_step_ag_w8 },
{ "dspark_walk_run_ag_w8_4rank", "dspark_walk_run_ag_w8", "dflash",
  "lever WRP: the W8S walk's steps as one persistent launch (dspark_walk_run_kernel): G resident blocks score every step's shard "
  "tiles (dspark_walk_w8_kernel's body with lever WLT's pins), an agent-scope grid barrier between two steps, each step's last block "
  "(a ticket in its first key slot's padding) runs W1P's four-rank gather tail; the prologue zeroes the keys, the last step's tail "
  "block writes the merge",
  "rank 256, RADIANCE_DS41_WALK_WM=1 and the W8S switch on, exactly 4 ranks, all peer-accessible, M <= wseqs, M <= the instance's "
  "slot (numel / 4), keys [steps * wseqs, 4] / gath [steps * wseqs, 16] f32 16-byte rows, codes [n_vocab, 256] i8 16-byte aligned, "
  "scales [n_vocab, 1] bf16 or f32; every block of the launch resident at once (G clamped to the occupancy bound)",
  "i8 codes widened exactly to bf16, bf16 scale widened to f32, WMMA bf16 x bf16 -> f32, u64 keys (an order-free max: any grid, the "
  "same keys); the gathers move bytes: keys, gath and tokens = the fill + dspark_walk_step_ag_w8 x steps + the merge's",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41WalkRun), NOTUNE,
  r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_dspark_walk_run_4rank, nullptr, nullptr, nullptr,
  r4d_shape_dspark_walk_run_ag_w8 },
{ "dspark_walk_part_f32", "dspark_walk_part", "dflash",
  "lever WSP: the WMMA walk's step 0 split at its product -- part 1 (anchors' pred rows x the shard's succ rows, 16 WMMAs a "
  "16-column tile, acc stored f32) can run before the head; part 2 (a thread a column, logits + acc keyed, one atomicMax a "
  "block and sequence) after it",
  "rank 256 (the WMMA form), vocab_off + N <= n_vocab, succ / pred 16-byte aligned, acc [M, >= N] f32, keys [M, 4] f32 slots "
  "zeroed before part 2; refused unless RADIANCE_DS41_WALK_WM=1 (the steps' form)",
  "f32 logits / acc, bf16 pred / succ (WMMA bf16 x bf16 -> f32 in the WMMA form's K order), u64 keys in 16-byte slots",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41WalkPart), NOTUNE,
  nullptr, nullptr, r4d_rad_dspark_walk_part, nullptr, nullptr, nullptr,
  r4d_shape_dspark_walk_part },

#endif
