/* r4d_ds41_walk.h -- lever W1, the DSpark Markov walk over the whole vocabulary (op dspark_walk_step): the
 * launch and the shape hook; included by r4d_plugin.h inside its extern "C".
 *
 * Kernel in r4d_ds41_walk.hip, specs and row in r4d_ds41_walk.inc, operands in r4d_ds41_walk_shapes.inc. */
#ifndef R4D_DS41_WALK_H
#define R4D_DS41_WALK_H

/* A key's slot in the keys / prev planes, in f32: the u64 key and 8 bytes of padding, so a row of the gather
 * the plugin issues between steps is one whole 16-byte word (libr4d's all-gather moves whole words a row:
 * r4d_ar_gather_admit.h). deepseek41 declares its planes with the same width (arch/deepseek41/ds41_walk_geom.h). */
#define R4D_DS41_WALK_SLOT 4

int r4d_rad_dspark_walk_step(const RadArgs*, RadStream);
int r4d_shape_dspark_walk_step(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
/* lever WSP (DRAFTER track round 84): step 0 of the WMMA form in two parts */
int r4d_rad_dspark_walk_part(const RadArgs*, RadStream);
int r4d_shape_dspark_walk_part(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
/* lever W1P (DRAFTER track round 127): a scoring step whose last block gathers the keys over four ranks (entry in r4d_ar_entry.hip,
 * which owns the all-gather instance; the kernel's launch r4d_ds41_walk_ag_launch in r4d_ds41_walk.hip) */
int r4d_rad_dspark_walk_step_ag_4rank(const RadArgs*, RadStream);
int r4d_shape_dspark_walk_step_ag(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

#endif
