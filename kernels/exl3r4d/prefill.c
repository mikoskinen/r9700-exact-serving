/* prefill.c -- the launch and scratch hooks of exl3r4d's M > 16 rows (rows.c, the prefill section). Owner: P5.
 * Plain C against the ABI: nothing allocated, nothing synchronised, no environment read (R6) -- one exception, the scratch
 * room at start (lever X3S, pf_scratch_mb: a declare-time size, which no fn4 switch can change).
 *
 * THE FORM IS CHOSEN BY SLOTS PER EXPERT, NOT BY M. A band of M > 16 tokens holds two different workloads: a decode
 * step at C >= 5 with MTP depth 3 (M = 20..64; on the real model T = 200..640 rows over 512 experts, runs of a row
 * or two) and a prefill chunk (runs of tens of rows). The first is the decode band's problem and takes its kernels
 * (P4's exl3r4d_launch: one workgroup an expert's run, MTX 1); the second takes the run-aligned MTX GEMM
 * (exl3r4d_prefill.hip). The crossover is libr4d's, a run length: decode-like while 2 T <= 3 n_expert -- an average
 * of 1.5 routed rows an expert (r4d_moe.hip r4d_moe_decode_band at 1.3.0). Re-measured for these kernels: lab notes in
 * exl3r4d_prefill.hip.
 *
 * WHAT A LAUNCH REFUSES is the decode adapter's list (launch.c, via exl3r4d_fill), plus RAD_E_SCRATCH when the
 * prefill form was not given the scratch its map and rows need, and RAD_E_SHAPE when the prep's rows would not be
 * addressable by the 32-bit lane offsets (T rows, or a chunk's under the scratch cap, x mats x K x 2 bytes >= 4 GiB). */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "exl3r4d_prefill.h"

/* fn4 (10.11.2026, the EXL3 side-launch fold): gate_up's prep digit at run time -- 0 the build's (EXL3R4D_PF_PREP % 4: the
 * map kernel, then the prep by map entry, two launches), 2 the map and the prep by row in ONE launch
 * (exl3r4d_pf_mapprep_kernel, the form down's non-rotated path adopted [38]). Same rows, same map, so the same bytes.
 * Set only through the engine's fn4 switch "exl3_pfprep" (runtime/fn4_switch.h: between steps, every rank parked);
 * no environment read (R6). The scratch cap's chunked form needs digit 1 and keeps it. */
static volatile int g_fn4_pf_prep_gu = 0;
/* ds41 eport (10.11.2026): fn4 DZ at run time, "exl3_dz" 0 / 1 -- fill() puts it in every argument block's dz, read
 * by zero_dead_rows in a build at EXL3R4D_DZ 2 (exl3r4d_common.hip.h); 0 at start = the scan (today). A build at 0 or
 * 1 takes no exl3_dz (rad_fn4_accepts says -1 for 1 / 0 respectively), so a switch never claims a form it lacks. */
#ifndef EXL3R4D_DZ
#define EXL3R4D_DZ 0
#endif
static volatile int g_fn4_dz = EXL3R4D_DZ == 1;
int exl3r4d_fn4_dz(void) { return EXL3R4D_DZ == 2 ? g_fn4_dz : EXL3R4D_DZ == 1; }
/* fn4 BI (11.11.2026, batch invariance), "exl3_bi" 0 / 1: the decode band computes every row as the prefill band does --
 * down's epilogue without EPIC (the plain tile sums; fill() puts it in dz bit 1), gate_up without the small-M split-K 2
 * (EXL3R4D_SK_SMALL_M). 177b: from 3 tokens each band is M-invariant and gate_up's h is the same bits in both; down's y
 * differed (EPIC) and Flash-Next's M 1 (split-K 2). 0 at start = today's forms. */
static volatile int g_fn4_bi = 0;
int exl3r4d_fn4_bi(void) { return g_fn4_bi; }
/* qfn-on-ds lever DRZ (Qwen loop round 13, 21.11.2026), "exl3_drz" 0 / 1: the map form's ZERO entries (the rows no run
 * owns: [0, off[0]) and [off[n_expert], T) -- under expert parallelism the other ranks' dropped slots, ~3/4 of T at EP 4)
 * write nothing instead of zeros. Nobody reads those rows: down's ZERO entries do not read h, and the gather skips a
 * dropped slot (libr4d moe_gather / moe_gather_inv: its inverse stays -1), so every row any reader sees is today's bytes.
 * A protected expert's rows (served by the protected GEMM pair) are written by that pair. 0 at start = today.
 * Qwen loop round 14 (F41: exl3_drz 1 moves answers, so SOMETHING reads those rows): READING values, never a form to keep --
 * 4 / 5 / 6 = today's paths (today's chunk table, every ZERO entry processed) but the map form's ZERO entries write a NaN
 * row (0xffff: NaN as f16 and as bf16) instead of zeros: 4 in gate_up's h and down's y, 5 in h only, 6 in y only; 7 = both
 * with the largest finite value (h f16 65504, y bf16 3.39e38: a reader that takes a max -- fmaxf drops a NaN -- shows there). If no
 * reader exists, every answer is today's (exl3_drz 0's); a reader turns its rows to NaN / overflow. The decode band (fill()'s dz bit 2)
 * and the run form keep their zeros at 4..6.
 * Qwen loop round 15 (R36's cell fas1: exl3_drz 1 still moves short prompts alone with the fence at every size, and the 4..7
 * readings never touched the run form or the decode band, where c768f87's exl3_drz 1 also skips the zeros): READING value 8 =
 * NaN rows (0xffff) in EVERY dead-row write -- the map form's ZERO entries (as 4) AND zero_dead_rows (the prefill run form, every
 * decode-band kernel: fill()'s dz bit 3). 8 = 0's texts -> no reader of any dead row anywhere (then a timing / order cause);
 * NaN or changed texts -> a reader in the run form / decode band (4 was clean in the map form).
 * Qwen loop round 16 (drz8 = 0's texts everywhere, but exl3_drz 1 moves the SAME tokens in three starts under fences 1 / 8 and
 * aql_hdp 0 / 1: deterministic, not timing): READING value 9 = the LARGEST FINITE value in EVERY dead-row write -- the map form's ZERO
 * entries as 7 (h f16 0x7bff, y bf16 0x7f7f) AND zero_dead_rows (0x7bff: f16 65504, bf16 2.6e36; dz bit 4). A reader that takes a
 * max or compares values (fmaxf drops a NaN, a NaN compares false: 8 could not show it) turns texts to garbage here; 9 = 0's texts
 * -> no value-reading reader in any form. */
static volatile int g_fn4_drz = 0;
int exl3r4d_fn4_drz(void) { return g_fn4_drz == 1 || g_fn4_drz == 2; }   /* 2: lever X3S, DRZ 1 + the room's chunks */
#if EXL3R4D_SWK4
/* lever SWK at K = 4 (Qwen loop round 33, QUEUE Q60; the DS line's SWK, ds41-swk), "exl3_swk" 0 / 2 / 4 -- an EXL3R4D_SWK4 build's SW
 * twins of the K = 4 decode kernels (the fused gate_up_down chain and the split M > 16 band's plain gate_up / down): each tile's k-step
 * pair as one 2:4 sparse v_swmmac_f32_16x16x32_f16, 8 tokens a pass, each token's K over two sparse-A rows, the rows' sums added once
 * and moved into the WMMA's D layout (2: ds_bpermute, 4: VALU lane ops -- the same bytes). A token's bytes depend on its own
 * activations and the weights alone; they differ from the WMMA form's by the f32 sum order. 0 at start = the served kernels. */
static volatile int g_fn4_swk = 0;
int exl3r4d_fn4_swk(void) { return g_fn4_swk; }
#endif
int exl3r4d_fn4_drz_nan(void) { return g_fn4_drz == 8; }
int exl3r4d_fn4_drz_max(void) { return g_fn4_drz == 9; }
__attribute__((visibility("default"))) int rad_fn4_accepts(const char* name, int value) {
    if (!name) return 0;
    if (!strcmp(name, "exl3_pfprep")) return value >= 0 && value <= 2 ? 1 : -1;
    if (!strcmp(name, "exl3_dz")) return EXL3R4D_DZ == 2 ? (value == 0 || value == 1 ? 1 : -1) : value == (EXL3R4D_DZ == 1) ? 1 : -1;
    if (!strcmp(name, "exl3_bi")) return value == 0 || value == 1 ? 1 : -1;
    if (!strcmp(name, "exl3_drz")) return value == 0 || value == 1 || value == 2 || (value >= 4 && value <= 9) ? 1 : -1;   /* 2: lever X3S */
#if EXL3R4D_SWK4
    if (!strcmp(name, "exl3_swk")) return value == 0 || value == 2 || value == 4 ? 1 : -1;   /* lever SWK at K = 4 */
#endif
    return 0;
}
__attribute__((visibility("default"))) int rad_fn4_switch(const char* name, int value) {
    const int ok = rad_fn4_accepts(name, value);
    if (ok <= 0) return ok;
    if (!strcmp(name, "exl3_pfprep")) g_fn4_pf_prep_gu = value;
    else if (!strcmp(name, "exl3_bi")) g_fn4_bi = value;
    else if (!strcmp(name, "exl3_drz")) g_fn4_drz = value;
#if EXL3R4D_SWK4
    else if (!strcmp(name, "exl3_swk")) g_fn4_swk = value;
#endif
    else if (EXL3R4D_DZ == 2) g_fn4_dz = value;
    return 1;
}
__attribute__((visibility("default"))) int rad_fn4_value(const char* name, int* applied) {
    if (!name || !applied) return 0;
    if (!strcmp(name, "exl3_pfprep")) { *applied = g_fn4_pf_prep_gu; return 1; }
    if (!strcmp(name, "exl3_dz")) { *applied = exl3r4d_fn4_dz(); return 1; }
    if (!strcmp(name, "exl3_bi")) { *applied = g_fn4_bi; return 1; }
    if (!strcmp(name, "exl3_drz")) { *applied = g_fn4_drz; return 1; }
#if EXL3R4D_SWK4
    if (!strcmp(name, "exl3_swk")) { *applied = g_fn4_swk; return 1; }
#endif
    return 0;
}
#if EXL3R4D_ROUTEDUMP
int exl3r4d_routedump(const void* off, int n, long long rows, void* stream);
#endif

/* The configuration (exl3r4d_prefill.h) as this file uses it. Compile-time, not tunables, until rad-tune can see a
 * WTAB op (P7). */
/* AM 1 and 3 rotate in the GEMM: no prep, no rows in scratch. */
static int rot_am(int am) { return am == 1 || am == 3 || am == 4 || am == 5; }
/* AM 4 / 5 (gate_up's map form, fused: a workgroup an entry across every column) are taken only where they hold:
 * widths of at most 3 column blocks (tp2's 384 / 256: AM 4's registers, AM 5's 24 waves and LDS); elsewhere AM 0. */
static int am_of(const Exl3Geom* g, int run) {
    const int am = run ? EXL3R4D_PF_AM_RUN : EXL3R4D_PF_AM_MAP, a = g->gate_up ? am % 8 : am / 8;
    int wide = 0;
    for (int c = 0; c < g->n_class; ++c) wide |= g->rows[c] > 768;
    if ((a == 4 || a == 5) && (!g->gate_up || run || wide)) return 0;
    return a;
}

/* RUN FORM OR MAP FORM, by slots per expert: the run form (no map: one workgroup an expert's whole run) while
 * RD * T <= RN * n_expert, libr4d's decode band rule (2 T <= 3 n_expert) as the default. */
#ifndef EXL3R4D_PF_RN_GU
#define EXL3R4D_PF_RN_GU 3
#endif
#ifndef EXL3R4D_PF_RN_DN
#define EXL3R4D_PF_RN_DN 0   /* down: the map form at every T -- the run form was measured +8..+14% (lab notes) */
#endif
#ifndef EXL3R4D_PF_RD
#define EXL3R4D_PF_RD 2
#endif
/* R23: gate_up's run form at K = 4 only. At K = 3 its MT 1 K loop compiles dependency-bound (256 instructions, 22
 * s_delay_alu, against the map form's 236 / 1) and runs +33..+37% at M = 17..64, where the map form is at K = 4's time
 * (runs/kperf3); K 2, 5, 6 take the map form likewise (RN_GU_KX). */
#ifndef EXL3R4D_PF_RN_GU_KX
#define EXL3R4D_PF_RN_GU_KX 0
#endif
static int64_t run_rn(int gate_up, int bits) {
    return gate_up ? (bits == 4 ? EXL3R4D_PF_RN_GU : EXL3R4D_PF_RN_GU_KX) : EXL3R4D_PF_RN_DN;
}
static int run_form(const Exl3Geom* g, int64_t T) {
    return EXL3R4D_PF_RD * T <= run_rn(g->gate_up, g->bits) * g->n_expert;
}

/* P4'S DECODE KERNELS AT M > 16 (exl3r4d_launch), an arm: while XD * T <= XN * n_expert. MEASURED SLOWER than the MTX
 * GEMM at every M > 16 (down M=32 -15%, M=64 -20% on the MTX form; gate_up 0..-2%), so XN is 0. */
#ifndef EXL3R4D_PF_XN_GU
#define EXL3R4D_PF_XN_GU 0
#endif
#ifndef EXL3R4D_PF_XN_DN
#define EXL3R4D_PF_XN_DN 0
#endif
#ifndef EXL3R4D_PF_XD
#define EXL3R4D_PF_XD 2
#endif
static int decode_like(int gate_up, int64_t T, int64_t n_expert) {
    return EXL3R4D_PF_XD * T <= (gate_up ? EXL3R4D_PF_XN_GU : EXL3R4D_PF_XN_DN) * n_expert;
}

/* P10-K1, THE STREAMED y: down's map form writes y with whole-row nontemporal stores (exl3r4d_prefill.hip, the YS
 * kernels) when y (T rows x y_cols bf16) is at least YNT_MB MiB; 0: never. Measured, tp2 / tp1, us a layer, the _pf
 * chain gate_up -> down plus the next op (P10-K1 runs/probeC-1, probeD-1): M=256 -6.5 / -14.2, 512 -34.7 / -46.3,
 * 1024 -34.9 / -35.1, 2048 -26.1 / -15.9; below that it does not pay (M=32 / 64 / 128 at tp2: -2.3 / +1.2 / +0.4,
 * single op down M=32 +4.9) and y would leave the L2 its reader (the gather) finds it in. 8: gfx1201's L2 is 8 MiB -- a
 * y larger than that cannot stay there for its reader anyway (M=128: 6.6 MB, M=256: 13 MB at 2560 columns). */
#ifndef EXL3R4D_PF_YNT_MB
#define EXL3R4D_PF_YNT_MB 8
#endif
static int ystream(const Exl3Geom* g, int64_t T, int64_t y_cols, int run, int am) {
    return EXL3R4D_PF_YNT_MB > 0 && !g->gate_up && !run && am == 0 &&
           T * y_cols * 2 >= ((int64_t)EXL3R4D_PF_YNT_MB << 20);
}

static int64_t round256(int64_t b) { return (b + 255) / 256 * 256; }

/* Rows a map entry at most: 16 MTX, twice that with PAIR in gate_up's map form (AM 0). */
static int64_t fm_of(const Exl3Geom* g, int run) {
    return 16 * EXL3R4D_PF_MTX * (EXL3R4D_PF_PAIR && g->gate_up && !run && am_of(g, run) == 0 ? 2 : 1);
}

/* The prep's rows (f16 [T][mats * x_cols]) then the map (a 16-byte header and 16 bytes an entry), then -- chunked --
 * the chunk table (16 bytes a chunk). */
/* v3 EPI 1: with h_rot = 1 down's input arrives rotated (gate_up's epilogue did down's step 1), so down has no prep:
 * its GEMM reads h itself as the prep's rows. */
static int dn_prerot(const Exl3Geom* g) { return !g->gate_up && g->h_rot; }
static int64_t row_bytes(const Exl3Geom* g) { return (g->gate_up ? 2 : 1) * g->x_cols * 2; }
static int64_t map_entries(const Exl3Geom* g, int64_t T) {
    return exl3r4d_pf_map_cap(T, g->n_expert, fm_of(g, run_form(g, T)));
}
/* qfn-on-ds lever X3S (Qwen loop round 104, QUEUE Q202): THE SCRATCH CAP's ROOM AT START + its use IN PROCESS.
 * RADIANCE_FN4_X3SCR_MB=<MiB>, 8..240, is the room gate_up's map form asks at declare (exl3r4d_pf_scratch); unset, empty or
 * out of range = the build's EXL3R4D_PF_SCRATCH_MB (46). A launch chunks by the build's 46 (or the room, if smaller) -- today's
 * launches -- unless the fn4 switch exl3_drz is 2 (= DRZ 1 in the kernels): then by the whole room. So a start with the room
 * alone changes only the scratch asked, and POST exl3_drz 1 / 2 is an in-process A / B. R6's one exception, for a reason: the
 * room sizes the scratch this file asks for at declare, which no fn4 switch can change (those act between steps); the
 * engine's rank threads share one process environment, so every rank reads the same value. Read once.
 * WHY (q5co arm A stamps, card 0, the served 4,096-row piece, work/r104/kclass.py, x3empty.py): under DRZ the chunk table puts
 * the live rows -- [off[0], off[n_expert]), ~1/4 of T = M x top_k at expert parallelism 4 -- in the fewest chunks and leaves
 * the rest of chunk_n = ceil(T / RMAX) EMPTY, each still a prep + GEMM launch with its barrier bit: at 46 MiB the P2S joint
 * pass (T 40,960) runs 9 chunks, 1-6 live, = 584.6 empty launches a piece, 3.56 ms of card 0's path (1.33 ms of kernels +
 * 2.23 ms of barrier gaps) in the experts' phase, where no push runs beside (X3P: the experts sit wholly on the prefill
 * critical path); AgentX text (q5m1s) 342.7 = 2.56 ms a 4,096-row piece. At 120 MiB: 4 chunks (chunk rows 10,240), 1-2 live;
 * a <= 1,228-row MIXED pass (T <= 12,288) not chunked. The SAME BYTES: the map's entries are a function of off[], T, fm and
 * cap (pf_map_build), never of the chunking; a chunk is whole entries (those starting in its rows), each entry's prep rows
 * and GEMM tiles are today's from its chunk's rbase. The room asked: ~the cap + the map; the arena's scratch is the max over
 * the program's ops (121.88 MiB on the served start and on arm B, q5co / q7i167), so a room below that costs no VRAM. */
static int pf_scratch_mb(void) {
    static volatile int v = -1;
    if (v >= 0) return v;
    int x = EXL3R4D_PF_SCRATCH_MB;
    const char* e = getenv("RADIANCE_FN4_X3SCR_MB");
    if (e && *e) {
        char* end = NULL;
        const long n = strtol(e, &end, 10);
        if (end != e && *end == 0 && n >= 8 && n <= 240) x = (int)n;
        else fprintf(stderr, "exl3r4d: lever X3S: RADIANCE_FN4_X3SCR_MB=%s is not 8..240 (MiB): the build's %d MiB\n", e,
                     (int)EXL3R4D_PF_SCRATCH_MB);
    }
    if (__sync_bool_compare_and_swap(&v, -1, x) && x != EXL3R4D_PF_SCRATCH_MB)
        fprintf(stderr, "exl3r4d: lever X3S: gate_up's map form asks %d MiB of scratch room (RADIANCE_FN4_X3SCR_MB; the build's "
                        "%d MiB); exl3_drz 2 chunks by the room, 1 by %d MiB as before\n", x, (int)EXL3R4D_PF_SCRATCH_MB,
                (int)(x < EXL3R4D_PF_SCRATCH_MB ? x : EXL3R4D_PF_SCRATCH_MB));
    return v;
}
/* the cap a launch chunks by (lever X3S): the room under exl3_drz 2, else the build's (never above the room) */
static int pf_launch_mb(void) {
    const int room = pf_scratch_mb();
    if (g_fn4_drz == 2) {
        static volatile int said = 0;
        if (room != EXL3R4D_PF_SCRATCH_MB && __sync_bool_compare_and_swap(&said, 0, 1))
            fprintf(stderr, "exl3r4d: lever X3S engaged: exl3_drz 2, gate_up's map form chunks at %d MiB (the build's %d)\n", room,
                    (int)EXL3R4D_PF_SCRATCH_MB);
        return room;
    }
    return room < EXL3R4D_PF_SCRATCH_MB ? room : EXL3R4D_PF_SCRATCH_MB;
}
/* THE SCRATCH CAP (EXL3R4D_PF_SCRATCH_MB, lever X3S above): gate_up's map form chunked by row when T rows would not fit. A
 * chunk is the entries that START in R consecutive rows; its rows fit R + fm (an entry is at most fm rows), so the scratch
 * holds RMAX + fm rows whatever T is, and a launch takes the fewest chunks of at most RMAX rows, balanced (equal R).
 * `mb` is the cap in MiB: the declare's room (pf_scratch_mb) or a launch's (pf_launch_mb), never more than the room. */
static int64_t chunk_rmax(const Exl3Geom* g, int64_t T, int run, int mb) {   /* 0: not chunked */
    const int64_t fm = fm_of(g, run), cap = (int64_t)mb << 20, rb = row_bytes(g);
    if (mb <= 0 || run || !g->gate_up || rot_am(am_of(g, run)) || T * rb <= cap) return 0;
    const int64_t R = cap / rb - fm;
    return R < fm ? fm : R;
}
static int64_t n_chunks(const Exl3Geom* g, int64_t T, int run, int mb) {
    const int64_t R = chunk_rmax(g, T, run, mb);
    return R ? (T + R - 1) / R : 1;
}
static int64_t chunk_rows(const Exl3Geom* g, int64_t T, int run, int mb) {
    const int64_t n = n_chunks(g, T, run, mb);
    return chunk_rmax(g, T, run, mb) ? (T + n - 1) / n : 0;
}
static int64_t rows_bytes(const Exl3Geom* g, int64_t T, int run, int mb) {
    if (dn_prerot(g) || rot_am(am_of(g, run))) return 0;
    const int64_t R = chunk_rmax(g, T, run, mb);
    return round256((R ? R + fm_of(g, run) : T) * row_bytes(g));
}
static int64_t map_only_bytes(const Exl3Geom* g, int64_t T) { return round256(16 + 16 * map_entries(g, T)); }
static int64_t ctab_bytes(const Exl3Geom* g, int64_t T, int run, int mb) {
    return chunk_rows(g, T, run, mb) ? round256(16 * n_chunks(g, T, run, mb)) : 0;
}
/* EXL3R4D_PF_LPT: gate_up's map form keeps an order array (4 bytes an entry) after the chunk table. */
static int lpt(const Exl3Geom* g, int run) { return EXL3R4D_PF_LPT && g->gate_up && !run; }
static int64_t map_bytes(const Exl3Geom* g, int64_t T, int run, int mb) {
    if (run) return 0;
    return map_only_bytes(g, T) + ctab_bytes(g, T, run, mb) + (lpt(g, run) ? round256(4 * map_entries(g, T)) : 0);
}
static int64_t pf_bytes(const Exl3Geom* g, int64_t T, int mb) {
    const int run = run_form(g, T);
    return rows_bytes(g, T, run, mb) + map_bytes(g, T, run, mb);
}

/* `op`: EXL3_GATE_UP or EXL3_DOWN, or its _mod4 form (v6). */
int exl3r4d_pf_launch(const RadArgs* a, RadStream s, int op) {
    Exl3Geom g;
    Exl3r4dPrefill d;
    Exl3r4dCls hi[2];
    const int gate_up = exl3_op_base(op) != EXL3_DOWN;
    memset(&d, 0, sizeof d);
    int rc = exl3r4d_fill(a, op, &g, &d.g, hi);
    if (rc != RAD_OK) return rc;
    if (d.g.T == 0) return RAD_OK;   /* no rows: nothing to write */
#if EXL3R4D_ROUTEDUMP   /* reading only: the gate_up op's run offsets (exl3r4d.hip) */
    if (gate_up) (void)exl3r4d_routedump(d.g.off, (int)g.n_expert, d.g.T, s);
#endif
#if EXL3R4D_OPSTAMP   /* P10-K5 reading only: the op bracketed by device-clock stamps (exl3r4d_prefill.hip) */
    if (decode_like(gate_up, d.g.T, g.n_expert)) {
        (void)exl3r4d_opstamp((gate_up ? 2 : 3) * 2, d.g.T, s);
        const int lr = exl3r4d_launch(a, s, op);
        (void)exl3r4d_opstamp((gate_up ? 2 : 3) * 2 + 1, d.g.T, s);
        return lr;
    }
#else
    if (decode_like(gate_up, d.g.T, g.n_expert)) return exl3r4d_launch(a, s, op);
#endif
    const int64_t T = d.g.T, xr_pitch = dn_prerot(&g) ? d.g.x_pitch : (gate_up ? 2 : 1) * g.x_cols;
    const int run = run_form(&g, T), am = am_of(&g, run);
    const int mb = pf_launch_mb();   /* lever X3S: the build's cap, or the declared room under exl3_drz 2 */
    /* A rotation in the GEMM would rotate an h_rot input a second time: those arms refuse it by name. */
    if (dn_prerot(&g) && rot_am(am)) return RAD_E_UNSUPPORTED;
    {   /* the A operand's 32-bit lane offsets: T rows, or a chunk's at most (the scratch cap) */
        const int64_t R = chunk_rmax(&g, T, run, mb), xrows = R ? R + fm_of(&g, run) : T;
        if (!rot_am(am) && xrows * xr_pitch * 2 >= ((int64_t)1 << 32)) return RAD_E_SHAPE;
    }
    const int64_t need = rows_bytes(&g, T, run, mb) + map_bytes(&g, T, run, mb);
    if (need > 0 && (!a->scratch || a->scratch_bytes < need)) return RAD_E_SCRATCH;
    if (need > 0 && !rad_ptr_aligned(a->scratch, 16)) return RAD_E_ALIGN;   /* the map's 16-byte entries */
    /* v10 THE SHARED MAP (include/exl3_abi.h; fn4 10.11.2026): the pass's `map` operand, when given, holds the map at
     * EXL3_MAP_ROWS rows an entry -- gate_up writes it (its own map form's map, or a map kernel of its own for down
     * when its form keeps none), down reads it in place of its map kernel (prep 4). Same routing, same T, same
     * entries (pf_map_build is a function of off[], T, fm and cap only), so the same bits. A build whose map entries
     * are not 64 rows (MTX != 4) neither writes nor reads it. */
    const Exl3Positions* at = exl3_positions(op);
    const RadTensor* mt = at->map >= 0 ? rad_arg_in(a, at->map) : NULL;
    uint32_t* smap = NULL;
    const int64_t cap64 = exl3r4d_pf_map_cap(T, g.n_expert, EXL3_MAP_ROWS);
    if (mt && 16 * EXL3R4D_PF_MTX == EXL3_MAP_ROWS && g.n_class != 4) {
        if (rad_dtype_bytes(mt->dtype, rad_tensor_numel(mt)) < (4 + 4 * cap64) * 4) return RAD_E_SHAPE;
        if (!rad_ptr_aligned(mt->data, 16)) return RAD_E_ALIGN;
        smap = (uint32_t*)mt->data;
    }
    char* const mbase = run ? 0 : (char*)a->scratch + rows_bytes(&g, T, run, mb);   /* the scratch map's place */
    d.g.xr = dn_prerot(&g) ? (void*)d.g.x : rot_am(am) ? 0 : a->scratch;
    d.g.xr_pitch = xr_pitch;
    d.g.chunk = 16;
    d.g.sk = 1;
    d.map = (uint32_t*)mbase;
    d.fm = (int32_t)fm_of(&g, run);
    d.cap = run ? 0 : (int32_t)exl3r4d_pf_map_cap(T, g.n_expert, d.fm);
    d.chunk_n = 1;
    d.ystream = ystream(&g, T, d.g.y_cols, run, am);
    /* lever DRZ; DRZ-K (Qwen loop round 18): an op declared with drz_keep 1 runs exl3_drz 1 as 0 (its ZERO entries and the
     * chunk table as today); the reading values 4..9 are not affected. exl3_drz 2 (lever X3S) is DRZ 1 in the kernels. */
    {
        const int dz = g_fn4_drz == 2 ? 1 : g_fn4_drz;
        d.drz = dz == 1 && rad_param_geti(a->p, a->n_p, "drz_keep", 0) ? 0 : dz;
    }
    d.order = lpt(&g, run) && !rot_am(am) && am == 0
                  ? (uint32_t*)(mbase + map_only_bytes(&g, T) + ctab_bytes(&g, T, run, mb)) : 0;
    {
        const int64_t R = chunk_rows(&g, T, run, mb);
        if (R) {   /* the scratch cap: chunks by row; a chunk's entries <= R / fm + 1 whole-or-partial entries of the
                    * runs it cuts, + one partial entry a run (expert or zero range) ending in it -- and <= cap */
            const int64_t fm = d.fm, runs = g.n_expert + 2 < R ? g.n_expert + 2 : R;
            const int64_t gy = R / fm + 1 + runs;
            d.chunk_n = (int32_t)n_chunks(&g, T, run, mb);
            d.chunk_rows = (int32_t)R;
            d.chunk_gy = (int32_t)(gy < d.cap ? gy : d.cap);
            d.ctab = (uint32_t*)(mbase + map_only_bytes(&g, T));
        }
    }
    /* prep 3: none (h_rot's down reads h as it is) */
    int prep = dn_prerot(&g) ? 3 : gate_up ? EXL3R4D_PF_PREP % 4 : EXL3R4D_PF_PREP / 4;
    if (gate_up && !run && g_fn4_pf_prep_gu && d.chunk_n == 1 && !rot_am(am)) prep = g_fn4_pf_prep_gu;   /* fn4 */
    if (smap && gate_up) {   /* v10: the shared map is gate_up's own, or a map kernel of its own writes it for down */
        if (!run && d.fm == EXL3_MAP_ROWS) {
            d.map = smap;
        } else {
            Exl3r4dPrefill m = d;
            m.map = smap, m.fm = EXL3_MAP_ROWS, m.cap = (int32_t)cap64, m.chunk_n = 1, m.chunk_c = 0;
            m.ctab = 0, m.order = 0;
            if ((rc = exl3r4d_launch_pf_map(&m, s)) != RAD_OK) return rc;
        }
    } else if (smap && prep == 3 && !run && d.fm == EXL3_MAP_ROWS && d.chunk_n == 1 && d.cap == cap64) {
        d.map = smap;   /* v10: down reads gate_up's map; no map kernel */
        prep = 4;
    }
#if EXL3R4D_OPSTAMP
    if (g.n_class != 4) {
        (void)exl3r4d_opstamp((gate_up ? 0 : 1) * 2, d.g.T, s);
        const int lr = exl3r4d_launch_prefill(&d, gate_up, g.bits, am, prep, run, s);
        (void)exl3r4d_opstamp((gate_up ? 0 : 1) * 2 + 1, d.g.T, s);
        return lr;
    }
#else
    if (g.n_class != 4) return exl3r4d_launch_prefill(&d, gate_up, g.bits, am, prep, run, s);
#endif
    /* v6: the four-class block -- the same fields after the decode-band block (exl3r4d_prefill_fields.h) */
    Exl3r4dPrefill4 d4;
    if ((rc = exl3r4d_gemm4(&d.g, hi, &d4.g)) != RAD_OK) return rc;
    memcpy(&d4.map, &d.map, sizeof d - offsetof(Exl3r4dPrefill, map));
    return exl3r4d_launch_prefill4(&d4, gate_up, g.bits, am, prep, run, s);
}
_Static_assert(sizeof(Exl3r4dPrefill) - offsetof(Exl3r4dPrefill, map) ==
                   sizeof(Exl3r4dPrefill4) - offsetof(Exl3r4dPrefill4, map),
               "the two prefill blocks share every field after their decode-band blocks");

/* Sized at declare for the band's top (M = its upper bound, T = M * top_k), from the parameters alone: the larger of
 * the two forms' needs, because a launch anywhere in the band may take either -- the decode form below the
 * crossover (P4's hook answers for it), the prefill form above it. Both grow with T, so the top bounds the band. */
int64_t exl3r4d_pf_scratch(const RadArgs* a, int op) {
    Exl3Geom g;
    const int gate_up = exl3_op_base(op) != EXL3_DOWN;
    if (exl3_geom_parse(a->p, a->n_p, op, exl3_geom_two_classes(a->p, a->n_p), &g) != RAD_OK) return 0;
    /* P4's decode kernels only where the XN arm can send a launch to them (XN 0: never). */
    const int64_t T = g.M * g.top_k;
    const int64_t dec = (gate_up ? EXL3R4D_PF_XN_GU : EXL3R4D_PF_XN_DN) ? exl3r4d_scratch(a, op) : 0;
    if (decode_like(gate_up, T, g.n_expert)) return dec;
    /* Every form a launch in the band can take, at its largest T: the run form up to the crossover, the map form
     * above it; both grow with T. */
    int64_t need = pf_bytes(&g, T, pf_scratch_mb());   /* lever X3S: the room any launch may chunk by */
    const int64_t Tr = run_rn(gate_up, g.bits) * g.n_expert / EXL3R4D_PF_RD;   /* the run form's largest T */
    if (Tr < T) {
        const int64_t r = rows_bytes(&g, Tr, 1, pf_scratch_mb());
        need = r > need ? r : need;
    }
    return need > dec ? need : dec;
}
