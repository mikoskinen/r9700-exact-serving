/* r4d_ds41_wmk.h -- lever WMK (ds41-wmk2): the part-order WMMA form (gg_wk_kernel, r4d_ds41_wmk.hip), called by gg_gemm_run,
 * gemm_nt_ggml_pair and the K1 folds a / e (r4d_ds41_ggml.hip) under fn4 ds41_wmk 1 (<= 48 rows) or the bench pin
 * r4d_gg_wk_pin (every M). Its own unit, so its code object loads only when a part-order launch is first issued:
 * with the switch off nothing of it reaches the card and r4d_ds41_ggml.hip's code object is int16's. */
#ifndef R4D_DS41_WMK_H
#define R4D_DS41_WMK_H

#include <cstdint>
#include "rad_types.h"

/* r4d_gg_wk_run's answer when the form does not take the call: the caller runs its other path. */
constexpr int R4D_WK_DECLINE = -77001;

/* The fold operands r4d_gg_wk_run takes for PRO 1 / 2 (lever WMK's folds). */
struct GgWkFold {
    int pro;   /* 1 fold a, 2 fold e, 3 fold a with lever FPP's prologue (its rows' loads together; the same bytes as 1) */
    const float* g;
    float eps, wadd, mult;
    int nw;
    float limit;
    uint16_t* h;
    long long h_ld;
    int h_al;
};

/* 1 or 2 weights (nm) of one GGUF type (gg_gemm's GG_* code) at one K over the same M rows, y = x . w^T, under launch code
 * `code` (the bench pin's value or lever WMK's kWmkCode; the codes are documented in r4d_ds41_wmk.hip). fo (nm 1 only): a
 * fold's producer in the staging. R4D_WK_DECLINE when the form does not take the call. */
int r4d_gg_wk_run(RadStream s, int code, int ty, bool f32out, int nm, const uint16_t* const* xd, const long long* x_ld,
                  const int* x_al, const uint8_t* const* wd, long long w_ld, void* const* yd, const long long* y_ld,
                  const long long* Nv, long long M, long long K, const GgWkFold* fo);

/* Lever WMK's prefill rows (G3): above the decode band under ds41_wmk 1, the part order on lever GPF's tile form `form` (the one
 * gg_pf would pick for the call; 0 or a form not built with the part fold = 322, the stock geometry). R4D_WK_DECLINE: not a
 * dense GGUF call the forms take (the caller runs today's prefill kernel). */
int r4d_gg_wkpf_run(RadStream s, int ty, bool f32out, const uint16_t* x, long long x_ld, int x_al, const uint8_t* w,
                    long long w_ld, void* y, long long y_ld, long long M, long long N, long long K, int form);

/* Levers Q6IL / Q8IL (DRAFTER track 20.11.2026 round 44): the same calls on a q6_K / q8_0 weight stored tile-interleaved (types
 * "q6_K_il16b" / "q8_0_il16b", tags "r4d_q6k_il16b" / "r4d_q8_0_il16b"; r4d_ds41_ggml.hip Wq6Il2 / Wq8Il; ty = GG_Q6_K or GG_Q8_0): only the IL-B instances read it -- the decode band's G1 / G2 forms under `code`
 * (r4d_gg_wk_run_il; R4D_WK_DECLINE where no IL instance has the geometry) and the prefill form 326 at any M (r4d_gg_wkpf_run_il,
 * N a multiple of 16). Every output: the part order (the native weight's bytes in the same form). */
int r4d_gg_wk_run_il(RadStream s, int code, int ty, bool f32out, int nm, const uint16_t* const* xd, const long long* x_ld, const int* x_al,
                     const uint8_t* const* wd, long long w_ld, void* const* yd, const long long* y_ld, const long long* Nv, long long M,
                     long long K, const GgWkFold* fo);
int r4d_gg_wkpf_run_il(RadStream s, int ty, bool f32out, const uint16_t* x, long long x_ld, int x_al, const uint8_t* w, void* y,
                       long long y_ld, long long M, long long N, long long K);
/* Lever HPF (DRAFTER track 25.11.2026 round 197): the tile-interleaved q6_K HEAD (f32 out) in the IL prefill form `form` = 100 MT + 10 NT +
 * WN / 4 + 4 (folds interleaved; 326 = r4d_gg_wkpf_run_il's form, 226 / 126 / 316 / 216 / 325 / 315 the others built here); under lever CIF
 * the form is 326 (its only CIF instance). Every form computes the part order: the same bytes. */
int r4d_gg_wkpf_run_il_head(RadStream s, int form, const uint16_t* x, long long x_ld, int x_al, const uint8_t* w, void* y, long long y_ld,
                            long long M, long long N, long long K);

/* Lever HSS (DRAFTER track 24.11.2026 round 195): G2's half-slab staging on the tile-interleaved weights (r4d_ds41_wmk.hip); set by
 * fn4 ds41_wmk + 100 x mask (r4d_ds41_ggml.hip; mask: 1 q5_K / q6_K KP 4, 2 KP 1 NM 2, 4 KP 1 NM 3, 8 q8_0), else
 * RADIANCE_DS41_HSS / R4D_WK3_HSS = the mask at load. The same bytes (rule A). */
int r4d_gg_wk3_hss_get();
void r4d_gg_wk3_hss_set(int mask);
/* lever CIF (DRAFTER round 196): q6_K's chain-init-free part order (RULE B), 0 / 1; fn4 ds41_wmk + 10000, or RADIANCE_DS41_CIF=1 at load */
int r4d_gg_wk_cif_get();
void r4d_gg_wk_cif_set(int on);
bool r4d_gg_wk_cif_for(int ty, long long K);   /* the switch on and a q6_K weight of K >= 1024 (fold e's K 768 / 512 keep the stock decode) */

#endif  /* R4D_DS41_WMK_H */
