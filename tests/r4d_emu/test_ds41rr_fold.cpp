/* tests/r4d_emu: VRAM audit track R (26.11.2026) -- test_ds41fold (lever K1 folds c and d) with every rope reader it issues
 * run twice by rr::dual (rr_dual.h): as the test issues it (the [tab, rot] plane at the positions) and with the plane at the
 * rows plus rope_table_at_row's rows operand, from the same starting bytes -- every operand byte equal. The test's own checks
 * (fold == chain) run on top, over both rope8 forms of rope_rows_roundtrip (r4d_rope8_pin 0 and 1). */
#include "rr_dual.h"

extern "C" int r4d_rad_rmsnorm_rope_roundtrip(const RadArgs*, RadStream);
extern "C" int r4d_rad_rmsnorm_rope_roundtrip_kv_store(const RadArgs*, RadStream);
extern "C" int r4d_rad_ds41_attn_sparse_sink_rope_roundtrip(const RadArgs*, RadStream);
extern "C" int r4d_rad_rope_rows_roundtrip(const RadArgs*, RadStream);
extern "C" int r4d_rad_ds41_rope_rows(const RadArgs*, RadStream);
extern "C" void r4d_rope8_pin(int v);
/* operands: rmsnorm_rope_roundtrip(_kv_store) x w y cos_sin positions [slot cache]; ORT q .. out(10) cos_sin(11) rope_rows(12);
 * rope_rows_roundtrip / ds41_rope_rows x cos_sin positions */
extern "C" int rrw_norm_rope_rt(const RadArgs* a, RadStream s) {
    return rr::dual(r4d_rad_rmsnorm_rope_roundtrip, "rmsnorm_rope_roundtrip", a, s, 3, 4, -1);
}
extern "C" int rrw_norm_rope_rt_kv(const RadArgs* a, RadStream s) {
    return rr::dual(r4d_rad_rmsnorm_rope_roundtrip_kv_store, "rmsnorm_rope_roundtrip_kv_store", a, s, 3, 4, -1);
}
extern "C" int rrw_ort(const RadArgs* a, RadStream s) {
    return rr::dual(r4d_rad_ds41_attn_sparse_sink_rope_roundtrip, "attn_sparse_sink_rope_roundtrip", a, s, 11, 7, 12);
}
extern "C" int rrw_rope_rt(const RadArgs* a, RadStream s) {
    return rr::dual(r4d_rad_rope_rows_roundtrip, "rope_rows_roundtrip", a, s, 1, 2, -1);
}
extern "C" int rrw_rope_rows(const RadArgs* a, RadStream s) {
    return rr::dual(r4d_rad_ds41_rope_rows, "ds41_rope_rows", a, s, 1, 2, -1);
}
#define r4d_rad_rmsnorm_rope_roundtrip_kv_store rrw_norm_rope_rt_kv
#define r4d_rad_rmsnorm_rope_roundtrip rrw_norm_rope_rt
#define r4d_rad_ds41_attn_sparse_sink_rope_roundtrip rrw_ort
#define r4d_rad_rope_rows_roundtrip rrw_rope_rt
#define r4d_rad_ds41_rope_rows rrw_rope_rows
#define main fold_main
#include "test_ds41fold.cpp"
#undef main

int main() {
    int rc = 0;
    for (int r8 : { 0, 1 }) {
        r4d_rope8_pin(r8);
        std::printf("---- r4d_rope8_pin(%d)\n", r8);
        rc |= fold_main();
    }
    rr::report("test_ds41fold, rope8 0 and 1");
    return rc || rr::g_fail ? 1 : 0;
}
