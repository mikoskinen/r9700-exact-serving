/* tests/r4d_emu: VRAM audit track R (26.11.2026) -- test_ds41kvwin (lever KVWIN: the packed fp8 window key) with its rope
 * readers (rmsnorm_rope_roundtrip, the _kv_store fold into the packed window, the fold d attention over it) run twice by
 * rr::dual (rr_dual.h) -- every operand byte equal. */
#include "rr_dual.h"

extern "C" int r4d_rad_rmsnorm_rope_roundtrip(const RadArgs*, RadStream);
extern "C" int r4d_rad_rmsnorm_rope_roundtrip_kv_store(const RadArgs*, RadStream);
extern "C" int r4d_rad_ds41_attn_sparse_sink_rope_roundtrip(const RadArgs*, RadStream);
extern "C" int rrw_norm_rope_rt(const RadArgs* a, RadStream s) {
    return rr::dual(r4d_rad_rmsnorm_rope_roundtrip, "rmsnorm_rope_roundtrip", a, s, 3, 4, -1);
}
extern "C" int rrw_norm_rope_rt_kv(const RadArgs* a, RadStream s) {
    return rr::dual(r4d_rad_rmsnorm_rope_roundtrip_kv_store, "rmsnorm_rope_roundtrip_kv_store", a, s, 3, 4, -1);
}
extern "C" int rrw_ort(const RadArgs* a, RadStream s) {
    return rr::dual(r4d_rad_ds41_attn_sparse_sink_rope_roundtrip, "attn_sparse_sink_rope_roundtrip", a, s, 11, 7, 12);
}
#define r4d_rad_rmsnorm_rope_roundtrip_kv_store rrw_norm_rope_rt_kv
#define r4d_rad_rmsnorm_rope_roundtrip rrw_norm_rope_rt
#define r4d_rad_ds41_attn_sparse_sink_rope_roundtrip rrw_ort
#define main kvwin_main
#include "test_ds41kvwin.cpp"
#undef main

int main() {
    const int rc = kvwin_main();
    rr::report("test_ds41kvwin");
    return rc || rr::g_fail ? 1 : 0;
}
