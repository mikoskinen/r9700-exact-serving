/* tests/r4d_emu: VRAM audit track R (26.11.2026) -- test_ds41dkv (levers DKV-U / -F / -G) with every fold d form it issues
 * (attn_sparse_sink_rope_roundtrip, _unpacked, _gathered) run twice by rr::dual (rr_dual.h): the [tab, rot] plane at the
 * attention's positions, and the plane at the rows with the trailing rope_rows operand (operand 12; 13 behind unpacked /
 * gathered) -- every operand byte equal. */
#include "rr_dual.h"

extern "C" int r4d_rad_ds41_attn_sparse_sink_rope_roundtrip(const RadArgs*, RadStream);
extern "C" int r4d_rad_ds41_attn_sparse_sink_rope_roundtrip_unpacked(const RadArgs*, RadStream);
extern "C" int r4d_rad_ds41_attn_sparse_sink_rope_roundtrip_gathered(const RadArgs*, RadStream);
extern "C" int rrw_ort(const RadArgs* a, RadStream s) {
    return rr::dual(r4d_rad_ds41_attn_sparse_sink_rope_roundtrip, "attn_sparse_sink_rope_roundtrip", a, s, 11, 7, 12);
}
extern "C" int rrw_ort_lu(const RadArgs* a, RadStream s) {
    return rr::dual(r4d_rad_ds41_attn_sparse_sink_rope_roundtrip_unpacked, "attn_sparse_sink_rope_roundtrip_unpacked", a, s, 11,
                    7, 13);
}
extern "C" int rrw_ort_g(const RadArgs* a, RadStream s) {
    return rr::dual(r4d_rad_ds41_attn_sparse_sink_rope_roundtrip_gathered, "attn_sparse_sink_rope_roundtrip_gathered", a, s, 11,
                    7, 13);
}
#define r4d_rad_ds41_attn_sparse_sink_rope_roundtrip_unpacked rrw_ort_lu
#define r4d_rad_ds41_attn_sparse_sink_rope_roundtrip_gathered rrw_ort_g
#define r4d_rad_ds41_attn_sparse_sink_rope_roundtrip rrw_ort
#define main dkv_main
#include "test_ds41dkv.cpp"
#undef main

int main() {
    const int rc = dkv_main();
    rr::report("test_ds41dkv");
    return rc || rr::g_fail ? 1 : 0;
}
