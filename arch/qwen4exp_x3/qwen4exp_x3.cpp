/* qwen4exp_x3 -- the qwen4exp_fp8 plugin claiming the "exl3" quantisation descriptor.
 *
 * A container rad-convert writes from an EXL3 checkpoint (quantization_config.quant_method exl3: xeon's
 * qwen3.8-flash-next-exl3.rad, its routed experts EXL3 codes, everything else bf16) carries the descriptor
 * "exl3", and the selection key (spec §2.4) is (architecture, descriptor): qwen4exp_fp8 answers "" only, so
 * the engine refused the container ("no architecture plugin claims 'qwen4exp' at quantisation 'exl3'"). The
 * plugin itself already serves that container's formats -- the routed experts through rad_block_moe_fp8.h's
 * EXL3 path (MoeFP8::probe, MoE format 12), bf16 linears through LinearFP8's plain-bf16 form -- so this
 * unit is qwen4exp_fp8.cpp, included whole with its exports off, under a second key. Nothing else differs:
 * declare, step, probe and the pass key are qwen4exp_fp8's. */
#define RAD_ARCH_NO_EXPORTS
#include "../qwen4exp_fp8/qwen4exp_fp8.cpp"
#undef RAD_ARCH_NO_EXPORTS

namespace qwen4exp_x3 {
using qwen4exp_fp8::declare;
using qwen4exp_fp8::probe;
using qwen4exp_fp8::step;
}  // namespace qwen4exp_x3

RAD_ARCH_PROBE(qwen4exp_x3)
RAD_ARCH_PLUGIN(qwen4exp_x3, "qwen4exp", "exl3", "0.1.0",
                "Qwen4-Exp (Qwen3.8-Flash-Next) from an EXL3 checkpoint: qwen4exp_fp8 under the exl3 "
                "descriptor (EXL3 routed experts, bf16 elsewhere)")
/* fn4 runtime switches (the core's runtime/fn4_switch.h, between steps, every rank parked): "exl3_dual" 0 / 1 -- fn4
 * BI-dual (the EXL3 downs take the step's row bands; RADIANCE_FN4_X3DUAL=1 declares); "moe_pair" 0 .. 4 --
 * fn4 P2x / qfn-on-ds P2S (qwen4exp_fp8's step_pipelined); "exl3_mapshare" 0 / 1 --
 * MoeFP8's EXL3 ops with or without the pass's shared routing map (fn4_exl3_map_flag); "exl3_gd" 0 / 1 -- the decode
 * band's fused moe_exl3_gate_up_down in place of the split pair (fn4_exl3_gd_flag; rad_block_moe_fp8.h). Every other
 * name goes through qwen4exp_fp8::fn4_switch_impl, the table qwen4exp_fp8's own export answers from (round 71). */
/* qfn-on-ds: this plugin's switches are the Qwen line's, which the core checks by its own ranges and never asks a plugin
 * about; for every other name (the ds41 line's plugin switches, checked through rad_fn4_accepts) it is not the owner. */
extern "C" int rad_fn4_accepts(const char*, int) { return 0; }
extern "C" int rad_fn4_switch(const char* name, int value) {
    if (!name) return 0;
    if (std::strcmp(name, "exl3_dual") == 0) {   /* fn4 BI-dual (qwen4exp_fp8's step; RADIANCE_FN4_X3DUAL=1 declares) */
        if (value < 0 || value > 1) return -1;
        if (value && !qwen4exp_fp8::g_dual_declared.load(std::memory_order_relaxed)) return -1;
        qwen4exp_fp8::fn4_dual_flag().store(value, std::memory_order_relaxed);
        return 1;
    }
    const bool map = std::strcmp(name, "exl3_mapshare") == 0, gd = std::strcmp(name, "exl3_gd") == 0;
    if (map || gd) {
        if (value < 0 || value > 1) return -1;
        (map ? rad::arch::fn4_exl3_map_flag() : rad::arch::fn4_exl3_gd_flag()).store(value, std::memory_order_relaxed);
        return 1;
    }
    /* Qwen loop round 71 (FINDINGS DEV note 02:44): every other name through qwen4exp_fp8's own table, so this plugin -- the one
     * that serves the EXL3 container -- takes exactly what qwen4exp_fp8 takes (its hand-kept copy here lacked pf_hide / moe_sdf /
     * role_split / vba_forms / gather_inv: POSTed pf_hide and moe_sdf moved only the unserving plugin's flags) */
    return qwen4exp_fp8::fn4_switch_impl(name, value);
}
extern "C" uint64_t rad_arch_pass_key(RadCtx* c, const RadBatch* batch, const int32_t* used_max_h) {
    return qwen4exp_fp8::pass_key(c, batch, used_max_h);
}
/* qfn-on-ds lever TIP (Qwen loop round 21): qwen4exp_fp8's hooks under this key too (RADIANCE_FN4_TIP=1 declares) */
extern "C" int rad_tip_set(int rank, long long row, int (*stage)(void*, int, int, void*), void* u) {
    return qwen4exp_fp8::tip_set(rank, row, stage, u);
}
extern "C" int rad_tip_free(int rank, int* groups, int max) { return qwen4exp_fp8::tip_free(rank, groups, max); }
