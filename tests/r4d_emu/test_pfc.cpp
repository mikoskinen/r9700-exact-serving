/* tests/r4d_emu: qwen-amd lever PFC (sched lane, 01.12.2026; libr4d/r4d_pfc.h) on the host:
 *   1. the switch rule hc_pfc(rows): fn4 sched_form bit 1 takes the prefill hc chain's chained forms above kR4dChainWideRows rows,
 *      whatever sched_form's other bits and whatever chain_rows holds (every chain_rows value 0..511 x sched_form 0..255);
 *   2. sched_form changes nothing that reads chain_rows: CRW's rules (r4d_chain_rows_ok / r4d_chain_gather_ok) and A1's / AVR's
 *      in-process rules read the same at every sched_form value.
 * NEGATIVE CONTROL: -DR4D_PFC_RULE_MUT=1 (the rule on chain_rows bit 64, A1's: the collision the SWITCH MAP records) must FAIL.
 *   r4d_emu_pfc */
#include "r4d_pfc.h"
#include <cstdio>

static int g_cases = 0, g_fail = 0;
static void check(bool ok, const char* what, long long a, long long b) {
    ++g_cases;
    if (!ok) { ++g_fail; if (g_fail <= 20) std::printf("  FAIL  %s (%lld, %lld)\n", what, a, b); }
}
static bool avr_rule(int m) { return (m & 128) && !(m & 63); }   /* r4d_attn_paged_gqa8.hip's in-process rule, word for word */
static bool a1_rule(int m) { return (m & 64) && !(m & 63); }     /* A1's (qamd-p4j 0deed415, r4d_attn_paged_gqa8.hip g8_bgp) */

int main() {
    const long long rows_set[] = { 1, 8, 32, 33, 64, 96, 128, 160, 255, 256, 257, 384, 512, 1024, 1839, 2048, 4096, 8192 };
    std::printf("r4d_emu_pfc: lever PFC's switch rule (r4d_pfc.h)%s\n",
#if defined(R4D_PFC_RULE_MUT) && R4D_PFC_RULE_MUT
                " -- CONTROL build (R4D_PFC_RULE_MUT=1)"
#else
                ""
#endif
    );
    for (int cr = 0; cr <= kChainRowsMax; ++cr)
        for (int sf = 0; sf <= kSchedFormMax; ++sf) {
            r4d_chain_rows_mask().store(cr); r4d_sched_form().store(sf);
            for (long long r : rows_set) check(hc_pfc(r) == ((sf & 1) != 0 && r > kR4dChainWideRows), "hc_pfc(rows) at chain_rows / sched_form", cr * 1000 + sf, r);
        }
    for (int cr = 0; cr <= kChainRowsMax; ++cr) {
        r4d_chain_rows_mask().store(cr);
        for (long long r = 1; r <= 600; r += (r < 300 ? 1 : 7)) {
            for (int fam : { 0, (int)kChainFamAr, (int)kChainFamMoe, (int)kChainFamQkn, (int)kChainFamHcWrite, (int)kChainFamHcRead }) {
                r4d_sched_form().store(255); const bool a = r4d_chain_rows_ok(r, fam);
                r4d_sched_form().store(0);   const bool b = r4d_chain_rows_ok(r, fam);
                check(a == b, "r4d_chain_rows_ok with sched_form 255 / 0", cr, r);
            }
            r4d_sched_form().store(255); const bool ga = r4d_chain_gather_ok(r);
            r4d_sched_form().store(0);   const bool gb = r4d_chain_gather_ok(r);
            check(ga == gb, "r4d_chain_gather_ok with sched_form 255 / 0", cr, r);
        }
        r4d_sched_form().store(1);
        check(avr_rule(r4d_chain_rows_mask().load()) == avr_rule(cr) && a1_rule(r4d_chain_rows_mask().load()) == a1_rule(cr), "A1 / AVR rules beside sched_form 1", cr, 0);
    }
    std::printf("r4d_emu_pfc: %d cases, %d FAIL\n", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
