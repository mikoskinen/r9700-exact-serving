/* tests/pp_switch_test.cpp -- the two-node pipeline's runtime switches (tp8 S4, review F2 / F3;
 * core/runtime/fn4_switch.h): what the leader ships, what the follower takes, and how a request for a
 * lever only the other node declares is judged.
 *
 *   follow     the follower requests only the switches that act on its own passes or placement, each
 *              once per leader request; a value it refuses (a lever it does not declare) is skipped
 *              and named, never a failure -- the published switch file's 49 non-zero values included,
 *              in a drafter-less node's registration state (the review's pp_fn4_follower_test scenario)
 *   requests   apply_pending counts every request with its value as asked
 *   peer       on the leader, a plugin switch it refuses is taken when the follower takes it (the
 *              leader holds no Engram layer: ds41_e2 is the follower's); both refusing is a refusal
 *              naming both; a core switch is never asked about
 * The process loads no plugin, so every plugin switch is "no loaded plugin serves it" here. */
#include "rad_test.h"

#include "runtime/fn4_switch.h"
#include "device/aql.h"
#include "mem/prefix.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace rad;

/* The published DeepSeek switches.json's non-zero values (hero2/raw/ds-h210/run-used/deepseek, the 49
 * the review counted; ds41_psk / ds41_bi as s4-run.sh sets them, 0). */
const std::map<std::string, int>& published() {
    static const std::map<std::string, int> m = {
        { "gg_gemv", 2 }, { "aql_acq", 2 }, { "ds41_kvfold", 1 }, { "ds41_ofold", 1 }, { "ds41_onefill", 1 },
        { "draft_adaptive", 1 }, { "draft_depth0", 3 }, { "draft_hybrid_match", 8 }, { "drafter_mx", 1 },
        { "gg_pf", 2 }, { "f32_pf", 25 }, { "dspark_walk", 1 }, { "ds41_argather", 48 }, { "idx_split", 1 },
        { "ds41_qnfold", 1 }, { "ds41_swfold", 1 }, { "draft_ctxskip", 1 }, { "dspark_conf", 1 },
        { "dspark_conf_rows", 1 }, { "draft_lend", 1 }, { "draft_probe_backoff", 3 }, { "draft_hybrid", 1 },
        { "draft_occ_k", 32 }, { "ds41_psk_k", 8 }, { "draft_occ", 13 }, { "sched_bi_chunk", 3 },
        { "sched_noa", 2 }, { "dspark_pfctx", 1 }, { "ds41_engdd", 1 }, { "mhc_fuse", 1 },
        { "sched_row_cap", 48 }, { "ds41_gq", 3 }, { "ds41_e2", 1 }, { "sched_cb_hold_k", 2 },
        { "exl3_x3d", 2 }, { "ar_xpush", 1 }, { "gg_gemv_m16", 1 }, { "place_swap_lent", 1 },
        { "heat_min_gain_x100", 75 }, { "heat_hyst_x100", 125 }, { "ds41_rfuse", 2 }, { "route_copy_ov", 1 },
        { "ds41_wmk", 2 }, { "ds41_moe1", 1 }, { "sched_tail_grid", 512 }, { "draft_dcap", 3 },
        { "exl3_dng", 2 }, { "ds41_f32dec", 1 }, { "exl3_xr", 3 },
    };
    return m;
}

bool scheduler_or_drafter(const std::string& n) {
    return n.rfind("draft_", 0) == 0 || n.rfind("dspark_conf", 0) == 0 || n.rfind("sched_", 0) == 0 ||
           n == "arena_d0" || n == "ds41_psk_k" || n == "stage_short" || n == "stage_pick" ||
           n == "stage_full_min" || n == "stage_full_pick" || n == "dspark_alt";
}

TEST(the_follower_takes_only_its_own_switches_and_never_fails_on_a_refusal) {
    /* A drafter-less node, as a follower registers itself (scheduler.cpp, engine_draft.cpp). */
    fn4::draft_register(false, false);
    fn4::hybrid_register(false);
    fn4::dspark_register(false, false, 0, 0);
    /* The leader's request record: one request each of the published values. */
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    for (const auto& [n, v] : published()) {
        const int i = fn4::switch_index(n);
        REQUIRE(i >= 0);
        count[(size_t)i] = 1;
        value[(size_t)i] = v;
    }
    std::vector<std::string> skipped;
    const int asked = fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped);
    /* Every request is marked taken, whether or not this node acts on it. */
    for (int i = 0; i < fn4::kSwitches; ++i) CHECK_EQ(taken[(size_t)i], count[(size_t)i]);
    /* No scheduler or drafter switch is requested on the follower -- in particular none of the review's
     * refused draft_hybrid / dspark_conf / dspark_conf_rows -- and none is even named as skipped. */
    for (const std::string& s : skipped) {
        const std::string n = s.substr(0, s.find('='));
        if (scheduler_or_drafter(n)) fprintf(stderr, "    asked for a leader-only switch: %s\n", s.c_str());
        CHECK(!scheduler_or_drafter(n));
    }
    int follower_kind = 0;
    for (const auto& [n, v] : published()) follower_kind += fn4::follower_switch(fn4::switch_index(n)) ? 1 : 0;
    fprintf(stderr, "    %zu published values: %d act on a follower's passes / placement; %d requested, %zu skipped "
            "(no plugin in this process; placement unregistered)\n", published().size(), follower_kind, asked,
            skipped.size());
    CHECK_EQ(asked + (int)skipped.size(), follower_kind);
    CHECK(fn4::follower_switch(fn4::switch_index("ds41_e2")));
    CHECK(fn4::follower_switch(fn4::switch_index("aql_acq")));
    CHECK(!fn4::follower_switch(fn4::switch_index("draft_hybrid")));
    CHECK(!fn4::follower_switch(fn4::switch_index("dspark_conf")));
    CHECK(!fn4::follower_switch(fn4::switch_index("sched_noa")));
    /* aql_acq is the core's and acts on every pass: requested and applied. */
    int sw[fn4::kSwitches];
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::value(fn4::kAqlAcq), 2);
    /* The same record again: nothing new is requested. */
    skipped.clear();
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK(skipped.empty());
    /* A second request of the same switch (the count advances) is taken again. */
    const int acq = fn4::kAqlAcq;
    count[(size_t)acq] = 2;
    value[(size_t)acq] = 1;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::value(acq), 1);
    /* tp8 loop U1: aql_hdp (the HDP flush in front of every doorbell) is the core's on both nodes: the leader's request is
     * taken and applied here, and its undo too. */
    const int hdp = fn4::kAqlHdp;
    CHECK(fn4::follower_switch(hdp));
    CHECK_EQ(fn4::aql_hdp(), 0);
    count[(size_t)hdp] = 1;
    value[(size_t)hdp] = 1;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::value(hdp), 1);
    CHECK_EQ(fn4::aql_hdp(), 1);
    count[(size_t)hdp] = 2;
    value[(size_t)hdp] = 0;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(4, sw);
    CHECK_EQ(fn4::aql_hdp(), 0);
}

TEST(apply_pending_records_each_request_as_asked) {
    std::vector<uint32_t> n0(fn4::kSwitches), n1(fn4::kSwitches);
    std::vector<int32_t> v0(fn4::kSwitches), v1(fn4::kSwitches);
    fn4::requests(n0.data(), v0.data());
    std::string why;
    CHECK(fn4::request("aql_acq", 2, &why));
    CHECK(fn4::request("route_copy_ov", 1, &why));
    int sw[fn4::kSwitches];
    (void)fn4::apply_pending(3, sw);
    fn4::requests(n1.data(), v1.data());
    CHECK_EQ(n1[(size_t)fn4::kAqlAcq], n0[(size_t)fn4::kAqlAcq] + 1);
    CHECK_EQ(v1[(size_t)fn4::kAqlAcq], 2);
    CHECK_EQ(n1[(size_t)fn4::kRouteCopyOv], n0[(size_t)fn4::kRouteCopyOv] + 1);
    for (int i = 0; i < fn4::kSwitches; ++i)
        if (i != fn4::kAqlAcq && i != fn4::kRouteCopyOv) CHECK_EQ(n1[(size_t)i], n0[(size_t)i]);
    /* A plugin switch nothing here serves is refused before it is queued: not counted. */
    CHECK(!fn4::request("ds41_e2", 1, &why));
    fn4::requests(n0.data(), v0.data());
    CHECK_EQ(n0[(size_t)fn4::kDs41E2], n1[(size_t)fn4::kDs41E2]);
}

TEST(the_leader_takes_a_plugin_switch_the_follower_serves_and_refuses_one_neither_takes) {
    int asks = 0;
    std::string last;
    fn4::set_peer_check([&](const std::string& n, int v, std::string* why) {
        ++asks;
        last = n + "=" + std::to_string(v);
        if (n == "ds41_e2" && v == 1) return 1;          /* the follower holds the Engram layers */
        *why = n + "=" + std::to_string(v) + " refused: the plugin that serves it does not know that value";
        return -1;
    });
    std::string why;
    /* This node (no plugin) refuses ds41_e2; the follower takes it: the pipeline does. */
    CHECK(fn4::check("ds41_e2", 1, &why));
    CHECK_EQ(asks, 1);
    CHECK(last == "ds41_e2=1");
    /* Neither takes it: refused, both reasons named. */
    CHECK(!fn4::check("gg_gemv", 7, &why));
    CHECK(why.find("no loaded plugin serves it") != std::string::npos);
    CHECK(why.find("the pipeline's other node refuses it too") != std::string::npos);
    CHECK_EQ(asks, 2);
    /* A core switch is the leader's own verdict: no ask. */
    CHECK(fn4::check("aql_acq", 1, &why));
    CHECK(!fn4::check("aql_acq", 9, &why));
    CHECK_EQ(asks, 2);
    /* A follower that does not answer (the link down, a timeout): refused, saying so. */
    fn4::set_peer_check([&](const std::string&, int, std::string* why) { *why = "no answer"; return 0; });
    CHECK(!fn4::check("ds41_e2", 1, &why));
    CHECK(why.find("did not answer") != std::string::npos);
    /* Requested through the pipeline: queued and counted on the leader, whose plugin then refuses
     * it at apply (named in its log); the follower takes it from the request record. */
    fn4::set_peer_check([&](const std::string&, int, std::string*) { return 1; });
    std::vector<uint32_t> n0(fn4::kSwitches), n1(fn4::kSwitches);
    std::vector<int32_t> v0(fn4::kSwitches), v1(fn4::kSwitches);
    fn4::requests(n0.data(), v0.data());
    CHECK(fn4::request("ds41_e2", 1, &why));
    int sw[fn4::kSwitches];
    (void)fn4::apply_pending(4, sw);
    fn4::requests(n1.data(), v1.data());
    CHECK_EQ(n1[(size_t)fn4::kDs41E2], n0[(size_t)fn4::kDs41E2] + 1);
    CHECK_EQ(v1[(size_t)fn4::kDs41E2], 1);
    /* The leader reports the follower's values (GET's "peer"), only the follower's own switches. */
    std::vector<int32_t> fol(fn4::kSwitches, 0);
    fol[(size_t)fn4::kDs41E2] = 1;
    fol[(size_t)fn4::kDraftOcc] = 0;
    fn4::note_peer(fol.data(), fn4::kSwitches);
    const std::string js = fn4::state_json();
    const size_t at = js.find("\"peer\": {\"role\": \"follower\", \"switches\": {");
    CHECK(at != std::string::npos);
    const std::string peer = at == std::string::npos ? "" : js.substr(at, js.find('}', at) - at);
    CHECK(peer.find("\"ds41_e2\": 1") != std::string::npos);
    CHECK(peer.find("draft_occ") == std::string::npos);
    fn4::set_peer_check(nullptr);
    /* One machine again (no peer): the plugin switch is this node's verdict alone. */
    CHECK(!fn4::check("ds41_e2", 1, &why));
}

/* tp8 loop P25s: the SP route's in-process switches (ds41_sphc, ds41_sphc_attn, ds41_sphc_seg) are deepseek41's -- plugin
 * switches that act on a follower's passes (the follower takes them from the leader's record), appended after
 * draft_short_blk (DECODE's D23, which took 82 first); with no plugin here serving them a request is refused and nothing is queued, and GET reports -1 (none
 * serves them); the follower's record of them is taken (marked) and named as skipped, never a failure. */
TEST(the_sp_route_switches_are_deepseek41s_and_a_followers) {
    CHECK_EQ(fn4::switch_index("ds41_sphc"), (int)fn4::kDs41Sphc);
    CHECK_EQ(fn4::switch_index("ds41_sphc_attn"), (int)fn4::kDs41SphcAttn);
    CHECK_EQ(fn4::switch_index("ds41_sphc_seg"), (int)fn4::kDs41SphcSeg);
    CHECK_EQ((int)fn4::kDs41Sphc, (int)fn4::kDs41AttnDec + 1);   /* after DECODE's D23 draft_short_blk (82), D24 ds41_prefetch (83) and D26 ds41_attn_dec (84) since the 19.11. merges */
    CHECK_EQ((int)fn4::kPpBgRoom, (int)fn4::kDs41SphcSeg + 1);   /* tp8 loop P23s after them: the leader's own */
    CHECK_EQ(fn4::switch_index("pp_bg_room"), (int)fn4::kPpBgRoom);
    CHECK_EQ(fn4::switch_index("pp_bg_join_ms"), (int)fn4::kPpBgJoinMs);
    CHECK(!fn4::follower_switch(fn4::kPpBgRoom));
    CHECK(!fn4::follower_switch(fn4::kPpBgJoinMs));
    {
        std::string e;
        CHECK(!fn4::check("pp_bg_room", 100, &e));      /* 0 or 256 .. 65536 */
        CHECK(fn4::check("pp_bg_room", 2600, &e));
        CHECK(!fn4::check("pp_bg_join_ms", 60001, &e));
    }
    for (const int i : { (int)fn4::kDs41Sphc, (int)fn4::kDs41SphcAttn, (int)fn4::kDs41SphcSeg }) {
        CHECK(fn4::follower_switch(i));
        CHECK_EQ(fn4::value(i), -1);
    }
    std::vector<uint32_t> n0(fn4::kSwitches), n1(fn4::kSwitches);
    std::vector<int32_t> v0(fn4::kSwitches), v1(fn4::kSwitches);
    fn4::requests(n0.data(), v0.data());
    std::string why;
    CHECK(!fn4::request("ds41_sphc", 2048, &why));
    CHECK(!fn4::request("ds41_sphc_seg", 0, &why));
    fn4::requests(n1.data(), v1.data());
    CHECK_EQ(n1[(size_t)fn4::kDs41Sphc], n0[(size_t)fn4::kDs41Sphc]);
    CHECK_EQ(n1[(size_t)fn4::kDs41SphcSeg], n0[(size_t)fn4::kDs41SphcSeg]);
    CHECK(fn4::state_json().find("\"ds41_sphc\": -1, \"ds41_sphc_attn\": -1, \"ds41_sphc_seg\": -1") != std::string::npos);
    /* the follower's side: the leader's record asks ds41_sphc_seg 0 -- taken (marked), skipped here (no plugin) */
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)fn4::kDs41SphcSeg] = 1;
    std::vector<std::string> skipped;
    (void)fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped);
    CHECK_EQ(taken[(size_t)fn4::kDs41SphcSeg], 1u);
    bool named = false;
    for (const std::string& s : skipped) named = named || s.rfind("ds41_sphc_seg", 0) == 0;
    CHECK(named);
}

/* tp8 loop P30t: ds41_twin is switch 90, right after pp_bg_join_ms, deepseek41's (a plugin switch the follower takes with the
 * leader's, not the scheduler's); with no plugin serving it a request is refused at the step release and nothing is queued,
 * and GET reports -1; the follower's record of it is taken and named as skipped. */
TEST(ds41_twin_is_a_follower_plugin_switch_after_pp_bg_join_ms) {
    const int i = fn4::switch_index("ds41_twin");
    REQUIRE(i == (int)fn4::kDs41Twin);
    CHECK_EQ(i, (int)fn4::kPpBgJoinMs + 1);
    CHECK_EQ(i, 90);
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    CHECK(std::string(fn4::switch_name(i)) == "ds41_twin");
    CHECK_EQ(fn4::value(i), -1);
    std::vector<uint32_t> n0(fn4::kSwitches), n1(fn4::kSwitches);
    std::vector<int32_t> v0(fn4::kSwitches), v1(fn4::kSwitches);
    fn4::requests(n0.data(), v0.data());
    std::string why;
    CHECK(!fn4::request("ds41_twin", 0, &why));
    fn4::requests(n1.data(), v1.data());
    CHECK_EQ(n1[(size_t)i], n0[(size_t)i]);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    std::vector<std::string> skipped;
    (void)fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped);
    CHECK_EQ(taken[(size_t)i], 1u);
    bool named = false;
    for (const std::string& s : skipped) named = named || s.rfind("ds41_twin", 0) == 0;
    CHECK(named);
}

/* qfn-on-ds (Qwen loop round 1, 20.11.2026): the core's range check for the Qwen line's plugin switches takes what the
 * merged libr4d / qwen4exp serve -- hc_readv 0..524287 (bits 11-12: lever B3R; bit 13: lever HWC, loop round 19; bit 14: PF probe HCF,
 * round 28 -- the core held 16383 until round 29, so R58b's POST 24939 was refused; bits 15 / 16: levers HCX / B3X, round 34; bit 17: lever SSB, round 35; bit 18: lever PLF, round 100), att_bi 0..7 (6: loop
 * round 3; 7: lever DSP, round 63), bi_seg 0..3, sp_route 0..8388607 (bits 1024 / 2048: lever MSP, loop round 20; 4096: lever GPF, round 22; 8192: lever HCP,
 * round 23; 16384: PF probe QSP, round 27; 32768: lever QRS, round 29; 65536 / 131072 / 262144 / 524288: PF probe CGB, round 90; 1048576: lever PSPU, round 94; 2097152: lever QCG, round 96; 4194304: lever QCM, round 99; 8388608: qwen-amd lane L2 lever AG8E arm G, 03.12.2026; 16777216: lane L2 lever DCF, 03.12.2026), ar_laneblocks_s 0..24 / ar_lanethreads_s 0..1024 (lever LSK, round 27), resume_cold
 * 0..3 (2 / 3: lever TIP's resume points, rounds 21 / 22), rg_tail 0..4095 (rows + 256 x lever RGU's form, round 36), f8_pp 0..1
 * (lever F8P, round 37), hc_x_lb 0..3 / hc_b3x_e 0..1 (levers XLB / B3E, round 38), hc_b3x_p 0..4096 (lever B3P, round 39), hc_b3x_d 0..1 (lever B3D, round 40), gdn_epd 0..12 (levers EPD / QKS / GRP, round 41; QSC, round 47; ZXL 8 / 12, round 48), hc_rf 0..4096 (lever HRF, round 44), mtp_dec 0..31 (levers MTD / MTE, round 45; W2K, round 47; W2N, round 49) -- and
 * refuses one past each, naming the range; a refused value is never queued. */
TEST(qwen_switch_ranges_take_b3r_and_the_round_3_bi_forms) {
    std::vector<uint32_t> n0(fn4::kSwitches), n1(fn4::kSwitches);
    std::vector<int32_t> v0(fn4::kSwitches), v1(fn4::kSwitches);
    std::string why;
    struct R { const char* name; int hi; };
    for (const R& r : { R{ "hc_readv", 524287 }, R{ "att_bi", 7 }, R{ "bi_seg", 3 }, R{ "sp_route", 33554431 }, R{ "resume_cold", 3 },
                      R{ "ar_laneblocks_s", 24 }, R{ "ar_lanethreads_s", 1024 }, R{ "rg_tail", 4095 },
                      R{ "f8_pp", 1 }, R{ "hc_x_lb", 3 }, R{ "hc_b3x_e", 1 }, R{ "hc_b3x_p", 4096 }, R{ "hc_b3x_d", 1 }, R{ "gdn_epd", 12 }, R{ "hc_rf", 4096 }, R{ "mtp_dec", 31 },
                      /* Qwen loop round 71 (FINDINGS TEST note 03:05): libr4d's kv_resolve forms (KVM 2 / KVW 3 / KVE 4, CRF 2) were refused by
                       * POST at 0..1; lever QRD's bit 4; PFH / MXA's 15 */
                      R{ "kvs_flat", 4 }, R{ "kvs_fix", 2 }, R{ "qsa_split", 1023 /* qwen4-bkshe: bit 64 lever BKSH's wide shard select, bits 128 / 256 / 512 reserved; qwen4-qnp: bit 8 lever QNP; qwen4-qsr: bit 16 lever QSR; qwen4-bksh: bit 32 lever BKSH */ }, R{ "pf_hide", 255 },
                      /* Qwen loop round 101: moe_sdf + 2 lever SXL, + 4 lever SAF (the shared arm on lane 1 / first) */
                      R{ "moe_sdf", 7 },   /* round 93: + OMS bit 16; round 94: + GTO bit 32; round 97: + DECODE probe DLA bits 64 / 128 */
                      /* Qwen loop round 74 lever DLT: D2 x 100 + N2, at most 9 x 100 + 64 (the form inside is sched_test's) */
                      R{ "draft_dcap2", 964 },
                      /* Qwen loop round 88 (FINDINGS DEV DEFECT 00:58): lever MX2's sp_serial 3 / 4 were refused by POST at 0..2 since round 85
                       * (the plugin took 0..4, the core did not: q6mx2's arms all read back 1); lever HPR's hc_plane 0..4 */
                      R{ "sp_serial", 4 }, R{ "hc_plane", 4 },
                      /* Qwen loop round 102: lever ATC = chain_rows bit 256 (the gated decode attention + its combine chained) */
                      R{ "chain_rows", 511 },
                      /* qwen-amd lanes (01.12.2026, SWITCH MAP in qwen-port/QWEN-LANES-BRIEF-1201.md): the qwen-mem lane's mem_form, the
                       * sched lane's sched_form (bit 1 lever PFC) */
                      R{ "mem_form", 255 }, R{ "sched_form", 255 },
                      /* the decode lane's dec_form (bit 1 lever MXC; 01.12.2026) */
                      R{ "dec_form", 255 },
                      /* the CORUN-STRUCT lane's struct_form (bit 1 lever PR, 2 lever TBO; 01.12.2026) */
                      R{ "struct_form", 255 },
                      /* qwen4-mtph (05.12.2026): mtp_flat 0..127 -- bit 64 = the Qwen plugin's lever MTPH (a drafting MTP history pass
                       * scores and selects one row a sequence); 0..63 until qwen4-mtph-core */
                      R{ "mtp_flat", 127 } }) {
        const int i = fn4::switch_index(r.name);
        REQUIRE(i >= 0);
        fn4::requests(n0.data(), v0.data());
        why.clear();
        CHECK(fn4::request(r.name, r.hi, &why));
        CHECK(why.empty());
        why.clear();
        CHECK(!fn4::request(r.name, r.hi + 1, &why));
        CHECK(why == std::string(r.name) + " takes 0.." + std::to_string(r.hi));
        CHECK(!fn4::request(r.name, -1, &why));
        int sw[fn4::kSwitches];
        (void)fn4::apply_pending(7, sw);
        fn4::requests(n1.data(), v1.data());
        CHECK_EQ(n1[(size_t)i], n0[(size_t)i] + 1);   /* the in-range request only */
        CHECK_EQ(v1[(size_t)i], r.hi);
    }
    /* the published hc_readv (331) with each B3R field value */
    for (int f : { 0, 1, 2, 3 }) CHECK(fn4::request("hc_readv", 331 | (f << 11), &why));
    /* ... and BEST's 363 with lever HWC's bit 13 */
    CHECK(fn4::request("hc_readv", 363 | 8192, &why));
    /* ... and R58b's HCF cell (BEST's 8555 with the probe's bit 14) */
    CHECK(fn4::request("hc_readv", 8555 | 16384, &why));
    /* ... and lever HCX's cell (BEST's 8555 with bit 15) */
    CHECK(fn4::request("hc_readv", 8555 | 32768, &why));
    CHECK(fn4::request("hc_readv", 8555 | 32768 | 65536, &why));
    CHECK(fn4::request("hc_readv", 8555 | 131072, &why));                  /* lever SSB (round 35) */
    CHECK(fn4::request("hc_readv", 8555 | 32768 | 65536 | 131072, &why));
    CHECK(fn4::request("rg_tail", 64 | 256, &why));                          /* lever RGU (round 36) on BEST's RGT 64 */
    CHECK(fn4::request("rg_tail", 64 | 512 | 2048, &why));
    CHECK(fn4::request("rg_tail", 64, &why));
    CHECK(fn4::request("resume_cold", 0, &why));   /* the scheduler's: back to off for the cases after */
    int sw[fn4::kSwitches];
    (void)fn4::apply_pending(8, sw);
}

/* Qwen loop round 64: aql_waitk (lever WAITK in process) is the core's (the AQL backend reads it at every wait), 0..2, its value
 * before any POST = RADIANCE_AQL_WAITK's (unset here: 0), and the backend's mode follows a POST and its undo; 3 and -1 are refused
 * (negative control: a refused value leaves the mode as it was). */
TEST(aql_waitk_is_the_cores_and_the_backends_wait_mode_follows_it) {
    const int i = fn4::switch_index("aql_waitk");
    REQUIRE(i == fn4::kAqlWaitk);
    /* (no plugin is loaded here: a plugin switch's POST would be refused at apply, so the applied values below say it is the core's) */
    CHECK_EQ(fn4::aql_waitk(), 0);
    CHECK_EQ(rad::aql::waitk_mode_now(), 0);
    std::string why;
    int sw[fn4::kSwitches];
    for (int v : { 1, 2, 0 }) {
        why.clear();
        CHECK(fn4::request("aql_waitk", v, &why));
        CHECK(why.empty());
        (void)fn4::apply_pending(20 + v, sw);
        CHECK_EQ(fn4::aql_waitk(), v);
        CHECK_EQ(fn4::value(i), v);
        CHECK_EQ(rad::aql::waitk_mode_now(), v);
    }
    CHECK(fn4::request("aql_waitk", 1, &why));
    (void)fn4::apply_pending(30, sw);
    why.clear();
    CHECK(!fn4::request("aql_waitk", 3, &why));
    CHECK(why == "aql_waitk takes 0..2");
    CHECK(!fn4::request("aql_waitk", -1, &why));
    (void)fn4::apply_pending(31, sw);
    CHECK_EQ(rad::aql::waitk_mode_now(), 1);    /* the refused values changed nothing */
    rad::aql::waitk_set_for_test(0);            /* the test value still wins over the switch */
    CHECK_EQ(rad::aql::waitk_mode_now(), 0);
    rad::aql::waitk_set_for_test(-1);
    CHECK_EQ(rad::aql::waitk_mode_now(), 1);
    CHECK(fn4::request("aql_waitk", 0, &why));
    (void)fn4::apply_pending(32, sw);
    CHECK_EQ(rad::aql::waitk_mode_now(), 0);
}

/* Qwen loop round 65 (lever PCW): pc_walk is the core's (no plugin hook takes it), POST 1 / 0 / 1 reach every PrefixCache at
 * its next insert / lookup (walk_on reads the switch at every call), 2 and -1 are refused and change nothing (negative
 * control), and a cache's test value wins over the switch and hands back. */
TEST(pc_walk_is_the_cores_and_the_prefix_cache_reads_it_at_every_call) {
    const int i = fn4::switch_index("pc_walk");
    REQUIRE(i == fn4::kPcWalk);
    PrefixCache pc;
    CHECK_EQ(fn4::pc_walk(), 0);
    CHECK(!pc.walk_on());
    std::string why;
    int sw[fn4::kSwitches];
    for (int v : { 1, 0, 1 }) {
        why.clear();
        CHECK(fn4::request("pc_walk", v, &why));
        CHECK(why.empty());
        (void)fn4::apply_pending(40 + v, sw);
        CHECK_EQ(fn4::pc_walk(), v);
        CHECK_EQ(fn4::value(i), v);
        CHECK_EQ(pc.walk_on(), v == 1);
    }
    why.clear();
    CHECK(!fn4::request("pc_walk", 2, &why));
    CHECK(why == "pc_walk takes 0..1");
    CHECK(!fn4::request("pc_walk", -1, &why));
    (void)fn4::apply_pending(50, sw);
    CHECK(pc.walk_on());                        /* the refused values changed nothing */
    pc.set_walk_for_test(0);                    /* the test value still wins over the switch */
    CHECK(!pc.walk_on());
    pc.set_walk_for_test(-1);
    CHECK(pc.walk_on());
    CHECK(fn4::request("pc_walk", 0, &why));
    (void)fn4::apply_pending(51, sw);
    CHECK(!pc.walk_on());
}

/* qwen4-pck lever PCK (fn4 pc_keep = the DS line's tp8 loop P82 switch, P + 4 x R): the core's (no plugin hook takes it, the follower
 * never asks for it), the last of the Qwen switches; its start value is RADIANCE_PC_KEEP by the scheduler's parse (unset here: 0);
 * POST 9 / 8 / 1 / 19 / 0 reach every PrefixCache's retention part at its next run (pck_retention reads the switch at every call), 20
 * and -1 are refused and change nothing (negative control), and a cache's test value wins over the switch and hands back. */
TEST(pc_keep_is_the_cores_and_the_prefix_cache_reads_its_retention_part_at_every_run) {
    const int i = fn4::switch_index("pc_keep");
    REQUIRE(i == fn4::kPcKeep);
    CHECK_EQ(i, fn4::kSwitches - 1);
    CHECK(fn4::qwen_switch(i));
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    PrefixCache pc;
    const char* env = std::getenv("RADIANCE_PC_KEEP");
    const int start = env && *env ? std::max(0, std::atoi(env)) : 0;
    CHECK_EQ(fn4::pc_keep(), start > 19 ? 16 : start);
    std::string why;
    int sw[fn4::kSwitches];
    for (int v : { 9, 8, 1, 19, 0 }) {
        why.clear();
        CHECK(fn4::request("pc_keep", v, &why));
        CHECK(why.empty());
        (void)fn4::apply_pending(60 + v, sw);
        CHECK_EQ(fn4::pc_keep(), v);
        CHECK_EQ(fn4::value(i), v);
        CHECK_EQ(pc.pck_retention(), v % 4);
    }
    why.clear();
    CHECK(!fn4::request("pc_keep", 20, &why));
    CHECK(why == "pc_keep takes 0..19");
    CHECK(!fn4::request("pc_keep", -1, &why));
    CHECK(fn4::request("pc_keep", 9, &why));
    (void)fn4::apply_pending(90, sw);
    CHECK_EQ(pc.pck_retention(), 1);            /* the refused values changed nothing; 9 = R 2 + P 1 */
    pc.set_pck_for_test(3);                     /* the test value still wins over the switch */
    CHECK_EQ(pc.pck_retention(), 3);
    pc.set_pck_for_test(-1);
    CHECK_EQ(pc.pck_retention(), 1);
    CHECK(fn4::request("pc_keep", 0, &why));
    (void)fn4::apply_pending(91, sw);
    CHECK_EQ(pc.pck_retention(), 0);
    why.clear();
    CHECK(!fn4::request("no_such_switch", 1, &why));
    CHECK(why.find("sched_lone_span, pc_keep)") != std::string::npos);   /* the refusal names it among the Qwen line's */
}

}  /* namespace */

RAD_TEST_MAIN()
