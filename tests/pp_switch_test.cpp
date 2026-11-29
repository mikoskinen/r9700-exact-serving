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
#include "device/aql.h"   /* tp8 loop W1s: rad::aql::waitk_mode_now */
#include "runtime/stager.h"   /* tp8 loop R107: stage_link_hold */
#include "place/prb_pie.h"     /* tp8 loop D203: lever PLG's bits (plg_k / plg_bound) */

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
        CHECK(fn4::check("pp_bg_room", 4160 + 1048576, &e));       /* tp8 loop D146 (BGC): + 1048576 x K, K 1 .. 8 */
        CHECK(fn4::check("pp_bg_room", 1048576, &e));              /* K 1 on the shared budget */
        CHECK(fn4::check("pp_bg_room", 65536 + 8 * 1048576, &e));
        CHECK(!fn4::check("pp_bg_room", 9 * 1048576, &e));         /* K 9 */
        CHECK(!fn4::check("pp_bg_room", 100 + 1048576, &e));       /* rows 100 */
        CHECK(!fn4::check("pp_bg_room", -1, &e));
        CHECK(fn4::check("pp_bg_room", 4160 + 1048576 + 5 * 16777216, &e));     /* tp8 loop D146b (BGH): + 16777216 x H, H 1 .. 20 */
        CHECK(fn4::check("pp_bg_room", 1048576 + 20 * 16777216, &e));
        CHECK(!fn4::check("pp_bg_room", 4160 + 5 * 16777216, &e));              /* H without K */
        CHECK(!fn4::check("pp_bg_room", 1048576 + 21 * 16777216, &e));          /* H 21 */
        /* tp8 loop D178 (lever BGL): + 536870912 x L, L 1 .. 3 with H >= 1 (the largest value still an int) */
        CHECK(fn4::check("pp_bg_room", 4160 + 2 * 1048576 + 5 * 16777216 + 2 * 536870912, &e));   /* the pairing start's S5BL + L 2 */
        CHECK(fn4::check("pp_bg_room", 4160 + 1048576 + 1 * 16777216 + 1 * 536870912, &e));
        CHECK(fn4::check("pp_bg_room", 65536 + 8 * 1048576 + 20 * 16777216 + 3 * 536870912, &e)); /* every field at its top */
        CHECK(!fn4::check("pp_bg_room", 4160 + 1048576 + 536870912, &e));        /* L without H */
        CHECK(e.find("lever BGL") != std::string::npos);
        CHECK(!fn4::check("pp_bg_room", 536870912, &e));                          /* L alone */
        CHECK(!fn4::check("pp_bg_room", 4160 + 536870912 + 5 * 16777216, &e));   /* L + H without K */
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

/* tp8 loop P47: ds41_csplit is switch 103, right after aql_hdp, deepseek41's (the follower takes it with the leader's: the
 * candidate layer it changes is the follower's); with no plugin serving it the follower's record of it is taken and named as
 * skipped. */
TEST(ds41_csplit_is_a_follower_plugin_switch_after_aql_hdp) {
    const int i = fn4::switch_index("ds41_csplit");
    REQUIRE(i == (int)fn4::kDs41Csplit);
    CHECK_EQ(i, (int)fn4::kAqlHdp + 1);
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 0;
    std::vector<std::string> skipped;
    (void)fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped);
    CHECK_EQ(taken[(size_t)i], 1u);
    bool named = false;
    for (const std::string& s : skipped) named = named || s.rfind("ds41_csplit", 0) == 0;
    CHECK(named);
}

/* tp8 loop D56: sched_lane_room is switch 104, after ds41_csplit, the leader's scheduler's alone: a follower takes the leader's
 * record of it (the count) without asking for it, and nothing is skipped. */
TEST(sched_lane_room_is_the_leaders_alone_after_ds41_csplit) {
    const int i = fn4::switch_index("sched_lane_room");
    REQUIRE(i == (int)fn4::kSchedLaneRoom);
    CHECK_EQ(i, (int)fn4::kDs41Csplit + 1);
    CHECK_EQ(i + 33, (int)fn4::kSwitches);   /* tp8 loop P46: pp_send_ash 105 after it; W1s: aql_waitk 106; W3s: aql_ika 107 */
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
    CHECK_EQ(fn4::sched_lane_room(), 0);
}

/* tp8 loop P46: pp_send_ash is switch 105, after sched_lane_room, BOTH nodes' (each its own send rings): a follower asks for the
 * leader's request; a follower started without RADIANCE_PP_SEND_ASH refuses 1 by name (skipped, never a failure) and keeps 0. */
TEST(pp_send_ash_follows_the_leaders_request_after_sched_lane_room) {
    const int i = fn4::switch_index("pp_send_ash");
    REQUIRE(i == (int)fn4::kPpSendAsh);
    CHECK_EQ(i, (int)fn4::kSchedLaneRoom + 1);
    CHECK_EQ(i + 32, (int)fn4::kSwitches);   /* tp8 loop W1s: aql_waitk 106 after it; W3s: aql_ika 107 */
    CHECK(fn4::follower_switch(i));
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(taken[(size_t)i], 1u);
    REQUIRE_EQ(skipped.size(), (size_t)1);
    CHECK(skipped[0].find("pp_send_ash=1") != std::string::npos);
    CHECK(skipped[0].find("RADIANCE_PP_SEND_ASH=N") != std::string::npos);
    CHECK_EQ(fn4::pp_send_ash(), 0);
}

/* tp8 loop W1s: aql_waitk is switch 106, after pp_send_ash, BOTH nodes' (each node's own AQL waits): a follower takes the leader's
 * request and applies it (nothing is allocated, so 1 needs no env), and its undo too; nothing is skipped. The mode the AQL backend's
 * next wait runs at (rad::aql::waitk_mode_now) follows the switch; a test value (waitk_set_for_test) wins over it. */
TEST(aql_waitk_follows_the_leaders_request_after_pp_send_ash) {
    const int i = fn4::switch_index("aql_waitk");
    REQUIRE(i == (int)fn4::kAqlWaitk);
    CHECK_EQ(i, (int)fn4::kPpSendAsh + 1);
    CHECK_EQ(i + 31, (int)fn4::kSwitches);   /* tp8 loop W3s: aql_ika 107 after it */
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    CHECK_EQ(fn4::aql_waitk(), 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::aql_waitk(), 1);
    CHECK_EQ(rad::aql::waitk_mode_now(), 1);
    rad::aql::waitk_set_for_test(2);
    CHECK_EQ(rad::aql::waitk_mode_now(), 2);
    rad::aql::waitk_set_for_test(0);
    CHECK_EQ(rad::aql::waitk_mode_now(), 0);
    rad::aql::waitk_set_for_test(-1);
    CHECK_EQ(rad::aql::waitk_mode_now(), 1);
    /* lever ASK (tp8 loop P155, PREFILL round 120): 3 = WAITK for event waits on late streams only, in process; 4 refused naming it */
    std::string e;
    CHECK(fn4::check("aql_waitk", 3, &e));
    for (int v : { -1, 4, 7 }) {
        CHECK(!fn4::check("aql_waitk", v, &e));
        CHECK(e.find("3 (lever ASK, tp8 loop P155: 1 only for an event wait on a stream made after the engine's serve began") != std::string::npos);
    }
    count[(size_t)i] = 2;
    value[(size_t)i] = 3;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::aql_waitk(), 3);
    CHECK_EQ(rad::aql::waitk_mode_now(), 3);
    count[(size_t)i] = 3;
    value[(size_t)i] = 0;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::aql_waitk(), 0);
    CHECK_EQ(rad::aql::waitk_mode_now(), 0);
}

}  /* namespace */

/* tp8 loop W3s: aql_ika is switch 107, after aql_waitk, BOTH nodes' (each node's own played packets): a follower takes the leader's
 * request; without RADIANCE_AQL_IKA at the follower's start (this process) 1 is skipped by name and the switch stays 0, while 0 is
 * taken. */
TEST(aql_ika_follows_the_leaders_request_after_aql_waitk) {
    const int i = fn4::switch_index("aql_ika");
    REQUIRE(i == (int)fn4::kAqlIka);
    CHECK_EQ(i, (int)fn4::kAqlWaitk + 1);
    CHECK_EQ(i + 30, (int)fn4::kSwitches);
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    REQUIRE(std::getenv("RADIANCE_AQL_IKA") == nullptr);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    CHECK_EQ(fn4::aql_ika(), 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    (void)fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped);
    bool named = false;
    for (const std::string& k : skipped) named = named || k.find("aql_ika") != std::string::npos;
    CHECK(named);
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::aql_ika(), 0);
    count[(size_t)i] = 2;
    value[(size_t)i] = 0;
    skipped.clear();
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::aql_ika(), 0);
}

/* tp8 loop R45: dspark_mhr (109) and dspark_hs (110), deepseek41's, are follower plugin switches: the follower asks for the
 * leader's request (before 109 / 110 no node could: an unknown name). With no plugin serving them (this process) both are skipped
 * by name -- never a failure -- and nothing is queued. */
TEST(dspark_mhr_and_dspark_hs_follow_the_leaders_request_after_ds41_rr1) {
    const int m = fn4::switch_index("dspark_mhr"), h = fn4::switch_index("dspark_hs");
    REQUIRE(m == (int)fn4::kDsparkMhr);
    REQUIRE(h == (int)fn4::kDsparkHs);
    CHECK_EQ(m, (int)fn4::kDs41Rr1 + 1);
    CHECK_EQ(h, m + 1);
    CHECK_EQ(h + 27, (int)fn4::kSwitches);
    CHECK(fn4::follower_switch(m));
    CHECK(fn4::follower_switch(h));
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    count[(size_t)m] = 1;
    value[(size_t)m] = 4;
    count[(size_t)h] = 1;
    value[(size_t)h] = 1;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(taken[(size_t)m], 1u);
    CHECK_EQ(taken[(size_t)h], 1u);
    REQUIRE_EQ(skipped.size(), (size_t)2);
    CHECK(skipped[0].find("dspark_mhr=4") != std::string::npos);
    CHECK(skipped[1].find("dspark_hs=1") != std::string::npos);
    for (const std::string& k : skipped) {
        CHECK(k.find("unknown switch") == std::string::npos);
        CHECK(k.find("no loaded plugin serves it") != std::string::npos);
    }
}

/* tp8 loop D61: host_spin (111, the core's) is a follower switch -- the follower asks for the leader's request and applies it to
 * its own waits (rank barrier, frame receive, naps); a refused value is skipped by name. */
TEST(host_spin_follows_the_leaders_request_after_dspark_hs) {
    const int i = fn4::switch_index("host_spin");
    REQUIRE(i == (int)fn4::kHostSpin);
    CHECK_EQ(i, (int)fn4::kDsparkHs + 1);
    CHECK_EQ(i + 26, (int)fn4::kSwitches);
    CHECK(fn4::follower_switch(i));
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 1;
    value[(size_t)i] = 20 + 256 * fn4::kSpinBarrier;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::host_spin(), 20 + 256);
    CHECK_EQ(fn4::host_spin_ns(fn4::kSpinBarrier), (int64_t)2000000);
    CHECK_EQ(fn4::host_spin_ns(fn4::kSpinFrame), (int64_t)0);
    CHECK(!fn4::ship_after_issue());
    count[(size_t)i] = 2;
    value[(size_t)i] = 8192;   /* tp8 loop D91: 4096 .. 8191 are taken (lever SAI, + 4096), 8192 not */
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    REQUIRE_EQ(skipped.size(), (size_t)1);
    CHECK(skipped[0].find("host_spin=8192") != std::string::npos);
    CHECK(skipped[0].find("host_spin takes N + 256 x M") != std::string::npos);
    CHECK(skipped[0].find("lever SAI") != std::string::npos);
    /* tp8 loop D91: + 4096 = lever SAI beside the spin's N / M, which read as before */
    count[(size_t)i] = 3;
    value[(size_t)i] = 4096 + 20 + 256 * fn4::kSpinBarrier;
    skipped.clear();
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::host_spin(), 4096 + 20 + 256);
    CHECK(fn4::ship_after_issue());
    CHECK_EQ(fn4::host_spin_ns(fn4::kSpinBarrier), (int64_t)2000000);
    CHECK_EQ(fn4::host_spin_ns(fn4::kSpinFrame), (int64_t)0);
    count[(size_t)i] = 4;
    value[(size_t)i] = 4096;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(3, sw);
    CHECK(fn4::ship_after_issue());
    CHECK_EQ(fn4::host_spin_ns(fn4::kSpinBarrier), (int64_t)0);   /* N 0: every wait blocks at once */
    CHECK_EQ(fn4::host_spin_ns(fn4::kSpinNap), (int64_t)0);
    count[(size_t)i] = 5;
    value[(size_t)i] = 0;
    skipped.clear();
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(4, sw);
    CHECK_EQ(fn4::host_spin(), 0);
    CHECK(!fn4::ship_after_issue());
}

/* tp8 loop D62: pp_bg_split (112, after host_spin) is the leader's lanes' (a scheduler switch, as pp_bg_room): a follower that
 * finds it in the leader's record marks it taken and neither applies nor names it. */
TEST(pp_bg_split_is_the_leaders_and_the_follower_leaves_it) {
    const int i = fn4::switch_index("pp_bg_split");
    REQUIRE(i == (int)fn4::kPpBgSplit);
    CHECK_EQ(i, (int)fn4::kHostSpin + 1);
    CHECK_EQ(i + 25, (int)fn4::kSwitches);
    CHECK(!fn4::follower_switch(i));
    CHECK(fn4::sched_switch(i));
    std::string e;
    for (int v : { 0, 1, 2 }) CHECK(fn4::check("pp_bg_split", v, &e));
    for (int v : { -1, 3, 1024 }) {
        CHECK(!fn4::check("pp_bg_split", v, &e));
        CHECK(e.find("pp_bg_split takes 0") != std::string::npos);
    }
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    count[(size_t)i] = 1;
    value[(size_t)i] = 2;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
}

/* tp8 loop W9: aql_cik is switch 113, after pp_bg_split, BOTH nodes' (each node's own issued / played packets): a follower takes the
 * leader's request; without RADIANCE_AQL_CIK at the follower's start (this process) 1 is skipped by name and the switch stays 0, while
 * 0 is taken. */
TEST(aql_cik_follows_the_leaders_request_after_pp_bg_split) {
    const int i = fn4::switch_index("aql_cik");
    REQUIRE(i == (int)fn4::kAqlCik);
    CHECK_EQ(i, (int)fn4::kPpBgSplit + 1);
    CHECK_EQ(i + 24, (int)fn4::kSwitches);
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    REQUIRE(std::getenv("RADIANCE_AQL_CIK") == nullptr);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    CHECK_EQ(fn4::aql_cik(), 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    (void)fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped);
    bool named = false;
    for (const std::string& k : skipped) named = named || k.find("aql_cik") != std::string::npos;
    CHECK(named);
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::aql_cik(), 0);
    count[(size_t)i] = 2;
    value[(size_t)i] = 0;
    skipped.clear();
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::aql_cik(), 0);
}

/* tp8 loop D63: host_slack is switch 114, after aql_cik, BOTH nodes' (each node's own threads' timer slack): a follower takes the
 * leader's request (0 .. 1000) and applies it; a value outside it is refused at the leader (the follower skips nothing it is sent). */
TEST(host_slack_follows_the_leaders_request_after_aql_cik) {
    const int i = fn4::switch_index("host_slack");
    REQUIRE(i == (int)fn4::kHostSlack);
    CHECK_EQ(i, (int)fn4::kAqlCik + 1);
    CHECK_EQ(i + 23, (int)fn4::kSwitches);
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    REQUIRE(std::getenv("RADIANCE_HOST_SLACK") == nullptr);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    CHECK_EQ(fn4::host_slack(), 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::host_slack(), 1);
    count[(size_t)i] = 2;
    value[(size_t)i] = 0;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::host_slack(), 0);
    std::string e;
    CHECK(!fn4::check("host_slack", 1001, &e));
    CHECK(e.find("host_slack takes 0") != std::string::npos);
}

/* tp8 loop D65: pp_tband_bound is switch 115, after host_slack, BOTH nodes' (fn4 pp_tband 5's window: the leader's judge and the
 * follower's load report): a follower takes the leader's request and applies it; -1 back to the start's; a value outside the range
 * is refused at the leader. */
TEST(pp_tband_bound_follows_the_leaders_request_after_host_slack) {
    const int i = fn4::switch_index("pp_tband_bound");
    REQUIRE(i == (int)fn4::kPpTbandBound);
    CHECK_EQ(i, (int)fn4::kHostSlack + 1);
    CHECK_EQ(i + 22, (int)fn4::kSwitches);
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    int w = 200, h = 20;
    CHECK(!fn4::pp_tband_bound(&w, &h));
    count[(size_t)i] = 1;
    value[(size_t)i] = 200050;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(1, sw);
    CHECK(fn4::pp_tband_bound(&w, &h));
    CHECK_EQ(w, 50);
    CHECK_EQ(h, 20);
    count[(size_t)i] = 2;
    value[(size_t)i] = -1;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(2, sw);
    CHECK(!fn4::pp_tband_bound(&w, &h));
    std::string e;
    CHECK(!fn4::check("pp_tband_bound", 5001, &e));
    CHECK(e.find("pp_tband_bound takes -1 / 0") != std::string::npos);
}

/* DRAFTER track round 79 (lever SNW): sample_narrow is switch 116, after pp_tband_bound, BOTH nodes' (each node's own sampler): 0 / 1;
 * 1 needs RADIANCE_SAMPLE_NARROW=1 at start (the narrow chain is declared then), so without it the leader refuses 1 and a follower
 * skips it; 0 is taken (the served width, as before). */
TEST(sample_narrow_follows_the_leaders_request_after_pp_tband_bound) {
    const int i = fn4::switch_index("sample_narrow");
    REQUIRE(i == (int)fn4::kSampleNarrow);
    CHECK_EQ(i, (int)fn4::kPpTbandBound + 1);
    CHECK_EQ(i + 21, (int)fn4::kSwitches);
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    REQUIRE(std::getenv("RADIANCE_SAMPLE_NARROW") == nullptr);
    CHECK_EQ(fn4::sample_narrow(), 0);
    std::string e;
    CHECK(!fn4::check("sample_narrow", 1, &e));
    CHECK(e.find("needs RADIANCE_SAMPLE_NARROW=1") != std::string::npos);
    CHECK(!fn4::check("sample_narrow", 2, &e));
    CHECK(e.find("sample_narrow takes 0") != std::string::npos);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 1;
    value[(size_t)i] = 0;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::sample_narrow(), 0);
    setenv("RADIANCE_SAMPLE_NARROW", "1", 1);
    CHECK_EQ(fn4::sample_narrow(), 0);   /* set to 0 above: the switch, not the env */
    CHECK(fn4::check("sample_narrow", 1, &e));
    unsetenv("RADIANCE_SAMPLE_NARROW");
}

/* tp8 loop DECODE round 62 (QUEUE X6w-S): exl3_x6w is switch 117, after sample_narrow, the exl3r4d plugin's (X6w's per-row dots
 * in the decode band, rule B) -- a plugin switch, so a pipeline's follower takes it from its leader; not the scheduler's; with no
 * exl3r4d loaded (this process) nothing serves it: a request is refused with a reason on the leader and NAMED as skipped on a
 * follower (never applied as a core value), and its value reads -1 (unserved). */
TEST(exl3_x6w_is_the_exl3r4d_plugins_switch_after_sample_narrow) {
    const int i = fn4::switch_index("exl3_x6w");
    REQUIRE(i == (int)fn4::kExl3X6w);
    CHECK_EQ(i, 117);
    CHECK_EQ(i, (int)fn4::kSampleNarrow + 1);
    CHECK_EQ(i + 20, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "exl3_x6w");
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::string e;
    CHECK(!fn4::check("exl3_x6w", 1, &e));
    CHECK(!e.empty());
    CHECK(fn4::check("bogus_x6w", 1, &e) == false);
    CHECK(e.find("exl3_x6w") != std::string::npos);   /* the unknown-switch reason lists it */
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(taken[(size_t)i], 1u);
    REQUIRE(skipped.size() == 1u);
    CHECK(skipped[0].rfind("exl3_x6w", 0) == 0);
}

/* tp8 loop P58 (lever CDP): pp_cold_bg is switch 118, after exl3_x6w, the leader's scheduler's alone (its lending walk; the follower
 * reads frame bit 128, not the switch): a follower takes the leader's record of it without asking for it, nothing is skipped and
 * its own value stays the start's (0 here); 0 .. 8 (the BG lanes a lone cold prompt may use) are taken, anything else is refused by name. */
TEST(pp_cold_bg_is_the_leaders_alone_after_exl3_x6w) {
    const int i = fn4::switch_index("pp_cold_bg");
    REQUIRE(i == (int)fn4::kPpColdBg);
    CHECK_EQ(i, 118);
    CHECK_EQ(i, (int)fn4::kExl3X6w + 1);
    CHECK_EQ(i + 19, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "pp_cold_bg");
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::string e;
    CHECK(fn4::check("pp_cold_bg", 0, &e));
    CHECK(fn4::check("pp_cold_bg", 1, &e));
    CHECK(fn4::check("pp_cold_bg", 2, &e));
    CHECK(fn4::check("pp_cold_bg", 8, &e));
    CHECK(!fn4::check("pp_cold_bg", 9, &e));
    CHECK(e.find("pp_cold_bg takes 0") != std::string::npos);
    CHECK(!fn4::check("pp_cold_bg", -1, &e));
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
    CHECK_EQ(fn4::pp_cold_bg(), 0);
}

/* tp8 loop P61 (lever PCI): sched_pub_inc is switch 119, after pp_cold_bg, the scheduler's (each node's own: the follower publishes
 * nothing, so it is not handed over); 0 / 1 are taken, anything else is refused by name; unset it is the start's 0. */
TEST(sched_pub_inc_is_the_schedulers_after_pp_cold_bg) {
    const int i = fn4::switch_index("sched_pub_inc");
    REQUIRE(i == (int)fn4::kSchedPubInc);
    CHECK_EQ(i, 119);
    CHECK_EQ(i, (int)fn4::kPpColdBg + 1);
    CHECK_EQ(i + 18, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "sched_pub_inc");
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::string e;
    CHECK(fn4::check("sched_pub_inc", 0, &e));
    CHECK(fn4::check("sched_pub_inc", 1, &e));
    CHECK(fn4::check("sched_pub_inc", 2, &e));   /* tp8 loop P63: bit 2 = the snapshot-key memo */
    CHECK(fn4::check("sched_pub_inc", 3, &e));
    CHECK(fn4::check("sched_pub_inc", 4, &e));   /* tp8 loop P98: bit 4 = lever PHL */
    CHECK(fn4::check("sched_pub_inc", 7, &e));
    CHECK(!fn4::check("sched_pub_inc", 8, &e));
    CHECK(e.find("sched_pub_inc takes 0 .. 7") != std::string::npos);
    CHECK(fn4::check("bogus_pub_inc", 1, &e) == false);
    CHECK(e.find("sched_pub_inc") != std::string::npos);   /* the unknown-switch reason lists it */
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
    CHECK_EQ(fn4::sched_pub_inc(), 0);
}

/* tp8 loop P59b (lever LBG): pp_long_bg is switch 120, after sched_pub_inc, the leader's alone (its scheduler's lending walk; not a
 * follower switch, not handed over); 0 .. 8 are taken, 9 and -1 are refused by name; unset it is the start's 0. */
TEST(pp_long_bg_is_the_leaders_alone_after_sched_pub_inc) {
    const int i = fn4::switch_index("pp_long_bg");
    REQUIRE(i == (int)fn4::kPpLongBg);
    CHECK_EQ(i, 120);
    CHECK_EQ(i, (int)fn4::kSchedPubInc + 1);
    CHECK_EQ(i + 17, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "pp_long_bg");
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::string e;
    for (int v = 0; v <= 8; ++v) CHECK(fn4::check("pp_long_bg", v, &e));
    for (int v : { 17, 24, 33, 40, 49, 56 }) CHECK(fn4::check("pp_long_bg", v, &e));   /* tp8 loop R79: N + 16 (LBT) / + 32 (LBN) / + 48 */
    for (int v : { 16, 32, 48, 57, 64 }) CHECK(!fn4::check("pp_long_bg", v, &e));
    for (int v : { 65, 66, 72, 82, 98, 114, 120 }) CHECK(fn4::check("pp_long_bg", v, &e));   /* tp8 loop P79b: + 64 (LBW) on any */
    for (int v : { 80, 96, 112, 121, 128, 192, 256, 2048, 2178 }) CHECK(!fn4::check("pp_long_bg", v, &e));
    CHECK(e.find("+ 64 (LBW") != std::string::npos);
    /* tp8 loop P86: + 128 x k (LBA, k 1 .. 16) on any of them -- 129 / 130 (k 1), 258 (2 + 2 x 128), 2050 (2 + 16 x 128), 2168 (all bits) */
    for (int v : { 129, 130, 258, 594, 2050, 2168 }) CHECK(fn4::check("pp_long_bg", v, &e));
    CHECK(!fn4::check("pp_long_bg", 2 + 17 * 128, &e));
    CHECK(e.find("+ 128 x k, k = 1 .. 16 (LBA") != std::string::npos);
    CHECK_EQ(fn4::long_bg_lba_rows(2), 0);
    CHECK_EQ(fn4::long_bg_lba_rows(258), 512);
    CHECK_EQ(fn4::long_bg_lba_rows(2050), 4096);
    CHECK_EQ(fn4::long_bg_lba_rows(128), 0);   /* no lanes: refused, nothing */
    CHECK_EQ(fn4::long_bg_lanes(578), 2);      /* 2 + 64 + 4 x 128 */
    CHECK(fn4::long_bg_lbw(578) && !fn4::long_bg_lbt(578) && fn4::long_bg_lbt(594));
    /* tp8 loop P107: + 4096 (HXP: a time hold's expiry stands for its plan) on any value N >= 1 -- 4098, 4226 (+ LBA k 1), 5122 (the
     * AgentX arms' 1026 + 4096), 6264 (2168 + 4096: every bit); 4096 alone and + 17 x 128 are refused; the other parts read as
     * without it. tp8 loop D129: + 8192 (CRL: a cone replay's chunk through LBG's walk) on any value N >= 1 the same way -- 8194, 12290
     * (2 + 4096 + 8192), 13314 (5122 + 8192); 8192 / 12288 alone (no lanes) and + 17 x 128 with it refused. tp8 loop D137: + 16384 (BGN:
     * N caps every BG lend path) on any value N >= 1 the same way -- 16386, 17410 (1026 + 16384: lever MLN's in-process ref arm on a
     * BG-3 start), 29698 (13314 + 16384), 16384 + 6264 + 8192 (every bit); 16384 alone, + 262144, + 17 x 128 refused. tp8 loop P107b:
     * + 32768 / + 65536 (HRB: held / lent rows back to the step's budget) on any value N >= 1 the same way -- 33794 (1026 + 32768: the
     * AgentX arm), 66562 (1026 + 65536), 99330 (both), 37890 (5122 + 32768: with HXP), 2 + 32768 (no LBA: taken, HRB reads 0), every bit;
     * 32768 / 65536 / 98304 / 131072 alone (no lanes), + 262144, + 17 x 128 refused */
    for (int v : { 4097, 4098, 4226, 5122, 6264 }) CHECK(fn4::check("pp_long_bg", v, &e));
    for (int v : { 4096, 4096 + 16, 4096 + 2 + 17 * 128 }) CHECK(!fn4::check("pp_long_bg", v, &e));
    CHECK(e.find("+ 4096 (HXP") != std::string::npos);
    for (int v : { 8193, 8194, 12290, 13314, 8192 + 6264 }) CHECK(fn4::check("pp_long_bg", v, &e));
    for (int v : { 8192, 12288, 8192 + 2 + 17 * 128, 8192 + 16 }) CHECK(!fn4::check("pp_long_bg", v, &e));
    CHECK(e.find("+ 8192 (CRL") != std::string::npos);
    for (int v : { 16385, 16386, 17410, 29698, 16384 + 8192 + 6264 }) CHECK(fn4::check("pp_long_bg", v, &e));
    for (int v : { 16384, 16384 + 8192, 262144 + 2, 16384 + 2 + 17 * 128, 16384 + 16 }) CHECK(!fn4::check("pp_long_bg", v, &e));
    CHECK(e.find("+ 16384 (BGN") != std::string::npos);
    const int every = 2 + 16 + 32 + 64 + 16 * 128 + 4096 + 8192 + 16384 + 32768 + 65536;
    for (int v : { 33794, 66562, 99330, 37890, 2 + 32768, 1 + 65536, every }) CHECK(fn4::check("pp_long_bg", v, &e));
    for (int v : { 32768, 65536, 98304, 131072, 32768 + 16, 32768 + 2 + 17 * 128, 262144 + 1026, 524288 + 1026 })
        CHECK(!fn4::check("pp_long_bg", v, &e));
    CHECK(e.find("+ 32768 / + 65536 (HRB") != std::string::npos);
    CHECK_EQ(fn4::long_bg_hrb(33794), 1);
    CHECK_EQ(fn4::long_bg_hrb(66562), 2);
    CHECK_EQ(fn4::long_bg_hrb(99330), 3);
    CHECK_EQ(fn4::long_bg_hrb(37890), 1);
    CHECK_EQ(fn4::long_bg_hrb(2 + 32768), 0);   /* no LBA: no early walk, nothing to give back */
    CHECK_EQ(fn4::long_bg_hrb(1026), 0);
    CHECK_EQ(fn4::long_bg_hrb(32768), 0);
    CHECK_EQ(fn4::long_bg_hrb(every), 3);
    CHECK_EQ(fn4::long_bg_lanes(33794), 2);
    CHECK_EQ(fn4::long_bg_lba_rows(33794), fn4::long_bg_lba_rows(1026));
    CHECK_EQ(fn4::long_bg_lba_rows(99330), fn4::long_bg_lba_rows(1026));
    CHECK_EQ(fn4::long_bg_lba_rows(every), 4096);
    CHECK(fn4::long_bg_hxp(37890) && !fn4::long_bg_hxp(33794) && !fn4::long_bg_crl(99330) && !fn4::long_bg_bgn(99330));
    CHECK(fn4::long_bg_hxp(every) && fn4::long_bg_crl(every) && fn4::long_bg_bgn(every) && fn4::long_bg_lbw(every) && fn4::long_bg_lbn(every));
    /* tp8 loop P107c: + 131072 (HRW) with HRB's bits -- 168962 (37890 + 131072: the AgentX arm), every bit; without HRB it reads 0 */
    for (int v : { 168962, 1026 + 131072, every + 131072 }) CHECK(fn4::check("pp_long_bg", v, &e));
    CHECK(fn4::long_bg_hrw(168962) && fn4::long_bg_hrw(every + 131072) && !fn4::long_bg_hrw(1026 + 131072) && !fn4::long_bg_hrw(37890));
    CHECK_EQ(fn4::long_bg_hrb(168962), 1);
    CHECK_EQ(fn4::long_bg_lba_rows(168962), fn4::long_bg_lba_rows(1026));
    CHECK(fn4::long_bg_hxp(168962) && fn4::long_bg_lanes(168962) == 2);
    CHECK(!fn4::check("pp_long_bg", 262144 + 2, &e));
    CHECK(e.find("+ 131072 (HRW") != std::string::npos);
    CHECK(fn4::long_bg_bgn(16386) && fn4::long_bg_bgn(17410) && fn4::long_bg_bgn(29698) && !fn4::long_bg_bgn(13314) && !fn4::long_bg_bgn(16384));
    CHECK_EQ(fn4::long_bg_lanes(17410), 2);
    CHECK_EQ(fn4::long_bg_lba_rows(17410), fn4::long_bg_lba_rows(1026));
    CHECK_EQ(fn4::long_bg_lba_k(17410), 8);
    CHECK(fn4::long_bg_crl(29698) && fn4::long_bg_hxp(29698) && !fn4::long_bg_crl(17410) && !fn4::long_bg_hxp(17410));
    CHECK_EQ(fn4::long_bg_lba_rows(16384 + 8192 + 6264), 4096);
    CHECK(fn4::long_bg_crl(8194) && fn4::long_bg_crl(13314) && !fn4::long_bg_crl(5122) && !fn4::long_bg_crl(8192));
    CHECK_EQ(fn4::long_bg_lanes(13314), 2);
    CHECK_EQ(fn4::long_bg_lba_rows(13314), fn4::long_bg_lba_rows(1026));
    CHECK(fn4::long_bg_hxp(13314) && !fn4::long_bg_hxp(8194));
    CHECK(fn4::long_bg_lbw(8192 + 6264) && fn4::long_bg_lbt(8192 + 6264) && fn4::long_bg_lba_rows(8192 + 6264) == 4096);
    CHECK(fn4::long_bg_hxp(5122) && !fn4::long_bg_hxp(1026) && !fn4::long_bg_hxp(4096));
    CHECK_EQ(fn4::long_bg_lanes(5122), 2);
    CHECK_EQ(fn4::long_bg_lba_rows(5122), fn4::long_bg_lba_rows(1026));
    CHECK_EQ(fn4::long_bg_lba_rows(4098), 0);
    CHECK(fn4::long_bg_lbw(6264) && fn4::long_bg_lbt(6264) && fn4::long_bg_lbn(6264) && fn4::long_bg_lba_rows(6264) == 4096);
    CHECK(!fn4::check("pp_long_bg", 9, &e));
    CHECK(e.find("pp_long_bg takes 0") != std::string::npos);
    CHECK(!fn4::check("pp_long_bg", -1, &e));
    CHECK(fn4::check("bogus_long_bg", 1, &e) == false);
    CHECK(e.find("pp_long_bg") != std::string::npos);   /* the unknown-switch reason lists it */
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 2;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
    CHECK_EQ(fn4::pp_long_bg(), 0);
}

/* tp8 loop P65 (lever WST): pp_wait_steal is switch 121, after pp_long_bg, the leader's alone (its decode lanes' plans; not a follower
 * switch, not handed over); 0 .. 8 are taken, 9 and -1 are refused by name; unset it is the start's 0. tp8 loop P76 (lever WSH): D + 256
 * = 257 .. 264 taken too (named in the reason), 256 / 265 / 9 .. 255 refused. tp8 loop P80 (lever WSL): either + 512 = 513 .. 520 /
 * 769 .. 776 taken (named in the reason), 512 / 768 / 521 / 777 / 1024 + D / 2048 + D refused. */
TEST(pp_wait_steal_is_the_leaders_alone_after_pp_long_bg) {
    const int i = fn4::switch_index("pp_wait_steal");
    REQUIRE(i == (int)fn4::kPpWaitSteal);
    CHECK_EQ(i, 121);
    CHECK_EQ(i, (int)fn4::kPpLongBg + 1);
    CHECK_EQ(i + 16, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "pp_wait_steal");
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::string e;
    for (int v = 0; v <= 8; ++v) CHECK(fn4::check("pp_wait_steal", v, &e));
    CHECK(!fn4::check("pp_wait_steal", 9, &e));
    CHECK(e.find("pp_wait_steal takes 0") != std::string::npos);
    CHECK(e.find("lever WSH, tp8 loop P76") != std::string::npos);
    CHECK(!fn4::check("pp_wait_steal", -1, &e));
    for (int v = 257; v <= 264; ++v) CHECK(fn4::check("pp_wait_steal", v, &e));   /* tp8 loop P76 */
    for (int v : { 10, 100, 255, 256, 265, 512 }) CHECK(!fn4::check("pp_wait_steal", v, &e));
    for (int v = 513; v <= 520; ++v) CHECK(fn4::check("pp_wait_steal", v, &e));   /* tp8 loop P80 */
    for (int v = 769; v <= 776; ++v) CHECK(fn4::check("pp_wait_steal", v, &e));
    for (int v : { 521, 600, 767, 768, 777, 1023, 1024, 1026, 2050, 1282 }) CHECK(!fn4::check("pp_wait_steal", v, &e));
    CHECK(e.find("lever WSL, tp8 loop P80") != std::string::npos);
    CHECK(fn4::check("bogus_wait_steal", 1, &e) == false);
    CHECK(e.find("pp_wait_steal") != std::string::npos);   /* the unknown-switch reason lists it */
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 2;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
    CHECK_EQ(fn4::pp_wait_steal(), 0);
}

/* tp8 loop P67 (lever RBG): pp_bg_restore is switch 122, after pp_wait_steal, the leader's alone (its decode lanes' lending walks; not a
 * follower switch, not handed over); 0 / 1 are taken, 2 and -1 are refused by name; unset it is the start's 0. tp8 loop P77 (lever RBH):
 * 2 taken too (named in the reason), 3 refused. */
TEST(pp_bg_restore_is_the_leaders_alone_after_pp_wait_steal) {
    const int i = fn4::switch_index("pp_bg_restore");
    REQUIRE(i == (int)fn4::kPpBgRestore);
    CHECK_EQ(i, 122);
    CHECK_EQ(i, (int)fn4::kPpWaitSteal + 1);
    CHECK_EQ(i + 15, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "pp_bg_restore");
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::string e;
    CHECK(fn4::check("pp_bg_restore", 0, &e));
    CHECK(fn4::check("pp_bg_restore", 1, &e));
    CHECK(fn4::check("pp_bg_restore", 2, &e));   /* tp8 loop P77 */
    CHECK(!fn4::check("pp_bg_restore", 3, &e));
    CHECK(e.find("pp_bg_restore takes 0") != std::string::npos);
    CHECK(e.find("lever RBH, tp8 loop P77") != std::string::npos);
    CHECK(!fn4::check("pp_bg_restore", -1, &e));
    CHECK(fn4::check("bogus_bg_restore", 1, &e) == false);
    CHECK(e.find("pp_bg_restore") != std::string::npos);   /* the unknown-switch reason lists it */
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
    CHECK_EQ(fn4::pp_bg_restore(), 0);
}

/* tp8 loop P70: pp_snap_head is switch 123, after pp_bg_restore, the leader's alone (its lanes' lending walks + the engine's
 * snapshot save by node part; not a follower switch, not handed over); 0 / 1 are taken, 2 and -1 are refused by name; unset it is
 * the start's 0. */
TEST(pp_snap_head_is_the_leaders_alone_after_pp_bg_restore) {
    const int i = fn4::switch_index("pp_snap_head");
    REQUIRE(i == (int)fn4::kPpSnapHead);
    CHECK_EQ(i, 123);
    CHECK_EQ(i, (int)fn4::kPpBgRestore + 1);
    CHECK_EQ(i + 14, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "pp_snap_head");
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::string e;
    CHECK(fn4::check("pp_snap_head", 0, &e));
    CHECK(fn4::check("pp_snap_head", 1, &e));
    CHECK(!fn4::check("pp_snap_head", 2, &e));
    CHECK(e.find("pp_snap_head takes 0") != std::string::npos);
    CHECK(!fn4::check("pp_snap_head", -1, &e));
    CHECK(fn4::check("bogus_snap_head", 1, &e) == false);
    CHECK(e.find("pp_snap_head") != std::string::npos);   /* the unknown-switch reason lists it */
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
    CHECK_EQ(fn4::pp_snap_head(), 0);
}

/* tp8 loop P82 (lever PCK): pc_keep is switch 124, after pp_snap_head, the leader's alone (its prefix cache's retention and the
 * publish trim's reserve; the follower mirrors slots by id and keeps no cache of its own: not a follower switch, not handed over);
 * 0 .. 19 are taken, 20 and -1 are refused by name; unset it is the start's 0. */
TEST(pc_keep_is_the_leaders_alone_after_pp_snap_head) {
    const int i = fn4::switch_index("pc_keep");
    REQUIRE(i == (int)fn4::kPcKeep);
    CHECK_EQ(i, 124);
    CHECK_EQ(i, (int)fn4::kPpSnapHead + 1);
    CHECK_EQ(i + 1, (int)fn4::kSchedBiSrpt);   /* tp8 loop P87: sched_bi_srpt after it */
    CHECK(std::string(fn4::switch_name(i)) == "pc_keep");
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::string e;
    for (int v : { 0, 1, 3, 4, 13, 16, 19 }) CHECK(fn4::check("pc_keep", v, &e));
    CHECK(!fn4::check("pc_keep", 20, &e));
    CHECK(e.find("pc_keep takes P + 4 x R") != std::string::npos);
    CHECK(!fn4::check("pc_keep", -1, &e));
    CHECK(fn4::check("bogus_pc_keep", 1, &e) == false);
    CHECK(e.find("pc_keep") != std::string::npos);   /* the unknown-switch reason lists it */
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 5;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
    CHECK_EQ(fn4::pc_keep(), 0);
}

/* tp8 loop P87 (lever SRB on the pair, the Qwen line's switch name and values): sched_bi_srpt is switch 125, after pc_keep, the last;
 * the leader's alone (its decode lanes' scheduler; the follower plans nothing: not a follower switch, not handed over, not a scheduler-
 * owned switch); 0 .. 600000 are taken, 600001 and -1 are refused by name; unset it is the start's 0. */
TEST(sched_bi_srpt_is_the_leaders_alone_after_pc_keep) {
    const int i = fn4::switch_index("sched_bi_srpt");
    REQUIRE(i == (int)fn4::kSchedBiSrpt);
    CHECK_EQ(i, 125);
    CHECK_EQ(i, (int)fn4::kPcKeep + 1);
    CHECK_EQ(i + 12, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "sched_bi_srpt");
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::string e;
    for (int v : { 0, 1, 2, 50, 20000, 600000 }) CHECK(fn4::check("sched_bi_srpt", v, &e));
    CHECK(!fn4::check("sched_bi_srpt", 600001, &e));
    CHECK(e.find("sched_bi_srpt takes 0") != std::string::npos);
    CHECK(!fn4::check("sched_bi_srpt", -1, &e));
    CHECK(fn4::check("bogus_bi_srpt", 1, &e) == false);
    CHECK(e.find("sched_bi_srpt") != std::string::npos);   /* the unknown-switch reason lists it */
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 20000;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
    CHECK_EQ(fn4::sched_bi_srpt(), 0);
}

/* tp8 loop D101 (lever TCAP in process): tape_cap is switch 126, after sched_bi_srpt, the last; BOTH nodes' (each node's ranks
 * keep their own tape LRUs): a follower takes the leader's request and applies it; 0 and 8 .. 1024 are taken, 1 .. 7, 1025 and -1
 * are refused by name; unset it is 0 (the start's cap). */
TEST(tape_cap_follows_the_leaders_request_after_sched_bi_srpt) {
    const int i = fn4::switch_index("tape_cap");
    REQUIRE(i == (int)fn4::kTapeCap);
    CHECK_EQ(i, 126);
    CHECK_EQ(i, (int)fn4::kSchedBiSrpt + 1);
    CHECK_EQ(i + 11, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "tape_cap");
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::string e;
    for (int v : { 0, 8, 24, 256, 1024 }) CHECK(fn4::check("tape_cap", v, &e));
    for (int v : { 1, 7, 1025, -1 }) {
        CHECK(!fn4::check("tape_cap", v, &e));
        CHECK(e.find("tape_cap takes 0") != std::string::npos);
    }
    CHECK(fn4::check("bogus_tape_cap", 1, &e) == false);
    CHECK(e.find("tape_cap") != std::string::npos);   /* the unknown-switch reason lists it */
    CHECK_EQ(fn4::tape_cap(), 0);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 1;
    value[(size_t)i] = 256;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::tape_cap(), 256);
    CHECK_EQ(fn4::value(i), 256);
    count[(size_t)i] = 2;
    value[(size_t)i] = 0;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::tape_cap(), 0);
}

/* tp8 loop D103 (lever UNR3 in process): pc_unrest is switch 127, after tape_cap, the last; the leader's alone (its prefix cache's
 * F72 mode; the follower keeps no cache index: not a follower switch, not handed over, not a scheduler-owned switch); 0 .. 3 are
 * taken, 4 and -1 are refused by name; unset it is the start's RADIANCE_PREFIX_UNREST (unset here: 0). */
TEST(pc_unrest_is_the_leaders_alone_after_tape_cap) {
    const int i = fn4::switch_index("pc_unrest");
    REQUIRE(i == (int)fn4::kPcUnrest);
    CHECK_EQ(i, 127);
    CHECK_EQ(i, (int)fn4::kTapeCap + 1);
    CHECK_EQ(i + 10, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "pc_unrest");
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::string e;
    for (int v : { 0, 1, 2, 3 }) CHECK(fn4::check("pc_unrest", v, &e));
    for (int v : { 4, -1, 99 }) {
        CHECK(!fn4::check("pc_unrest", v, &e));
        CHECK(e.find("pc_unrest takes 0") != std::string::npos);
    }
    CHECK(fn4::check("bogus_pc_unrest", 1, &e) == false);
    CHECK(e.find("pc_unrest") != std::string::npos);   /* the unknown-switch reason lists it */
    CHECK_EQ(fn4::pc_unrest(), 0);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 3;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);   /* not the follower's */
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
    CHECK_EQ(fn4::pc_unrest(), 0);
}

/* tp8 loop D116 (lever PCE in process): pc_entry is switch 128, after pc_unrest, the last; the leader's alone (its prefix cache's entry;
 * the follower keeps no cache index: not a follower switch, not handed over, not a scheduler-owned switch); 0 .. 4096 are taken, 4097
 * and -1 are refused by name; unset it is the start's RADIANCE_PREFIX_ENTRY_TOKENS (unset here: 0) and not set (the scheduler then
 * hands nothing over at a reset). */
TEST(pc_entry_is_the_leaders_alone_after_pc_unrest) {
    const int i = fn4::switch_index("pc_entry");
    REQUIRE(i == (int)fn4::kPcEntry);
    CHECK_EQ(i, 128);
    CHECK_EQ(i, (int)fn4::kPcUnrest + 1);
    CHECK_EQ(i + 1, (int)fn4::kPpDha);   /* tp8 loop D117: pp_dha after it */
    CHECK(std::string(fn4::switch_name(i)) == "pc_entry");
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    REQUIRE(std::getenv("RADIANCE_PREFIX_ENTRY_TOKENS") == nullptr);
    std::string e;
    for (int v : { 0, 1, 2, 16, 64, 4096 }) CHECK(fn4::check("pc_entry", v, &e));
    for (int v : { 4097, -1, 1 << 20 }) {
        CHECK(!fn4::check("pc_entry", v, &e));
        CHECK(e.find("pc_entry takes 0") != std::string::npos);
    }
    CHECK(fn4::check("bogus_pc_entry", 1, &e) == false);
    CHECK(e.find("pc_entry") != std::string::npos);   /* the unknown-switch reason lists it */
    CHECK_EQ(fn4::pc_entry(), 0);
    CHECK(!fn4::pc_entry_set());
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 16;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);   /* not the follower's */
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
    CHECK_EQ(fn4::pc_entry(), 0);
    CHECK(!fn4::pc_entry_set());
    std::string why;
    CHECK(fn4::request("pc_entry", 16, &why));   /* the leader's request path: applied, then set */
    int sw[fn4::kSwitches];
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::pc_entry(), 16);
    CHECK(fn4::pc_entry_set());
    CHECK(fn4::state_json().find("\"pc_entry\": 16") != std::string::npos);
    CHECK(fn4::request("pc_entry", 0, &why));
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::pc_entry(), 0);
    CHECK(fn4::pc_entry_set());                    /* 0 posted = set: a reset hands the lcm over */
}

/* tp8 loop D117 (lever DHA without the LSO ring): pp_dha is switch 129, after pc_entry, the last; the leader's alone (its lanes loop
 * holds the BG heads; the follower plans nothing: not a follower switch, not handed over, not a scheduler-owned switch); 0 and 1 are taken,
 * 2 and -1 are refused by name; unset it is the start's RADIANCE_PP_DHA (unset here: 0); the leader's request path sets it, 0 clears it.
 * (tp8 build lane: pp_kvf after it.) */
TEST(pp_dha_is_the_leaders_alone_after_pc_entry) {
    const int i = fn4::switch_index("pp_dha");
    REQUIRE(i == (int)fn4::kPpDha);
    CHECK_EQ(i, 129);
    CHECK_EQ(i, (int)fn4::kPcEntry + 1);
    CHECK_EQ(i + 8, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "pp_dha");
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    REQUIRE(std::getenv("RADIANCE_PP_DHA") == nullptr);
    std::string e;
    for (int v : { 0, 1 }) CHECK(fn4::check("pp_dha", v, &e));
    for (int v : { 2, -1, 2097152 }) {
        CHECK(!fn4::check("pp_dha", v, &e));
        CHECK(e.find("pp_dha takes 0 (today) or 1") != std::string::npos);
    }
    CHECK(fn4::check("bogus_pp_dha", 1, &e) == false);
    CHECK(e.find("pp_dha") != std::string::npos);   /* the unknown-switch reason lists it */
    CHECK_EQ(fn4::pp_dha(), 0);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);   /* not the follower's */
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
    CHECK_EQ(fn4::pp_dha(), 0);
    std::string why;
    CHECK(fn4::request("pp_dha", 1, &why));   /* the leader's request path: applied at the next step */
    int sw[fn4::kSwitches];
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::pp_dha(), 1);
    CHECK(fn4::state_json().find("\"pp_dha\": 1") != std::string::npos);
    CHECK(!fn4::request("pp_dha", 2, &why));
    CHECK(fn4::request("pp_dha", 0, &why));
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::pp_dha(), 0);
}

/* tp8 build lane (lever KVF in process): pp_kvf is switch 130, after pp_dha (pp_lbp after it); BOTH nodes' (each node hashes its own copy at
 * a KV-copy check): a follower takes the leader's request and applies it; 0 and 2 .. 64 are taken, 1, 65 and -1 are refused by name;
 * unset it is the start's RADIANCE_PP_KV_CHECK_THREADS (unset here: 0). */
TEST(pp_kvf_follows_the_leaders_request_after_pp_dha) {
    const int i = fn4::switch_index("pp_kvf");
    REQUIRE(i == (int)fn4::kPpKvf);
    CHECK_EQ(i, 130);
    CHECK_EQ(i, (int)fn4::kPpDha + 1);
    CHECK_EQ(i + 7, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "pp_kvf");
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    REQUIRE(std::getenv("RADIANCE_PP_KV_CHECK_THREADS") == nullptr);
    std::string e;
    for (int v : { 0, 2, 8, 64 }) CHECK(fn4::check("pp_kvf", v, &e));
    for (int v : { 1, 65, -1 }) {
        CHECK(!fn4::check("pp_kvf", v, &e));
        CHECK(e.find("pp_kvf takes 0") != std::string::npos);
    }
    CHECK(fn4::check("bogus_pp_kvf", 1, &e) == false);
    CHECK(e.find("pp_kvf") != std::string::npos);   /* the unknown-switch reason lists it */
    CHECK_EQ(fn4::pp_kvf(), 0);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 1;
    value[(size_t)i] = 8;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::pp_kvf(), 8);
    CHECK_EQ(fn4::value(i), 8);
    CHECK(fn4::state_json().find("\"pp_kvf\": 8") != std::string::npos);
    count[(size_t)i] = 2;
    value[(size_t)i] = 0;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::pp_kvf(), 0);
}

/* tp8 build lane (lever LBP in process): pp_lbp is switch 131, after pp_kvf, the last; the leader's alone (its lanes loop pulls the next LBG
 * piece; the follower plans nothing: not a follower switch, not handed over, not a scheduler-owned switch); 0, 1 and 2 (lever LBO, PREFILL
 * round 97) are taken, and 4, 5, 6 (+ 4 = lever LBL, tp8 loop D127: the pull's form in bits 0-1, LBL in bit 2), 3, 7 and -1 are refused by
 * name; unset it is the start's RADIANCE_PP_LBP (unset here: 0); the leader's request path sets it, 0 clears it. */
TEST(pp_lbp_is_the_leaders_alone_after_pp_kvf) {
    const int i = fn4::switch_index("pp_lbp");
    REQUIRE(i == (int)fn4::kPpLbp);
    CHECK_EQ(i, 131);
    CHECK_EQ(i, (int)fn4::kPpKvf + 1);
    CHECK_EQ(i + 6, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "pp_lbp");
    CHECK(!fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    REQUIRE(std::getenv("RADIANCE_PP_LBP") == nullptr);
    std::string e;
    for (int v : { 0, 1, 2, 4, 5, 6 }) CHECK(fn4::check("pp_lbp", v, &e));
    /* tp8 loop D141 (lever LBK): + 8 x K, K 1..3, on a pull form (1 / 2, LBL's 4 or not) */
    for (int v : { 9, 10, 13, 14, 17, 18, 21, 22, 25, 26, 29, 30 }) CHECK(fn4::check("pp_lbp", v, &e));
    CHECK_EQ(fn4::lbp_cap(17), 2);
    CHECK_EQ(fn4::lbp_pull_form(17), 1);
    CHECK_EQ(fn4::lbp_pull_form(26), 2);
    CHECK(fn4::lbp_lbl(13) && !fn4::lbp_lbl(9));
    CHECK_EQ(fn4::lbp_cap(6), 0);
    for (int v : { 11, 12, 16, 20, 24, 28, 31, 32, 40 }) {   /* no pull form under the cap, or K out of range */
        CHECK(!fn4::check("pp_lbp", v, &e));
        CHECK(e.find("lever LBK") != std::string::npos);
    }
    for (int v : { 3, 7, 8, -1 }) {
        CHECK(!fn4::check("pp_lbp", v, &e));
        CHECK(e.find("pp_lbp takes 0 (today) or 1") != std::string::npos);
        CHECK(e.find("lever LBL") != std::string::npos);
    }
    /* tp8 loop D127: the pull's form and LBL's bit from a value */
    CHECK_EQ(fn4::lbp_pull_form(0), 0);
    CHECK_EQ(fn4::lbp_pull_form(1), 1);
    CHECK_EQ(fn4::lbp_pull_form(2), 2);
    CHECK_EQ(fn4::lbp_pull_form(4), 0);
    CHECK_EQ(fn4::lbp_pull_form(5), 1);
    CHECK_EQ(fn4::lbp_pull_form(6), 2);
    CHECK(!fn4::lbp_lbl(0));
    CHECK(!fn4::lbp_lbl(1));
    CHECK(!fn4::lbp_lbl(2));
    CHECK(fn4::lbp_lbl(4));
    CHECK(fn4::lbp_lbl(5));
    CHECK(fn4::lbp_lbl(6));
    CHECK(fn4::check("bogus_pp_lbp", 1, &e) == false);
    CHECK(e.find("pp_lbp") != std::string::npos);   /* the unknown-switch reason lists it */
    CHECK_EQ(fn4::pp_lbp(), 0);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    std::vector<std::string> skipped;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);   /* not the follower's */
    CHECK_EQ(taken[(size_t)i], 1u);
    CHECK(skipped.empty());
    CHECK_EQ(fn4::pp_lbp(), 0);
    std::string why;
    CHECK(fn4::request("pp_lbp", 1, &why));   /* the leader's request path: applied at the next step */
    int sw[fn4::kSwitches];
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::pp_lbp(), 1);
    CHECK(fn4::state_json().find("\"pp_lbp\": 1") != std::string::npos);
    CHECK(fn4::request("pp_lbp", 2, &why));   /* lever LBO (PREFILL round 97): LBP in SRB's order */
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::pp_lbp(), 2);
    CHECK(!fn4::request("pp_lbp", 3, &why));
    CHECK(fn4::request("pp_lbp", 0, &why));
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_lbp(), 0);
}

/* tp8 loop R107 (lever SNY in process): stage_noyield is switch 132, after pp_lbp, the last; each node's own (both nodes' armed stager
 * passes: a follower switch, handed over like pp_kvf; not a scheduler-owned switch); 0 and 1 are taken, 2 and -1 refused by name; unset it
 * is the start's RADIANCE_STAGE_NOYIELD (unset here: 0); the leader's request sets it, the follower takes it, 0 clears it. The predicate
 * the issue path asks (stage_link_hold): a device collective of an armed pass holds the link unless the switch is on; nothing else ever
 * holds it. */
TEST(stage_noyield_follows_the_leaders_request_after_pp_lbp) {
    const int i = fn4::switch_index("stage_noyield");
    REQUIRE(i == (int)fn4::kStageNoyield);
    CHECK_EQ(i, 132);
    CHECK_EQ(i, (int)fn4::kPpLbp + 1);
    CHECK_EQ(i + 5, (int)fn4::kSwitches);   /* tp8 loop D151: arena_hold after it */
    CHECK(std::string(fn4::switch_name(i)) == "stage_noyield");
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    REQUIRE(std::getenv("RADIANCE_STAGE_NOYIELD") == nullptr);
    std::string e;
    for (int v : { 0, 1, 2, 3, 4, 5 }) CHECK(fn4::check("stage_noyield", v, &e));   /* + 2 x M: lever EKP (tp8 loop D148) */
    for (int v : { 6, -1, 4096 }) {
        CHECK(!fn4::check("stage_noyield", v, &e));
        CHECK(e.find("stage_noyield takes 0 (today) or 1") != std::string::npos);
        CHECK(e.find("lever EKP") != std::string::npos);
    }
    /* the two fields: SNY's bit, EKP's mode */
    for (int v = 0; v <= 5; ++v) {
        CHECK_EQ(fn4::stage_noyield_sny(v), v & 1);
        CHECK_EQ(fn4::stage_noyield_ekp(v), v >> 1);
    }
    CHECK_EQ(fn4::stage_noyield_sny(-1), 0);
    CHECK_EQ(fn4::stage_noyield_ekp(-1), 0);
    CHECK(fn4::check("bogus_stage_noyield", 1, &e) == false);
    CHECK(e.find("stage_noyield") != std::string::npos);   /* the unknown-switch reason lists it */
    CHECK_EQ(fn4::stage_noyield(), 0);
    /* the predicate: armed x collective x device x switch */
    for (int st = 0; st < 2; ++st)
        for (int co = 0; co < 2; ++co)
            for (int dv = 0; dv < 2; ++dv)
                for (int ny = 0; ny < 2; ++ny)
                    CHECK_EQ(stage_link_hold(st != 0, co != 0, dv != 0, ny), st && co && dv && !ny);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 1;
    value[(size_t)i] = 1;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);   /* the follower takes it */
    CHECK(skipped.empty());
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::stage_noyield(), 1);
    CHECK_EQ(fn4::value(i), 1);
    CHECK(fn4::state_json().find("\"stage_noyield\": 1") != std::string::npos);
    count[(size_t)i] = 2;
    value[(size_t)i] = 0;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::stage_noyield(), 0);
    std::string why;
    CHECK(fn4::request("stage_noyield", 1, &why));   /* the leader's request path */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::stage_noyield(), 1);
    CHECK(!fn4::request("stage_noyield", 6, &why));
    CHECK(fn4::request("stage_noyield", 4, &why));   /* lever EKP mode 2, SNY off */
    (void)fn4::apply_pending(4, sw);
    CHECK_EQ(fn4::stage_noyield(), 4);
    CHECK_EQ(fn4::stage_noyield_sny(fn4::stage_noyield()), 0);
    CHECK_EQ(fn4::stage_noyield_ekp(fn4::stage_noyield()), 2);
    CHECK(fn4::request("stage_noyield", 0, &why));
    (void)fn4::apply_pending(5, sw);
    CHECK_EQ(fn4::stage_noyield(), 0);
}

/* tp8 loop D154 (lever FSA in process, DECODE round 124): stage_noyield + 8 -- the same switch (132, a follower switch), bit 3 beside
 * SNY's bit 0 and EKP's mode (bits 1-2), + 16 more = FSA without its loan hold: 0 .. 5, 8 .. 13 and 24 .. 29 taken, 6 / 7 / 14 .. 23 /
 * 30+ / -1 refused by name (the reason names FSA);
 * the three fields read apart (sny / ekp of v + 8 = of v; fsa 1 exactly on 8 .. 13); every value taken before keeps its answer; the
 * follower takes 9 (FSA + SNY) from the leader's handover and the leader's request path takes 8; 0 clears it. */
TEST(stage_noyield_fsa_bit_rides_beside_sny_and_ekp) {
    const int i = fn4::switch_index("stage_noyield");
    REQUIRE(i == (int)fn4::kStageNoyield);
    CHECK(fn4::follower_switch(i));
    std::string e;
    for (int v : { 0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 24, 25, 29 }) CHECK(fn4::check("stage_noyield", v, &e));
    for (int v : { 6, 7, 14, 15, 16, 21, 23, 30, 31, 32, 46, -1, -8, 4096 }) {   /* D160: 40 .. 45 taken now (lever FS1) */
        CHECK(!fn4::check("stage_noyield", v, &e));
        CHECK(e.find("stage_noyield takes 0 (today) or 1") != std::string::npos);
        CHECK(e.find("lever FSA (tp8 loop D154") != std::string::npos);
        CHECK(e.find(": 8 .. 13") != std::string::npos);
        CHECK(e.find(": 24 .. 29") != std::string::npos);
    }
    for (int v = -1; v <= 39; ++v)   /* D160 (lever FS1) adds 40 .. 45 / 56 .. 61: stage_noyield_fs1_* below */
        CHECK_EQ(fn4::stage_noyield_ok(v), (v >= 0 && v <= 5) || (v >= 8 && v <= 13) || (v >= 24 && v <= 29));
    for (int v = 0; v <= 5; ++v) {
        CHECK_EQ(fn4::stage_noyield_fsa(v), 0);                    /* every value taken before: no FSA, the same fields */
        CHECK(!fn4::stage_noyield_fsa_hold(v));
        CHECK_EQ(fn4::stage_noyield_fsa(v + 8), 1);
        CHECK(fn4::stage_noyield_fsa_hold(v + 8));                /* FSA holds the loan at SA's through a stretch of newcomers */
        CHECK_EQ(fn4::stage_noyield_fsa(v + 24), 1);
        CHECK(!fn4::stage_noyield_fsa_hold(v + 24));              /* + 16: the loan regrows between newcomers (today's SA rule) */
        for (int f : { 8, 24 }) {
            CHECK_EQ(fn4::stage_noyield_sny(v + f), fn4::stage_noyield_sny(v));
            CHECK_EQ(fn4::stage_noyield_ekp(v + f), fn4::stage_noyield_ekp(v));
        }
    }
    CHECK_EQ(fn4::stage_noyield_fsa(-1), 0);
    CHECK_EQ(fn4::stage_noyield_fsa(-8), 0);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 11;
    value[(size_t)i] = 9;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);   /* the follower takes FSA + SNY */
    CHECK(skipped.empty());
    (void)fn4::apply_pending(11, sw);
    CHECK_EQ(fn4::stage_noyield(), 9);
    CHECK_EQ(fn4::stage_noyield_fsa(fn4::stage_noyield()), 1);
    CHECK_EQ(fn4::stage_noyield_sny(fn4::stage_noyield()), 1);
    CHECK_EQ(fn4::stage_noyield_ekp(fn4::stage_noyield()), 0);
    CHECK(fn4::state_json().find("\"stage_noyield\": 9") != std::string::npos);
    std::string why;
    CHECK(!fn4::request("stage_noyield", 7, &why));
    CHECK(fn4::request("stage_noyield", 8, &why));   /* the leader's request path: FSA alone */
    (void)fn4::apply_pending(12, sw);
    CHECK_EQ(fn4::stage_noyield(), 8);
    CHECK_EQ(fn4::stage_noyield_sny(fn4::stage_noyield()), 0);
    CHECK(fn4::request("stage_noyield", 0, &why));
    (void)fn4::apply_pending(13, sw);
    CHECK_EQ(fn4::stage_noyield(), 0);
    CHECK_EQ(fn4::stage_noyield_fsa(fn4::stage_noyield()), 0);
}

/* tp8 loop D151 (lever ALH in process, DECODE round 122): arena_hold is switch 133, after stage_noyield, the last; each node's own arena
 * (a follower switch, handed over like stage_noyield: the follower's lever FAL arena; not a scheduler switch); 0 .. 60000 taken, -1 / 60001 refused by name; unset it is 0
 * (today: the start's RADIANCE_ARENA_HOLD_MS, else 2000 ms); the leader's request sets it and 0 clears it. The floor rule
 * (fn4::alh_hold_ns, Engine::arena_tick): H ms for a floor a step whose prompt does not continue set, today's hold for one a continuing
 * prompt set, and today's hold for every floor at 0. */
/* tp8 loop D160 (lever FS1, DECODE round 128): stage_noyield + 32 beside FSA's + 8 = FSA arms a split pass of ONE prompt only:
 * 40 .. 45 and 56 .. 61 taken (FS1 with / without FSA's loan hold), 32 .. 39 / 46 .. 55 / 62+ refused by name (the reason names FS1);
 * every value taken before keeps its answer and its fields; the rule stage_noyield_fsa_takes(v, prompts) is FSA's exactly when the
 * bit is clear and FSA's for one prompt only when it is set; the follower takes 41 from the leader's handover. */
TEST(stage_noyield_fs1_bit_arms_fsa_on_one_prompt_split_passes_only) {
    const int i = fn4::switch_index("stage_noyield");
    REQUIRE(i == (int)fn4::kStageNoyield);
    std::string e;
    for (int v : { 40, 41, 42, 43, 44, 45, 56, 57, 61 }) CHECK(fn4::check("stage_noyield", v, &e));
    for (int v : { 32, 33, 37, 39, 46, 47, 48, 55, 62, 63, 64, 70, 80 }) {   /* D181: 72 / 104 taken now (lever FSK) */
        CHECK(!fn4::check("stage_noyield", v, &e));
        CHECK(e.find("lever FS1, tp8 loop D160") != std::string::npos);
        CHECK(e.find(": 40 .. 45, 56 .. 61") != std::string::npos);
    }
    for (int v = -1; v <= 130; ++v) {
        const auto fsa_v = [](int x) { return (x >= 8 && x <= 13) || (x >= 24 && x <= 29) || (x >= 40 && x <= 45) || (x >= 56 && x <= 61); };
        const bool want = (v >= 0 && v <= 5) || fsa_v(v) || (v >= 64 && fsa_v(v - 64));   /* D181: + 64 with FSA (lever FSK) */
        CHECK_EQ(fn4::stage_noyield_ok(v), want);
    }
    for (int v = 0; v <= 5; ++v) {
        for (int f : { 0, 8, 24 }) {   /* every value taken before: FS1 off, the rule = FSA's bit at every prompt count */
            CHECK(!fn4::stage_noyield_fsa_one(v + f));
            for (int p : { 0, 1, 2, 3, 8 }) CHECK_EQ(fn4::stage_noyield_fsa_takes(v + f, p), fn4::stage_noyield_fsa(v + f) != 0);
        }
        for (int f : { 40, 56 }) {
            CHECK_EQ(fn4::stage_noyield_fsa(v + f), 1);
            CHECK(fn4::stage_noyield_fsa_one(v + f));
            CHECK_EQ(fn4::stage_noyield_fsa_hold(v + f), f == 40);   /* + 16 still drops the hold */
            CHECK_EQ(fn4::stage_noyield_sny(v + f), fn4::stage_noyield_sny(v));
            CHECK_EQ(fn4::stage_noyield_ekp(v + f), fn4::stage_noyield_ekp(v));
            CHECK(fn4::stage_noyield_fsa_takes(v + f, 1));
            CHECK(fn4::stage_noyield_fsa_takes(v + f, 0));
            for (int p : { 2, 3, 8, 32 }) CHECK(!fn4::stage_noyield_fsa_takes(v + f, p));
        }
    }
    CHECK(!fn4::stage_noyield_fsa_one(-1));
    CHECK(!fn4::stage_noyield_fsa_takes(-1, 1));
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 21;
    value[(size_t)i] = 41;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);   /* the follower takes FS1 + SNY */
    CHECK(skipped.empty());
    (void)fn4::apply_pending(21, sw);
    CHECK_EQ(fn4::stage_noyield(), 41);
    CHECK(fn4::stage_noyield_fsa_one(fn4::stage_noyield()));
    CHECK_EQ(fn4::stage_noyield_sny(fn4::stage_noyield()), 1);
    std::string why;
    CHECK(fn4::request("stage_noyield", 40, &why));   /* the leader's request path */
    (void)fn4::apply_pending(22, sw);
    CHECK_EQ(fn4::stage_noyield(), 40);
    CHECK(!fn4::request("stage_noyield", 48, &why));
    CHECK(fn4::request("stage_noyield", 0, &why));
    (void)fn4::apply_pending(23, sw);
    CHECK_EQ(fn4::stage_noyield(), 0);
}

/* tp8 loop D181 (lever FSK, DECODE round 138): stage_noyield + 64 x K (K 1 .. 3) beside FSA's + 8 = FSA's segments copy only the
 * pooled units one of the last K recorded big steps routed: every FSA value + 64 / 128 / 192 taken (72 .. 253), K without FSA
 * (64, 128, 192 + a non-FSA value), K above 3 (256+) and the low fields' bad values refused by name (the reason names FSK); K read
 * apart from every other field (SNY / EKP / FSA / its hold / FS1 / the prompt rule = the base value's); 0 below + 64; the follower
 * takes 104 (FS1 + K 1) from the leader's handover and the leader's request path takes 168. */
TEST(stage_noyield_fsk_pick_rides_beside_fsa_and_fs1) {
    const int i = fn4::switch_index("stage_noyield");
    REQUIRE(i == (int)fn4::kStageNoyield);
    std::string e;
    for (int v : { 72, 73, 77, 88, 104, 109, 120, 125, 136, 168, 200, 232, 253 }) CHECK(fn4::check("stage_noyield", v, &e));
    for (int v : { 64, 65, 69, 70, 71, 80, 96, 128, 129, 134, 192, 193, 254, 255, 256, 264, 4096 }) {
        CHECK(!fn4::check("stage_noyield", v, &e));
        CHECK(e.find("lever FSK, tp8 loop D181") != std::string::npos);
        CHECK(e.find(": 72 .. 253") != std::string::npos);
    }
    const int bases[] = { 8, 9, 13, 24, 29, 40, 41, 45, 56, 61 };
    for (int b : bases) {
        CHECK_EQ(fn4::stage_noyield_fsk(b), 0);   /* every value taken before: no pick */
        for (int k = 1; k <= 3; ++k) {
            const int v = b + 64 * k;
            CHECK(fn4::stage_noyield_ok(v));
            CHECK_EQ(fn4::stage_noyield_fsk(v), k);
            CHECK_EQ(fn4::stage_noyield_fsa(v), 1);
            CHECK_EQ(fn4::stage_noyield_fsa_hold(v), fn4::stage_noyield_fsa_hold(b));
            CHECK_EQ(fn4::stage_noyield_fsa_one(v), fn4::stage_noyield_fsa_one(b));
            CHECK_EQ(fn4::stage_noyield_sny(v), fn4::stage_noyield_sny(b));
            CHECK_EQ(fn4::stage_noyield_ekp(v), fn4::stage_noyield_ekp(b));
            for (int p : { 0, 1, 2, 3, 8 }) CHECK_EQ(fn4::stage_noyield_fsa_takes(v, p), fn4::stage_noyield_fsa_takes(b, p));
        }
    }
    for (int v = -1; v <= 63; ++v) CHECK_EQ(fn4::stage_noyield_fsk(v), 0);
    CHECK_EQ(fn4::stage_noyield_fsk(64), 0);   /* no FSA: no pick (and refused above) */
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 31;
    value[(size_t)i] = 104;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);   /* the follower takes FS1 + K 1 */
    CHECK(skipped.empty());
    (void)fn4::apply_pending(31, sw);
    CHECK_EQ(fn4::stage_noyield(), 104);
    CHECK_EQ(fn4::stage_noyield_fsk(fn4::stage_noyield()), 1);
    CHECK(fn4::stage_noyield_fsa_one(fn4::stage_noyield()));
    std::string why;
    CHECK(fn4::request("stage_noyield", 168, &why));   /* the leader's request path: FS1 + K 2 */
    (void)fn4::apply_pending(32, sw);
    CHECK_EQ(fn4::stage_noyield(), 168);
    CHECK_EQ(fn4::stage_noyield_fsk(fn4::stage_noyield()), 2);
    CHECK(!fn4::request("stage_noyield", 128, &why));
    CHECK(fn4::request("stage_noyield", 0, &why));
    (void)fn4::apply_pending(33, sw);
    CHECK_EQ(fn4::stage_noyield(), 0);
    CHECK_EQ(fn4::stage_noyield_fsk(fn4::stage_noyield()), 0);
}

/* tp8 loop D186 (lever FSW, DECODE round 139): stage_noyield + 256 beside FSK's + 64 x K = the pick arms only an X1-waiting body:
 * every FSK value + 256 taken (328 .. 509), + 256 without FSK (256, 264, 280, 296, 312 = FSA values + 256, 320 = K without FSA + 256)
 * and 512+ refused by name (tp8 loop D179: + 512 is lever PHS's since, on any value -- 512 / 520 / 584 are PHS values now, see
 * stage_noyield_phs_...); every other field read as the base value's; stage_noyield_fsw only above FSK; the follower takes 376
 * (FSK K 1 + FS1 + regrow + FSW) from the leader's handover; RADIANCE_STAGE_NOYIELD's start parse is checked by its range. */
TEST(stage_noyield_fsw_gates_the_fsk_pick_on_x1_waiting_bodies) {
    const int i = fn4::switch_index("stage_noyield");
    REQUIRE(i == (int)fn4::kStageNoyield);
    std::string e;
    for (int v : { 328, 329, 360, 376, 392, 424, 488, 509 }) CHECK(fn4::check("stage_noyield", v, &e));
    for (int v : { 256, 257, 264, 280, 296, 312, 320, 384, 448, 510, 511, 768 }) {
        CHECK(!fn4::check("stage_noyield", v, &e));
        CHECK(e.find("lever FSW, tp8 loop D186") != std::string::npos);
        CHECK(e.find(": 328 .. 509") != std::string::npos);
    }
    for (int v = -1; v <= 1100; ++v) {
        const bool base_ok = v >= 0 && v < 256 && fn4::stage_noyield_ok(v);
        if (v < 256) {
            CHECK(!fn4::stage_noyield_fsw(v));
            continue;
        }
        if (v >= 512) {   /* tp8 loop D179: lever PHS's bit on a valid value below it (stage_noyield_phs_...) */
            CHECK_EQ(fn4::stage_noyield_ok(v), v < 1024 && fn4::stage_noyield_ok(v - 512));
            continue;
        }
        const int b = v - 256;
        const bool want = v < 512 && b >= 0 && fn4::stage_noyield_ok(b) && fn4::stage_noyield_fsk(b) > 0;
        CHECK_EQ(fn4::stage_noyield_ok(v), want);
        (void)base_ok;
        if (!want) continue;
        CHECK(fn4::stage_noyield_fsw(v));
        CHECK_EQ(fn4::stage_noyield_fsk(v), fn4::stage_noyield_fsk(b));
        CHECK_EQ(fn4::stage_noyield_fsa(v), fn4::stage_noyield_fsa(b));
        CHECK_EQ(fn4::stage_noyield_fsa_hold(v), fn4::stage_noyield_fsa_hold(b));
        CHECK_EQ(fn4::stage_noyield_fsa_one(v), fn4::stage_noyield_fsa_one(b));
        CHECK_EQ(fn4::stage_noyield_sny(v), fn4::stage_noyield_sny(b));
        CHECK_EQ(fn4::stage_noyield_ekp(v), fn4::stage_noyield_ekp(b));
        for (int p : { 0, 1, 2, 3, 8 }) CHECK_EQ(fn4::stage_noyield_fsa_takes(v, p), fn4::stage_noyield_fsa_takes(b, p));
    }
    for (int v : { 72, 104, 120, 168, 253 }) CHECK(!fn4::stage_noyield_fsw(v));   /* FSK without the bit: every body armed */
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 41;
    value[(size_t)i] = 376;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);   /* the follower takes FSW */
    CHECK(skipped.empty());
    (void)fn4::apply_pending(41, sw);
    CHECK_EQ(fn4::stage_noyield(), 376);
    CHECK(fn4::stage_noyield_fsw(fn4::stage_noyield()));
    CHECK_EQ(fn4::stage_noyield_fsk(fn4::stage_noyield()), 1);
    CHECK(!fn4::stage_noyield_fsa_hold(fn4::stage_noyield()));
    std::string why;
    CHECK(!fn4::request("stage_noyield", 320, &why));
    CHECK(fn4::request("stage_noyield", 0, &why));
    (void)fn4::apply_pending(42, sw);
    CHECK_EQ(fn4::stage_noyield(), 0);
    CHECK(!fn4::stage_noyield_fsw(fn4::stage_noyield()));
}

/* tp8 loop D179 (lever PHS, DECODE round 145): stage_noyield + 512 on any valid value = a pipeline LEADER pre-staging a BGH-held
 * newcomer's head (512 .. 1021); an invalid base + 512 and 1024+ refused by name; stage_noyield_phs only with the bit; every other
 * field read as the base value's; the follower takes 512 from the leader's handover (and ignores it: phs_on() is a leader's); 0 clears. */
TEST(stage_noyield_phs_is_bit_512_on_any_valid_value_and_the_follower_takes_it) {
    const int i = fn4::switch_index("stage_noyield");
    REQUIRE(i == (int)fn4::kStageNoyield);
    std::string e;
    for (int v : { 512, 513, 515, 517, 520, 525, 536, 552, 584, 616, 680, 744, 840, 1021 }) CHECK(fn4::check("stage_noyield", v, &e));
    for (int v : { 518, 519, 768, 769, 776, 832, 1022, 1023, 1024, 1536, 4096 }) {
        CHECK(!fn4::check("stage_noyield", v, &e));
        CHECK(e.find("lever PHS, tp8 loop D179") != std::string::npos);
        CHECK(e.find("512 .. 1021") != std::string::npos);
    }
    for (int v = -1; v < 512; ++v) CHECK(!fn4::stage_noyield_phs(v));
    for (int v = 512; v < 1100; ++v) {
        const int b = v - 512;
        CHECK_EQ(fn4::stage_noyield_ok(v), v < 1024 && fn4::stage_noyield_ok(b));
        if (!fn4::stage_noyield_ok(v)) continue;
        CHECK(fn4::stage_noyield_phs(v));
        CHECK_EQ(fn4::stage_noyield_sny(v), fn4::stage_noyield_sny(b));
        CHECK_EQ(fn4::stage_noyield_ekp(v), fn4::stage_noyield_ekp(b));
        CHECK_EQ(fn4::stage_noyield_fsa(v), fn4::stage_noyield_fsa(b));
        CHECK_EQ(fn4::stage_noyield_fsa_hold(v), fn4::stage_noyield_fsa_hold(b));
        CHECK_EQ(fn4::stage_noyield_fsa_one(v), fn4::stage_noyield_fsa_one(b));
        CHECK_EQ(fn4::stage_noyield_fsk(v), fn4::stage_noyield_fsk(b));
        CHECK_EQ(fn4::stage_noyield_fsw(v), fn4::stage_noyield_fsw(b));
        for (int p : { 0, 1, 2, 3, 8 }) CHECK_EQ(fn4::stage_noyield_fsa_takes(v, p), fn4::stage_noyield_fsa_takes(b, p));
    }
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 51;
    value[(size_t)i] = 512;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);   /* the follower takes PHS */
    CHECK(skipped.empty());
    (void)fn4::apply_pending(51, sw);
    CHECK_EQ(fn4::stage_noyield(), 512);
    CHECK(fn4::stage_noyield_phs(fn4::stage_noyield()));
    CHECK_EQ(fn4::stage_noyield_sny(fn4::stage_noyield()), 0);   /* SNY's link rule untouched */
    CHECK_EQ(fn4::stage_noyield_ekp(fn4::stage_noyield()), 0);
    CHECK_EQ(fn4::stage_noyield_fsa(fn4::stage_noyield()), 0);
    std::string why;
    CHECK(!fn4::request("stage_noyield", 1024, &why));
    CHECK(fn4::request("stage_noyield", 0, &why));
    (void)fn4::apply_pending(52, sw);
    CHECK_EQ(fn4::stage_noyield(), 0);
    CHECK(!fn4::stage_noyield_phs(fn4::stage_noyield()));
}

TEST(arena_hold_follows_the_leaders_request_after_stage_noyield_and_its_floor_rule) {
    const int i = fn4::switch_index("arena_hold");
    REQUIRE(i == (int)fn4::kArenaHold);
    CHECK_EQ(i, 133);
    CHECK_EQ(i, (int)fn4::kStageNoyield + 1);
    CHECK_EQ(i + 4, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "arena_hold");
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    std::string e;
    for (int v : { 0, 1, 100, 300, 2000, 60000 }) CHECK(fn4::check("arena_hold", v, &e));
    for (int v : { -1, 60001, 1 << 30 }) {
        CHECK(!fn4::check("arena_hold", v, &e));
        CHECK(e.find("arena_hold takes 0 (today") != std::string::npos);
        CHECK(e.find("lever ALH") != std::string::npos);
    }
    REQUIRE(std::getenv("RADIANCE_ARENA_ALH_MS") == nullptr);
    CHECK(fn4::check("bogus_arena_hold", 1, &e) == false);
    CHECK(e.find("arena_hold") != std::string::npos);   /* the unknown-switch reason lists it */
    CHECK_EQ(fn4::arena_hold(), 0);
    /* the floor rule: today's hold unless the switch is set and the floor's step's prompt does not continue */
    const uint64_t today = 2000ull * 1000000ull;
    for (int sw : { 0, 1, 100, 60000 })
        for (int more = 0; more < 2; ++more) {
            const uint64_t want = sw > 0 && !more ? (uint64_t)sw * 1000000ull : today;
            CHECK_EQ(fn4::alh_hold_ns(sw, more != 0, today), want);
        }
    CHECK_EQ(fn4::alh_hold_ns(-1, false, today), today);      /* unset reads as 0 */
    CHECK_EQ(fn4::alh_hold_ns(60001, false, today), today);   /* never past the range */
    CHECK_EQ(fn4::alh_hold_ns(100, false, 7), (uint64_t)100000000ull);   /* the start's hold plays no part once set */
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 1;
    value[(size_t)i] = 100;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);   /* the follower takes it */
    CHECK(skipped.empty());
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::arena_hold(), 100);
    count[(size_t)i] = 2;
    value[(size_t)i] = 0;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::arena_hold(), 0);
    std::string why;
    CHECK(fn4::request("arena_hold", 100, &why));   /* the leader's request path */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::arena_hold(), 100);
    CHECK_EQ(fn4::value(i), 100);
    CHECK(fn4::state_json().find("\"arena_hold\": 100") != std::string::npos);
    CHECK(!fn4::request("arena_hold", 60001, &why));
    CHECK_EQ(fn4::arena_hold(), 100);
    CHECK(fn4::request("arena_hold", 0, &why));
    (void)fn4::apply_pending(4, sw);
    CHECK_EQ(fn4::arena_hold(), 0);
}


/* tp8 loop D172 (lever BRP, DECODE round 134): arena_hold = H + 100000 x B -- 100000 .. 160000 taken (B 1 with H 0 .. 60000), 60001 ..
 * 99999 and 160001+ refused by name (the reason names lever BRP), every value taken before (0 .. 60000) keeps its answer; arena_hold_ms
 * is the hold the floor rule reads (so 100300 holds 300 ms, 100000 today's), arena_hold_brp the follower's rung bit; the follower
 * takes 100300 from the leader's handover and goes back to 300 / 0 the same way. */
TEST(arena_hold_carries_lever_brps_plus_100000_beside_the_alh_hold_to_the_follower) {
    const int i = fn4::switch_index("arena_hold");
    REQUIRE(i == (int)fn4::kArenaHold);
    std::string e;
    for (int v : { 0, 1, 300, 60000, 100000, 100001, 100300, 160000, 200000, 200300, 260000, 300000, 360000 })
        CHECK(fn4::check("arena_hold", v, &e));
    for (int v : { -1, 60001, 99999, 160001, 199999, 260001, 360001, 400000, 1 << 30 }) {
        CHECK(!fn4::check("arena_hold", v, &e));
        CHECK(e.find("arena_hold takes 0 (today") != std::string::npos);
        CHECK(e.find("lever BRP (tp8 loop D172") != std::string::npos);
    }
    for (int v : { 0, 1, 300, 60000 }) {
        CHECK_EQ(fn4::arena_hold_ms(v), v);
        CHECK(!fn4::arena_hold_brp(v));
        CHECK_EQ(fn4::arena_hold_ms(v + fn4::kArenaHoldBrp), v);
        CHECK(fn4::arena_hold_brp(v + fn4::kArenaHoldBrp));
    }
    CHECK_EQ(fn4::arena_hold_ms(-1), 0);
    CHECK(!fn4::arena_hold_brp(-1));
    CHECK(!fn4::arena_hold_brp(160001));
    /* tp8 loop D173 (lever BRL): + 200000 = the leader's bit, + 300000 both; each its own */
    CHECK(!fn4::arena_hold_brp(200000));
    CHECK(fn4::arena_hold_brl(200000));
    CHECK(fn4::arena_hold_brl(260000));
    CHECK(fn4::arena_hold_brp(300300) && fn4::arena_hold_brl(300300));
    CHECK_EQ(fn4::arena_hold_ms(300300), 300);
    CHECK_EQ(fn4::arena_hold_ms(200000), 0);
    for (int v : { 0, 300, 60000, 100000, 160000 }) CHECK(!fn4::arena_hold_brl(v));
    CHECK(!fn4::arena_hold_brl(400000));
    CHECK(!fn4::arena_hold_brl(260001));
    CHECK(e.find("lever BRL (tp8 loop D173") != std::string::npos);   /* the last refusal's reason names it */
    /* the floor rule reads the hold part: 100300 = 300 ms, 100000 = today's hold */
    const uint64_t today = 2000ull * 1000000ull;
    CHECK_EQ(fn4::alh_hold_ns(fn4::arena_hold_ms(100300), false, today), (uint64_t)300000000ull);
    CHECK_EQ(fn4::alh_hold_ns(fn4::arena_hold_ms(100000), false, today), today);
    CHECK_EQ(fn4::alh_hold_ns(fn4::arena_hold_ms(100300), true, today), today);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 11;
    value[(size_t)i] = 100300;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);   /* the follower takes it */
    CHECK(skipped.empty());
    (void)fn4::apply_pending(11, sw);
    CHECK_EQ(fn4::arena_hold(), 100300);
    CHECK(fn4::arena_hold_brp(fn4::arena_hold()));
    CHECK_EQ(fn4::arena_hold_ms(fn4::arena_hold()), 300);
    count[(size_t)i] = 12;
    value[(size_t)i] = 300;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(12, sw);
    CHECK_EQ(fn4::arena_hold(), 300);
    CHECK(!fn4::arena_hold_brp(fn4::arena_hold()));
    std::string why;
    CHECK(fn4::request("arena_hold", 100000, &why));   /* the leader's request path */
    (void)fn4::apply_pending(13, sw);
    CHECK_EQ(fn4::arena_hold(), 100000);
    CHECK(fn4::state_json().find("\"arena_hold\": 100000") != std::string::npos);
    CHECK(!fn4::request("arena_hold", 160001, &why));
    CHECK_EQ(fn4::arena_hold(), 100000);
    CHECK(fn4::request("arena_hold", 0, &why));
    (void)fn4::apply_pending(14, sw);
    CHECK_EQ(fn4::arena_hold(), 0);
}

/* PREFILL TEAM 1126 build round 2 (levers PWD / PTU in process): pp_prb_x is switch 134 (PREFILL round 112: after arena_hold, 133), the last; each node's
 * own (a follower switch, not a scheduler-owned one); 0 .. 4095 taken (PREFILL round 112: bits 8 PEL / 16 TFL; round 113: bit 32 FPIE, 64 / 128 / 256 FEL;
 * round 114: 512 IFL, 1024 / 2048 FRL; PREFILL round 115: 4096 FLH; PREFILL round 116: 0 .. 16383, 8192 PSS; round 117: 16384 PFR; round 118: 0 .. 65535,
 * 32768 SSO; round 119: 0 .. 262143, 65536 HLE, 131072 RGH; round 120: 262144 LIR; round 122: 0 .. 1048575, 524288 VHI; round 123: 0 .. 2097151,
 * 1048576 RKL; round 124: 0 .. 8388607, 2097152 RKR, 4194304 FLIR; round 126: 0 .. 16777215, 8388608 RKG; round 127: 0 .. 33554431, 16777216 BVD; round 128: 0 .. 67108863, 33554432 LRL; DECODE round 147: 0 .. 2147483647, + 67108864 x K PLG, + 1073741824 PLG-L with K), -1 and PLG-L without K refused by name; unset it is the start's RADIANCE_PP_PRB_X
 * (unset here: 0); the leader's request sets it, the follower takes it, 0 clears it. */
TEST(pp_prb_x_follows_the_leaders_request_after_arena_hold) {
    const int i = fn4::switch_index("pp_prb_x");
    REQUIRE(i == (int)fn4::kPpPrbX);
    CHECK_EQ(i, 134);
    CHECK_EQ(i, (int)fn4::kArenaHold + 1);
    CHECK_EQ(i + 3, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "pp_prb_x");
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    REQUIRE(std::getenv("RADIANCE_PP_PRB_X") == nullptr);
    std::string e;
    for (int v : { 0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 27, 31 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r112: + 8 PEL, 16 TFL */
    for (int v : { 32, 35, 59, 63 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r113: + 32 FPIE (the stack's 27 + 32 = 59) */
    for (int v : { 64, 91, 123, 128, 219, 251, 255, 256, 507, 511 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* + 64 FEL, 128 its fill, 256 armed too (27 + 64 = 91, + 32 = 123, + 128 = 251, + 256 = 507) */
    for (int v : { 512, 571, 1019, 1023 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r114: + 512 IFL (59 + 512 = 571) */
    for (int v : { 1024, 1147, 1403, 1915, 2047 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* + 1024 FRL (59 + 64 + 1024 = 1147, + 256 = 1403, + 512 = 1915) */
    for (int v : { 2048, 3451, 3963, 4095 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* + 2048 FRL's armed cone (1403 + 2048 = 3451, + 512 = 3963) */
    for (int v : { 4096, 6011, 8059, 8191 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r115: + 4096 FLH (1915 + 4096 = 6011, 3963 + 4096 = 8059) */
    for (int v : { 8192, 8763, 14203, 16383 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r116: + 8192 PSS (571 + 8192 = 8763, 6011 + 8192 = 14203) */
    for (int v : { 16384, 16955, 25147, 32767 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r117: + 16384 PFR (571 + 16384 = 16955, + 8192 = 25147) */
    for (int v : { 32768, 33339, 49723, 65535 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r118: + 32768 SSO (571 + 32768 = 33339, + 16384 = 49723) */
    for (int v : { 65536, 71547, 104315, 120699, 131071 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r119: + 65536 HLE (6011 + 65536 = 71547, 38779 + 65536 = 104315, 55163 + 65536 = 120699) */
    for (int v : { 131072, 137083, 202619, 251771, 262143 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* + 131072 RGH (6011 + 131072 = 137083, 71547 + 131072 = 202619, 120699 + 131072 = 251771) */
    for (int v : { 262144, 268155, 399227, 464763, 513915, 524287 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r120: + 262144 LIR (6011 + 262144 = 268155, 137083 + 262144 = 399227, 202619 + 262144 = 464763, 251771 + 262144 = 513915) */
    for (int v : { 524288, 530299, 1021819, 1038203, 1048575 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r122: + 524288 VHI (6011 + 524288 = 530299, 497531 + 524288 = 1021819, 513915 + 524288 = 1038203) */
    for (int v : { 1048576, 1054587, 1546107, 1562491, 2070395, 2086779, 2097151 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r123: + 1048576 RKL (6011 + RKL = 1054587, 497531 + RKL = 1546107, 513915 + RKL = 1562491, 1021819 + RKL = 2070395, 1038203 + RKL = 2086779) */
    for (int v : { 2097152, 3643259, 4167547, 4194303 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r124: + 2097152 RKR (1546107 + RKR = 3643259, 2070395 + RKR = 4167547) */
    for (int v : { 4194304, 4691835, 8361851, 8388607 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r124: + 4194304 FLIR (497531 + FLIR = 4691835, 4167547 + FLIR = 8361851) */
    for (int v : { 8388608, 12031867, 12556155, 14129019, 16226171, 16750459, 16777215 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r126: + 8388608 RKG (497531 + RKL + RKR + RKG = 12031867, 4167547 + RKG = 12556155, 5740411 + RKG = 14129019 (no RKR: RKG does nothing), 5740411 + RKR + RKG = 16226171, Z 8361851 + RKG = 16750459) */
    for (int v : { 16777216, 23041915, 33554431 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r127: + 16777216 BVD (F 6264699 + BVD = 23041915) */
    for (int v : { 33554432, 56596347, 67108863 }) CHECK(fn4::check("pp_prb_x", v, &e));   /* PREFILL r128: + 33554432 LRL (23041915 + LRL = 56596347) */
    /* DECODE r147 (tp8 loop D203, lever PLG): + 67108864 x K, K 1 .. 15 (23041915 + K 1 = 90150779, 56596347 + K 15 = 1063229307), + 1073741824 with K
     * (PLG-L: 67108864 + 1073741824 = 1140850688, 23041915 + K 1 + L = 1163892603, everything = 2147483647) */
    for (int v : { 67108864, 90150779, 134217728, 201326592, 1006632960, 1063229307, 1073741823, 1140850688, 1163892603, 2147483647 })
        CHECK(fn4::check("pp_prb_x", v, &e));
    for (int v : { -1, 1073741824, 1073741825, 1107296255, 1096783739 }) {   /* PLG-L's bit without K (1096783739 = 23041915 + 1073741824) */
        CHECK(!fn4::check("pp_prb_x", v, &e));
        CHECK(e.find("pp_prb_x takes 0 (today) .. 2147483647, bits: 1 (lever PWD") != std::string::npos);
        CHECK(e.find("+ 67108864 x K, K 1 .. 15 (lever PLG on the leader, tp8 loop D203: PRB's body enters -- ENTER, PIE's adopt -- only while at most 2 x (K - 1) running requests decode") != std::string::npos);
        CHECK(e.find("+ 1073741824 with K (PLG-L: a held body also leaves at a body release while more than 2 x (K - 1) + 2 requests decode)") != std::string::npos);
        CHECK(e.find("33554432 (lever LRL on the leader with PEL, tp8 loop P163 (e): the prompt's last head rolls PEL's leave + TFL's fill") != std::string::npos);
        CHECK(e.find("16777216 (lever BVD on the follower, tp8 loop P170: a cold's last pass that is a tail band pass under FEL / FRL restores the band layers' victims behind the pass") != std::string::npos);
        CHECK(e.find("8388608 (lever RKG on the follower with RKR, tp8 loop P169: RKR's loan growth only while the prompt has had no RKL fallback") != std::string::npos);
        CHECK(e.find("4194304 (lever FLIR on the follower, tp8 loop P165: at FPIE's idle entry the arena loan is recalled to 0 before IFL's step") != std::string::npos);
        CHECK(e.find("2097152 (lever RKR on the follower with RKL, tp8 loop P164: such a kept pass whose rows fit a RADIANCE_PP_ARENA_RUNGS_HIGH rung") != std::string::npos);
        CHECK(e.find("1048576 (lever RKL on the follower, tp8 loop P162: a full-plan pass the prefill stager would stage nothing in keeps the ring") != std::string::npos);
        CHECK(e.find("524288 (lever VHI on the follower, tp8 loop P161: PRB's entry and top-ups take their victims from the highest") != std::string::npos);
        CHECK(e.find("262144 (lever LIR on the leader, tp8 loop P153: at PIE's idle entry the arena's loan is recalled to 0") != std::string::npos);
        CHECK(e.find("131072 (lever RGH on the leader, tp8 loop P152: the activation arena's loan does not regrow") != std::string::npos);
        CHECK(e.find("65536 (lever HLE on the leader, tp8 loop P150: a head part's prefill stager walks only") != std::string::npos);
        CHECK(e.find("32768 (lever SSO on the leader, tp8 loop P148: RADIANCE_PP_SPAN_SHORT acts as 0") != std::string::npos);
        CHECK(e.find("16384 (lever PFR on the leader") != std::string::npos);
        CHECK(e.find("8192 (lever PSS: each node's PRB swaps copy on a transfer stream of their own") != std::string::npos);
        CHECK(e.find("4096 (with 64: lever FLH") != std::string::npos);
        CHECK(e.find("32 (lever FPIE on the follower") != std::string::npos);
        CHECK(e.find("64 (lever FEL on the follower") != std::string::npos);
        CHECK(e.find("512 (lever IFL on the follower") != std::string::npos);
        CHECK(e.find("1024 (with 64: lever FRL") != std::string::npos);
        CHECK(e.find("2048 (with 1024 and 256") != std::string::npos);
    }
    CHECK(fn4::check("bogus_pp_prb_x", 1, &e) == false);
    CHECK(e.find("pp_prb_x") != std::string::npos);   /* the unknown-switch reason lists it */
    CHECK_EQ(fn4::pp_prb_x(), 0);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 1;
    value[(size_t)i] = 3;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);   /* the follower takes it */
    CHECK(skipped.empty());
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::pp_prb_x(), 3);
    CHECK_EQ(fn4::value(i), 3);
    CHECK(fn4::state_json().find("\"pp_prb_x\": 3") != std::string::npos);
    count[(size_t)i] = 2;
    value[(size_t)i] = 0;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::pp_prb_x(), 0);
    std::string why;
    CHECK(fn4::request("pp_prb_x", 1, &why));   /* the leader's request path */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x(), 1);
    CHECK(!fn4::request("pp_prb_x", 1073741824, &why));   /* DECODE r147: PLG-L without K (67108864 alone is PLG K 1 now) */
    CHECK(fn4::request("pp_prb_x", 1163892603, &why));    /* DECODE r147: F + BVD + PLG K 1 + PLG-L, the leader's request */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x(), 1163892603);
    CHECK_EQ(plg_k(fn4::pp_prb_x()), 1);
    CHECK_EQ(plg_bound(fn4::pp_prb_x()), 0);
    CHECK(fn4::request("pp_prb_x", 56596347, &why));   /* PREFILL r128: F + BVD + LRL (33554432), the leader's request */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x(), 56596347);
    CHECK_EQ(fn4::pp_prb_x() & 33554432, 33554432);
    CHECK(fn4::request("pp_prb_x", 23041915, &why));   /* PREFILL r127: F 6264699 + BVD (16777216), the leader's request */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x(), 23041915);
    CHECK_EQ(fn4::pp_prb_x() & 16777216, 16777216);
    CHECK(fn4::request("pp_prb_x", 16750459, &why));   /* PREFILL r126: 8361851 + RKG (8388608), the leader's request */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x(), 16750459);
    CHECK_EQ(fn4::pp_prb_x() & 8388608, 8388608);
    CHECK(fn4::request("pp_prb_x", 8361851, &why));   /* PREFILL r124: 4167547 + FLIR (4194304), the leader's request */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x(), 8361851);
    CHECK_EQ(fn4::pp_prb_x() & 4194304, 4194304);
    CHECK(fn4::request("pp_prb_x", 4167547, &why));   /* PREFILL r124: milestone 6's 497531 + VHI + RKL + RKR (2097152), the leader's request */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x(), 4167547);
    CHECK_EQ(fn4::pp_prb_x() & 2097152, 2097152);
    count[(size_t)i] = 9;
    value[(size_t)i] = 3643259;   /* 497531 + RKL + RKR: the follower takes the leader's RKR request (RKR is the follower's) */
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(4, sw);
    CHECK_EQ(fn4::pp_prb_x(), 3643259);
    CHECK(fn4::request("pp_prb_x", 1546107, &why));   /* PREFILL r123: milestone 6's 497531 + RKL (1048576), the leader's request */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x(), 1546107);
    CHECK_EQ(fn4::pp_prb_x() & 1048576, 1048576);
    count[(size_t)i] = 7;
    value[(size_t)i] = 2086779;   /* 513915 + VHI + RKL: the follower takes the leader's RKL request (RKL is the follower's) */
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(4, sw);
    CHECK_EQ(fn4::pp_prb_x(), 2086779);
    CHECK(fn4::request("pp_prb_x", 1021819, &why));   /* PREFILL r122: 6011 + SSO + HLE + RGH + LIR + VHI (524288), the leader's request */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x(), 1021819);
    CHECK_EQ(fn4::pp_prb_x() & 524288, 524288);
    count[(size_t)i] = 3;
    value[(size_t)i] = 1038203;   /* + PFR: the follower takes the leader's VHI request (VHI is the follower's) */
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(4, sw);
    CHECK_EQ(fn4::pp_prb_x(), 1038203);
    CHECK(fn4::request("pp_prb_x", 464763, &why));   /* PREFILL r120: 6011 + HLE + RGH + LIR (262144), the leader's */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x() & 262144, 262144);
    CHECK_EQ(fn4::pp_prb_x() & 131072, 131072);
    CHECK(fn4::request("pp_prb_x", 202619, &why));   /* PREFILL r119: 6011 + HLE (65536) + RGH (131072), the leader's */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x() & 131072, 131072);
    CHECK(fn4::request("pp_prb_x", 71547, &why));   /* PREFILL r119: 6011 + HLE (65536, the leader's) */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x() & 65536, 65536);
    CHECK_EQ(fn4::pp_prb_x() & 4096, 4096);
    CHECK(fn4::request("pp_prb_x", 33339, &why));   /* PREFILL r118: 571 + SSO (32768, the leader's) */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x() & 32768, 32768);
    CHECK(fn4::request("pp_prb_x", 16955, &why));   /* PREFILL r117: 571 + PFR (16384, the leader's) */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x() & 16384, 16384);
    CHECK(fn4::request("pp_prb_x", 6011, &why));   /* PREFILL r115: FRL + FLH, the follower's */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x() & 4096, 4096);
    CHECK(fn4::request("pp_prb_x", 8763, &why));   /* PREFILL r116: 571 + PSS (8192, each node's own) */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_prb_x() & 8192, 8192);
    CHECK(fn4::request("pp_prb_x", 59, &why));   /* PREFILL r113: the stack's 27 + FPIE (32, the follower's) */
    (void)fn4::apply_pending(4, sw);
    CHECK_EQ(fn4::pp_prb_x(), 59);
    CHECK_EQ(fn4::pp_prb_x() & 32, 32);
    CHECK(fn4::request("pp_prb_x", 507, &why));   /* + FEL with the cone fill, armed passes too (64 + 128 + 256, the follower's) */
    (void)fn4::apply_pending(5, sw);
    CHECK_EQ(fn4::pp_prb_x(), 507);
    CHECK(fn4::request("pp_prb_x", 571, &why));   /* PREFILL r114: 59 + IFL (512, the follower's) */
    (void)fn4::apply_pending(6, sw);
    CHECK_EQ(fn4::pp_prb_x(), 571);
    CHECK_EQ(fn4::pp_prb_x() & 512, 512);
    CHECK(fn4::request("pp_prb_x", 24, &why));   /* PEL + TFL in process (the leader's; a follower ignores 8 / 16) */
    (void)fn4::apply_pending(7, sw);
    CHECK_EQ(fn4::pp_prb_x(), 24);
    CHECK(fn4::request("pp_prb_x", 7, &why));
    (void)fn4::apply_pending(8, sw);
    CHECK_EQ(fn4::pp_prb_x(), 7);
    CHECK(fn4::request("pp_prb_x", 0, &why));
    (void)fn4::apply_pending(9, sw);
    CHECK_EQ(fn4::pp_prb_x(), 0);
}

/* tp8 loop D156 (lever XSK in process, DECODE round 125): pp_xo_skip is switch 135, after pp_prb_x, the last; each node's own prefetch /
 * staging calls (a follower switch, not a scheduler switch); 0 .. 3 taken, 4 / -1 refused by name; unset it is 0 (today); the
 * follower takes the leader's value and 0 clears it. tp8 loop D158: 4 .. 7; tp8 loop D171 (lever FSB): + 8 x K, 8 .. 127 taken,
 * 128 refused by name, the budget 16 x K units a rank a gap, the follower takes it. tp8 loop D176 (lever FSP): + 256 x J, 256 .. 2047 taken,
 * 2048 refused naming FSP, 64 x J units a rank a body beside FSB's budget, the follower takes it. */
TEST(pp_xo_skip_follows_the_leaders_request_after_pp_prb_x) {
    const int i = fn4::switch_index("pp_xo_skip");
    REQUIRE(i == (int)fn4::kPpXoSkip);
    CHECK_EQ(i, 135);
    CHECK_EQ(i, (int)fn4::kPpPrbX + 1);
    CHECK_EQ(i + 2, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "pp_xo_skip");
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    REQUIRE(std::getenv("RADIANCE_PP_XO_SKIP") == nullptr);
    std::string e;
    for (int v : { 0, 1, 2, 3, 4, 5, 6, 7 }) CHECK(fn4::check("pp_xo_skip", v, &e));   /* 4 .. 7: tp8 loop D158 (bit 4) */
    for (int v : { 8, 15, 64, 72, 127 }) CHECK(fn4::check("pp_xo_skip", v, &e));       /* + 8 x K: tp8 loop D171 (lever FSB) */
    for (int v : { 128, 136, 160, 255 }) CHECK(fn4::check("pp_xo_skip", v, &e));      /* + 128: FSB at the gap's first pass */
    for (int v : { 256, 300, 416, 1024, 1184, 2047 }) CHECK(fn4::check("pp_xo_skip", v, &e));   /* + 256 x J: tp8 loop D176 (FSP) */
    for (int v : { 2048, 4096, -1, 65535 }) {
        CHECK(!fn4::check("pp_xo_skip", v, &e));
        CHECK(e.find("pp_xo_skip takes 0 (today) .. 7, bits: 1 (lever XSK, tp8 loop D156") != std::string::npos);
        CHECK(e.find("2 (the expert prefetch") != std::string::npos);
        CHECK(e.find("4 (tp8 loop D158: XO's gate_up copy job ends at the next 64 KiB") != std::string::npos);
        CHECK(e.find("each + 8 x K, K 1 .. 15 (8 .. 127; lever FSB, tp8 loop D171") != std::string::npos);
        CHECK(e.find("each + 256 x J, J 1 .. 7 (256 .. 2047; lever FSP, tp8 loop D176") != std::string::npos);
    }
    /* tp8 loop D176 (lever FSP): 64 x J units a rank a body, beside FSB's K, its + 128 and the low bits */
    CHECK_EQ(fn4::pp_xo_skip_fsp(255), 0);
    CHECK_EQ(fn4::pp_xo_skip_fsp_units(255), 0);
    CHECK_EQ(fn4::pp_xo_skip_fsp(256), 1);
    CHECK_EQ(fn4::pp_xo_skip_fsp_units(256), 64);
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(256), 0);      /* FSP alone: no FSB budget */
    CHECK_EQ(fn4::pp_xo_skip_fsp_units(416), 64);     /* 416 = 256 + P4 {160} */
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(416), 64);
    CHECK(fn4::pp_xo_skip_fsb_at_pass(416));
    CHECK_EQ(fn4::pp_xo_skip_fsp_units(1184), 256);   /* 1184 = 4 x 256 + P4 */
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(1184), 64);
    CHECK(fn4::pp_xo_skip_fsb_at_pass(1184));
    CHECK_EQ(fn4::pp_xo_skip_fsp_units(2047), 448);
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(2047), 240);
    CHECK_EQ(2047 & 7, 7);
    CHECK_EQ(fn4::pp_xo_skip_fsp_units(2048), 0);     /* refused values carry no budget */
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(2048), 0);
    CHECK_EQ(fn4::pp_xo_skip_fsp_units(-256), 0);
    /* tp8 loop D171 (lever FSB): the budget is 16 x K units a rank a gap; the low bits keep their meaning beside it */
    CHECK_EQ(fn4::pp_xo_skip_fsb(7), 0);
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(7), 0);
    CHECK_EQ(fn4::pp_xo_skip_fsb(8), 1);
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(8), 16);
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(64), 128);
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(73), 144);
    CHECK_EQ(73 & 1, 1);                               /* 73 = XO off + FSB 9 */
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(127), 240);
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(128), 0);      /* + 128 alone: no budget */
    CHECK(!fn4::pp_xo_skip_fsb_at_pass(128));
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(160), 64);     /* + 128 + 8 x 4: 64 units, at the gap's first pass */
    CHECK(fn4::pp_xo_skip_fsb_at_pass(160));
    CHECK(!fn4::pp_xo_skip_fsb_at_pass(32));
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(255), 240);
    CHECK_EQ(161 & 1, 1);                             /* the low bits beside it */
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(-8), 0);       /* refused values carry no budget */
    CHECK(fn4::check("bogus_pp_xo_skip", 1, &e) == false);
    CHECK(e.find("pp_xo_skip") != std::string::npos);   /* the unknown-switch reason lists it */
    CHECK_EQ(fn4::pp_xo_skip(), 0);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 1;
    value[(size_t)i] = 3;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);   /* the follower takes it */
    CHECK(skipped.empty());
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::pp_xo_skip(), 3);
    CHECK(fn4::state_json().find("\"pp_xo_skip\": 3") != std::string::npos);
    std::string why;
    CHECK(!fn4::request("pp_xo_skip", 2048, &why));
    CHECK(fn4::request("pp_xo_skip", 1, &why));   /* the leader's request path: XO's staging alone */
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::pp_xo_skip(), 1);
    CHECK(fn4::request("pp_xo_skip", 4, &why));   /* tp8 loop D158: XO on, its gate_up job cut at 64 KiB */
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::pp_xo_skip(), 4);
    CHECK_EQ(fn4::pp_xo_skip() & 1, 0);            /* XO stages (bit 1 clear) */
    CHECK(fn4::request("pp_xo_skip", 32, &why));   /* tp8 loop D171: lever FSB at 64 units a rank a gap, XO as before */
    (void)fn4::apply_pending(5, sw);
    CHECK_EQ(fn4::pp_xo_skip(), 32);
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(fn4::pp_xo_skip()), 64);
    CHECK_EQ(fn4::pp_xo_skip() & 7, 0);
    count[(size_t)i] = 2;   /* the follower takes the leader's FSB value too */
    value[(size_t)i] = 75;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(6, sw);
    CHECK_EQ(fn4::pp_xo_skip(), 75);
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(fn4::pp_xo_skip()), 144);
    count[(size_t)i] = 3;   /* tp8 loop D176: the follower takes the leader's FSP value (FSP + P4) */
    value[(size_t)i] = 1184;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(skipped.empty());
    (void)fn4::apply_pending(7, sw);
    CHECK_EQ(fn4::pp_xo_skip(), 1184);
    CHECK_EQ(fn4::pp_xo_skip_fsp_units(fn4::pp_xo_skip()), 256);
    CHECK_EQ(fn4::pp_xo_skip_fsb_units(fn4::pp_xo_skip()), 64);
    CHECK(fn4::request("pp_xo_skip", 0, &why));
    (void)fn4::apply_pending(8, sw);
    CHECK_EQ(fn4::pp_xo_skip(), 0);
}

/* dev1129 XPF (lever XKP, 29.11.): xpf_klist is switch 136, after pp_xo_skip, the last; each node's own (a follower switch: the
 * follower takes the leader's request); 0 .. 127 taken (bits 1 / 2 / 4 = the stager's / PRB + FSB swaps' / heat moves' copy
 * lists as link-copy kernels, + 8 x (W - 1) workgroups a copy), 128 / -1 / 1000 refused by name; the helpers split it. */
TEST(xpf_klist_takes_paths_and_width_and_follows_the_leaders_request) {
    const int i = fn4::switch_index("xpf_klist");
    REQUIRE(i == (int)fn4::kXpfKlist);
    CHECK_EQ(i, 136);
    CHECK_EQ(i, (int)fn4::kPpXoSkip + 1);
    CHECK_EQ(i + 1, (int)fn4::kSwitches);
    CHECK(std::string(fn4::switch_name(i)) == "xpf_klist");
    CHECK(fn4::follower_switch(i));
    CHECK(!fn4::sched_switch(i));
    REQUIRE(std::getenv("RADIANCE_XPF_KLIST") == nullptr);
    std::string e;
    for (int v : { 0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 63, 120, 127 }) CHECK(fn4::check("xpf_klist", v, &e));
    for (int v : { -1, 128, 255, 1000 }) {
        CHECK(!fn4::check("xpf_klist", v, &e));
        CHECK(e.find("xpf_klist takes 0 (today) .. 127: bits 1 (lever XKP, dev1129 XPF") != std::string::npos);
    }
    CHECK_EQ(fn4::xpf_klist_paths(0), 0);
    CHECK_EQ(fn4::xpf_klist_wg(0), 1);
    CHECK_EQ(fn4::xpf_klist_paths(7), 7);
    CHECK_EQ(fn4::xpf_klist_wg(7), 1);
    CHECK_EQ(fn4::xpf_klist_paths(8), 0);     /* the log-only value: no path, W 2 */
    CHECK_EQ(fn4::xpf_klist_wg(8), 2);
    CHECK_EQ(fn4::xpf_klist_paths(29), 5);    /* 29 = 5 + 8 x 3: stager + heat, 4 workgroups */
    CHECK_EQ(fn4::xpf_klist_wg(29), 4);
    CHECK_EQ(fn4::xpf_klist_paths(127), 7);
    CHECK_EQ(fn4::xpf_klist_wg(127), 16);
    CHECK_EQ(fn4::xpf_klist_paths(128), 0);   /* refused values carry nothing */
    CHECK_EQ(fn4::xpf_klist_wg(128), 1);
    CHECK_EQ(fn4::xpf_klist_paths(-8), 0);
    CHECK(fn4::check("bogus_xpf_klist", 1, &e) == false);
    CHECK(e.find("xpf_klist") != std::string::npos);   /* the unknown-switch reason lists it */
    CHECK_EQ(fn4::xpf_klist(), 0);
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 1;
    value[(size_t)i] = 29;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);   /* the follower takes it */
    CHECK(skipped.empty());
    (void)fn4::apply_pending(1, sw);
    CHECK_EQ(fn4::xpf_klist(), 29);
    CHECK(fn4::state_json().find("\"xpf_klist\": 29") != std::string::npos);
    std::string why;
    CHECK(!fn4::request("xpf_klist", 128, &why));
    CHECK(fn4::request("xpf_klist", 1, &why));   /* the stager's lists alone, one workgroup (lever SDK's form) */
    (void)fn4::apply_pending(2, sw);
    CHECK_EQ(fn4::xpf_klist(), 1);
    CHECK(fn4::request("xpf_klist", 0, &why));
    (void)fn4::apply_pending(3, sw);
    CHECK_EQ(fn4::xpf_klist(), 0);
}

/* tp8 loop D170 (lever PHG, DECODE round 133): heat_min_gain_x100 = M + 100000 x P reaches the follower as the leader asked it (a
 * follower switch, the engine's sched switch on both nodes), refused by name out of range (the follower then keeps its own and
 * the pipeline goes on), and every older value (P 0) keeps today's meaning. */
TEST(heat_min_gain_x100_carries_lever_phgs_prefill_gain_to_the_follower) {
    const int i = fn4::switch_index("heat_min_gain_x100");
    REQUIRE(i == (int)fn4::kHeatMinGainX100);
    CHECK(fn4::follower_switch(i));
    CHECK(fn4::sched_switch(i));
    fn4::swl_register(true);
    std::string e;
    for (int v : { 0, 150, 10000, 100000, 500150, 10010000 }) CHECK(fn4::check("heat_min_gain_x100", v, &e));
    for (int v : { -1, 10001, 110001, 10100000, 99999 }) {
        CHECK(!fn4::check("heat_min_gain_x100", v, &e));
        CHECK(e.find("lever PHG") != std::string::npos);
    }
    std::vector<uint32_t> count(fn4::kSwitches, 0), taken(fn4::kSwitches, 0);
    std::vector<int32_t> value(fn4::kSwitches, 0);
    std::vector<std::string> skipped;
    int sw[fn4::kSwitches];
    count[(size_t)i] = 1;
    value[(size_t)i] = 500150;
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);   /* the follower takes it */
    CHECK(skipped.empty());
    CHECK(fn4::apply_pending(11, sw));
    CHECK_EQ(sw[i], 500150);
    CHECK_EQ(fn4::heat_min_gain_part(sw[i]), 150);
    CHECK_EQ(fn4::heat_prefill_gain_part(sw[i]), 5);
    count[(size_t)i] = 2;
    value[(size_t)i] = 10100000;   /* P 101: refused, the follower keeps 500150 */
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 0);
    CHECK_EQ(skipped.size(), (size_t)1);
    CHECK(!skipped.empty() && skipped[0].find("heat_min_gain_x100") != std::string::npos);
    count[(size_t)i] = 3;
    value[(size_t)i] = 150;        /* back to today */
    skipped.clear();
    CHECK_EQ(fn4::follow(count.data(), value.data(), fn4::kSwitches, taken.data(), &skipped), 1);
    CHECK(fn4::apply_pending(12, sw));
    CHECK_EQ(sw[i], 150);
    CHECK_EQ(fn4::heat_prefill_gain_part(sw[i]), 0);
    fn4::swl_register(false);
}

RAD_TEST_MAIN()
