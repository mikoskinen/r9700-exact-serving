/* place_test.cpp -- the placement planner, the mover's slot bookkeeping, and the heat engine.
 *
 * The key test is `heat_does_not_thrash`. Dynamic placement pays off only if it declines to move
 * when moving would not help, since a swap costs two shards over the link where a miss costs one.
 * The test runs the same alternating access pattern with the guards at their shipped values and
 * with them removed, and compares the two.
 */
#include "rad_test.h"

#include "device/device.h"
#include "device/directio.h"
#include "mem/pools.h"
#include "mem/vram_budget.h"
#include "place/heat.h"
#include "place/mover.h"
#include "place/stager.h"
#include "place/planner.h"
#include "place/prb_pie.h"
#include "place/fsb_pick.h"   /* tp8 loop D171 (lever FSB) */
#include "runtime/fn4_switch.h"   /* dev1129 XPF (lever XKP) */

#include <dirent.h>
#include <unistd.h>

#include <algorithm>
#include <map>
#include <set>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace rad;

/* ================================================================== a synthetic Program */
namespace {

constexpr int64_t MiB = 1024 * 1024;
constexpr int64_t KiB = 1024;

/* Two kernel rows, one per domain. The planner reads Band::dom[] to learn whether a host site
 * exists, so fixtures resolve real rows. */
const RadKernelInfo g_dev_info = { "fake_dev", "gemm", "gemm", "", "", "",
                                   RAD_DOMAIN_DEVICE, 0, nullptr, 0, nullptr, 0,
                                   nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
const RadKernelInfo g_host_info = { "fake_host", "gemm", "gemm", "", "", "",
                                    RAD_DOMAIN_HOST, 0, nullptr, 0, nullptr, 0,
                                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
KernelRow g_dev_row;
KernelRow g_host_row;

struct Fixture {
    Program prog;

    Fixture() {
        g_dev_row.info = &g_dev_info;
        g_host_row.info = &g_host_info;
        prog.weights.resize(1);        /* index 0 is the sentinel */
        prog.ctx.rank = 0;
        prog.ctx.world_size = 1;
    }

    rad_weight weight(const std::string& name, int64_t bytes, int access, int32_t layer,
                      int32_t expert, int shard = RAD_SHARD_NONE) {
        WeightInfo w;
        w.name = name;
        w.decl.dtype = RAD_U8;         /* one byte per element, so bytes are exact */
        w.decl.rank = 1;
        w.decl.shape[0] = bytes;
        w.decl.access = access;
        w.decl.shard = shard;
        w.decl.group.layer = layer;
        w.decl.group.expert = expert;
        w.logical_bytes = bytes;
        w.align = RAD_ALIGN_UNIT;
        prog.weights.push_back(w);
        return (rad_weight)(prog.weights.size() - 1);
    }

    void op(const std::string& name, const std::vector<rad_weight>& ws, bool host_kernel) {
        OpInfo o;
        o.op = name;
        o.index = (int32_t)prog.ops.size();
        o.weights = ws;
        Band b;
        b.hi = 1 << 20;
        b.dom[RAD_DOMAIN_DEVICE].row = &g_dev_row;
        if (host_kernel) b.dom[RAD_DOMAIN_HOST].row = &g_host_row;
        else             b.miss[RAD_DOMAIN_HOST] = "no host kernel for this geometry";
        o.bands.push_back(b);
        for (rad_weight w : ws) {
            WeightInfo& wi = prog.weights[w];
            if (wi.first_use_op < 0) wi.first_use_op = o.index;
            wi.last_use_op = o.index;
        }
        prog.ops.push_back(o);
    }

    /* An op only a host kernel serves, its device band a miss. Unlike op(), it leaves the
     * weights' first and last use as they were. */
    void host_op(const std::string& name, const std::vector<rad_weight>& ws) {
        OpInfo o;
        o.op = name;
        o.index = (int32_t)prog.ops.size();
        o.weights = ws;
        Band b;
        b.hi = 1 << 20;
        b.dom[RAD_DOMAIN_HOST].row = &g_host_row;
        b.miss[RAD_DOMAIN_DEVICE] = "no device kernel";
        o.bands.push_back(b);
        prog.ops.push_back(o);
    }
};

Config base_config() {
    Config c;
    c.placement = "auto";
    c.vram_weights_mib = 0;
    c.host_pool_mib = 0;
    return c;
}

/* A dense model: `layers` layers of one weight each, plus one model-level weight. */
void build_dense(Fixture& f, int layers, int64_t per_layer, bool host_kernel) {
    const rad_weight m = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {m}, host_kernel);
    for (int l = 0; l < layers; ++l) {
        const rad_weight w = f.weight("blk." + std::to_string(l) + ".ffn_down.weight", per_layer,
                                      RAD_ACCESS_PER_TOKEN, l, -1);
        f.op("gemm", {w}, host_kernel);
    }
}

/* One MoE layer: `n` experts of `each` bytes, plus one dense model-level weight. */
void build_moe(Fixture& f, int n, int64_t each, std::vector<rad_weight>* experts) {
    const rad_weight m = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {m}, false);
    for (int e = 0; e < n; ++e) {
        const rad_weight w = f.weight("blk.0.ffn_gate_exps." + std::to_string(e) + ".weight", each,
                                      RAD_ACCESS_CONDITIONAL, 0, e);
        f.op("moe_gemm", {w}, false);
        if (experts) experts->push_back(w);
    }
}

/* `layers` routed layers of `n` experts, each a unit of two weights (gate_up of `gu` bytes, down
 * of `dn`) read by two grouped ops per layer, as a routed block declares them: a unit whose
 * weights are not contiguous in memory as they are in a container. */
void build_moe_layers(Fixture& f, int layers, int n, int64_t gu, int64_t dn) {
    const rad_weight m = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {m}, false);
    for (int l = 0; l < layers; ++l) {
        std::vector<rad_weight> g, d;
        for (int e = 0; e < n; ++e) {
            const std::string b = "blk." + std::to_string(l) + ".";
            g.push_back(f.weight(b + "ffn_gate_up_exps." + std::to_string(e) + ".weight", gu,
                                 RAD_ACCESS_CONDITIONAL, l, e));
            d.push_back(f.weight(b + "ffn_down_exps." + std::to_string(e) + ".weight", dn,
                                 RAD_ACCESS_CONDITIONAL, l, e));
        }
        f.op("moe_gemm", g, false);
        f.op("moe_gemm", d, false);
    }
}

/* Every placement decision as one string, so any two differing plans differ here. */
std::string digest(const Program& prog, const Plan& p) {
    std::string s = fmt("strategy=%s dynamic=%d\n", strategy_name(p.strategy), (int)p.dynamic);
    for (rad_weight w = 1; (size_t)w < prog.weights.size(); ++w)
        s += fmt("%s tier=%s site=%s slot=%d\n", prog.weights[w].name.c_str(),
                 tier_name(p.weight[w].tier), site_name(p.weight[w].site),
                 (int)p.weight[w].slab_slot);
    return s;
}

int count_tier(const Program& prog, const Plan& p, Tier t) {
    int n = 0;
    for (rad_weight w = 1; (size_t)w < prog.weights.size(); ++w)
        if (p.weight[w].tier == t) ++n;
    return n;
}

}  /* namespace */

/* ================================================================== the planner */

TEST(planner_fits_an_all_vram_model) {
    Fixture f;
    build_dense(f, 4, 1 * MiB, false);

    Config c = base_config();
    c.placement = "all_vram";
    c.vram_weights_mib = 64;

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));

    CHECK_EQ(p.totals.bytes[(int)Tier::VRAM], 5 * MiB);
    CHECK_EQ(p.totals.bytes[(int)Tier::HostPinned], (int64_t)0);
    CHECK_EQ(count_tier(f.prog, p, Tier::VRAM), 5);
    CHECK(p.fits());
    CHECK(p.host_runs.empty());
    CHECK_EQ(p.link_crossings, 0);
    /* Everything on tier 0 and nothing for the mover to do. */
    for (const MoveUnit& mu : p.units) CHECK(!mu.movable);
}

TEST(planner_reports_what_did_not_fit) {
    Fixture f;
    build_dense(f, 4, 1 * MiB, false);

    Config c = base_config();
    c.placement = "all_vram";
    c.vram_weights_mib = 2;

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_EQ(Planner(in).plan(&p), RAD_E_NOMEM);
    CHECK(!p.fits());
    /* The report must say what did not fit; the status code alone does not. */
    CHECK(p.report(f.prog).find("DID NOT FIT") != std::string::npos);
}

TEST(planner_host_runs_are_contiguous) {
    Fixture f;
    build_dense(f, 8, 1 * MiB, /*host_kernel=*/true);

    Config c = base_config();
    c.placement = "layer_offload";
    c.vram_weights_mib = 5;      /* 9 MiB of weights: four layers must leave */
    c.host_pool_mib = 64;

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));

    /* One contiguous run: alternating per layer would cost eight link crossings per step for the
     * same bytes, a run costs two. */
    CHECK_EQ((int)p.host_runs.size(), 1);
    CHECK_EQ(p.link_crossings, 2);
    if (!p.host_runs.empty()) {
        CHECK_EQ(p.host_runs[0].first_layer, 4);
        CHECK_EQ(p.host_runs[0].last_layer, 7);
    }
    CHECK_EQ(p.totals.bytes[(int)Tier::VRAM], 5 * MiB);
    /* Pageable, not pinned: the host site decides the tier. A host kernel reads a host-site
     * layer, so pinning buys nothing, and pinned memory is scarce (past a driver-dependent total,
     * registration succeeds but leaves the process broken). */
    CHECK_EQ(p.totals.bytes[(int)Tier::HostPageable], 4 * MiB);
    CHECK_EQ(p.totals.bytes[(int)Tier::HostPinned], (int64_t)0);

    /* The run is a suffix, so the device keeps the early layers, which a staged prefix would have
     * to land before the step could start. */
    for (const MoveUnit& mu : p.units) {
        if (mu.layer < 0) continue;
        if (mu.layer < 4) { CHECK(mu.site == Site::Device); CHECK(mu.tier == Tier::VRAM); }
        else              { CHECK(mu.site == Site::Host);   CHECK(mu.tier == Tier::HostPageable); }
    }
}

TEST(planner_stages_when_no_host_kernel_resolved) {
    /* As above but with no RAD_DOMAIN_HOST kernel resolved, so the host site is unavailable and
     * the spilled bytes get a different site: tier and site are independent. */
    Fixture f;
    build_dense(f, 8, 1 * MiB, /*host_kernel=*/false);

    Config c = base_config();
    c.placement = "layer_offload";
    c.vram_weights_mib = 5;
    c.host_pool_mib = 64;

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));

    CHECK(p.host_runs.empty());
    CHECK_EQ(p.link_crossings, 0);
    /* Two more layers spill than in the host-kernel case, for the staging ring: a staged unit
     * needs a slab slot, so the planner reserves the ring from the VRAM budget before choosing
     * the cut. Otherwise the plan would fill the budget and have nowhere to stage. */
    CHECK_EQ(p.slab_overhead, (int64_t)RAD_PLACE_STAGE_RING * MiB + RAD_ALIGN_UNIT);
    CHECK_EQ(p.totals.bytes[(int)Tier::HostPinned], 7 * MiB);
    CHECK_EQ(p.totals.bytes[(int)Tier::VRAM], 2 * MiB);
    CHECK(p.totals.bytes[(int)Tier::VRAM] + p.slab_overhead <= p.vram_budget);
    for (const MoveUnit& mu : p.units)
        if (mu.layer >= 1) CHECK(mu.site == Site::DeviceStaged);

    /* Every staged unit has an exact deadline from the declared op order, and the prefetch
     * schedule is sorted by it. */
    CHECK_EQ((int)p.prefetch.size(), 7);
    for (size_t i = 1; i < p.prefetch.size(); ++i)
        CHECK(p.prefetch[i - 1].at_op <= p.prefetch[i].at_op);
    CHECK(p.prefetch[0].at_op > 0);
}

TEST(planner_shards_under_world_size_2) {
    /* The plugin declares dimensions already divided (spec §9), so a rank's unit is its own
     * shard. Invariant: the resident set is identical on every rank, since a slab slot means the
     * same everywhere only if every rank chose the same experts for it. */
    Fixture whole, half0, half1;
    std::vector<rad_weight> e_whole, e_half;
    build_moe(whole, 8, 4 * MiB, &e_whole);
    build_moe(half0, 8, 2 * MiB, &e_half);
    build_moe(half1, 8, 2 * MiB, nullptr);

    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 1024;
    c.host_pool_mib = 1024;

    Plan pw, p0, p1;
    { PlannerInput in{&whole.prog, &c, 0, 1, nullptr, 0}; CHECK_OK(Planner(in).plan(&pw)); }
    { PlannerInput in{&half0.prog, &c, 0, 2, nullptr, 0}; CHECK_OK(Planner(in).plan(&p0)); }
    { PlannerInput in{&half1.prog, &c, 1, 2, nullptr, 0}; CHECK_OK(Planner(in).plan(&p1)); }

    /* Each rank plans against its own card with half the expert bytes; the embedding is
     * replicated, so this is not simply half of everything. */
    CHECK_EQ(pw.totals.bytes[(int)Tier::VRAM], 33 * MiB);
    CHECK_EQ(p0.totals.bytes[(int)Tier::VRAM], 17 * MiB);

    /* Same decisions on both ranks, weight for weight; anything rank-local in the ranking (a
     * device query, a clock, a hash seed) fails this. */
    CHECK_EQ(digest(half0.prog, p0), digest(half1.prog, p1));
    CHECK_EQ(p0.rank, 0);
    CHECK_EQ(p1.rank, 1);
}

TEST(planner_spills_experts_before_dense_weights) {
    Fixture f;
    std::vector<rad_weight> ex;
    build_moe(f, 8, 1 * MiB, &ex);

    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 5;      /* 1 MiB embedding; the rest is the expert slab */
    c.host_pool_mib = 64;

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));

    /* Three resident, not four: the fourth slot is the shadow. Spare slots come from the weights
     * pool (--gpu-headroom-mib is memory the engine never touches), so dynamic placement costs a
     * resident unit and the report says how many. */
    CHECK_EQ(p.totals.bytes[(int)Tier::VRAM], 3 * MiB);
    CHECK_EQ(p.totals.bytes[(int)Tier::HostPinned], 6 * MiB);
    CHECK_EQ(p.slab_overhead, 1 * MiB + RAD_ALIGN_UNIT);
    /* The total fits the plan's budget, so the mover cannot overrun the pool sized for it. */
    CHECK(p.totals.bytes[(int)Tier::VRAM] + p.slab_overhead <= p.vram_budget);

    /* The embedding is read every token and never leaves. */
    CHECK(p.weight[1].tier == Tier::VRAM);
    /* A pooled expert is zero-copy, not staged: the GEMM streams it over the link, so a miss
     * costs one shard and no slab slot. */
    int zero_copy = 0;
    for (const MoveUnit& mu : p.units)
        if (mu.tier == Tier::HostPinned && mu.site == Site::DeviceZeroCopy) ++zero_copy;
    CHECK_EQ(zero_copy, 6);
}

/* A re-split rank's Config reaches both readers of the pool sizes. Engine::plan gives a rank whose
 * cache costs less per token its own Config (vram_budget_rank_split); Pools::configure sizes the
 * weights pool and Budgets::from the slab from the same copy, or the pool is wasted or overrun.
 * plan_check_weights_pool checks this at startup. */
TEST(a_resplit_ranks_config_reaches_the_pools_and_the_planner) {
    Fixture f;
    build_moe(f, 8, 1 * MiB, nullptr);

    Config common = base_config();
    common.placement = "expert_tiered";
    common.vram_weights_mib = 5;      /* 1 MiB embedding, three experts and a shadow */
    common.vram_kv_mib = 8;
    common.host_pool_mib = 64;
    const RankSplit rs = vram_budget_rank_split(common.vram_weights_mib, common.vram_kv_mib, 2,
                                                64 * MiB);
    CHECK(rs.resplit);
    Config rc = common;
    rc.vram_weights_mib = rs.weights_mib;
    rc.vram_kv_mib = rs.kv_mib;

    Pools pools;
    CHECK_OK(pools.configure(rc, 0, &rad_malloc_allocator(), &rad_malloc_allocator()));
    CHECK_EQ(pools.weights().bytes(), rs.weights_mib * MiB);
    CHECK_EQ(pools.kv().bytes(), rs.kv_mib * MiB);
    CHECK_EQ(Budgets::from(rc).vram_weights, pools.weights().bytes());

    Plan grown, flat;
    { PlannerInput in{&f.prog, &rc, 0, 1, nullptr, 0}; CHECK_OK(Planner(in).plan(&grown)); }
    { PlannerInput in{&f.prog, &common, 0, 1, nullptr, 0}; CHECK_OK(Planner(in).plan(&flat)); }
    CHECK_EQ(grown.vram_budget, pools.weights().bytes());
    CHECK_EQ(plan_check_weights_pool(grown, pools.weights().bytes()), RAD_OK);
    /* The grown pool is used: more experts are on the card. */
    CHECK(grown.totals.bytes[(int)Tier::VRAM] > flat.totals.bytes[(int)Tier::VRAM]);
    CHECK(grown.totals.bytes[(int)Tier::VRAM] + grown.slab_overhead <= pools.weights().bytes());
    /* A plan from the common split against the rank's grown pool is refused. */
    CHECK_EQ(plan_check_weights_pool(flat, pools.weights().bytes()), RAD_E_STATE);
}

/* expert_vram_floor places every expert. A lending cache leaves the expert slab exactly the floor,
 * so it must cover the residents, the slab's spare slots, and the slack each first-fit pass can
 * strand, or some experts get no tier and the server refuses to start. Two strides give two slab
 * classes with their own shadow slots, as in a mixed-precision container. */
TEST(the_expert_floor_places_every_expert) {
    Fixture f;
    const rad_weight m = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {m}, false);
    for (int l = 0; l < 8; ++l) {
        const int64_t gu = l < 4 ? 600 * KiB : 1 * MiB, dn = l < 4 ? 300 * KiB : 500 * KiB;
        std::vector<rad_weight> g, d;
        for (int e = 0; e < 16; ++e) {
            const std::string b = "blk." + std::to_string(l) + ".";
            g.push_back(f.weight(b + "ffn_gate_up_exps." + std::to_string(e) + ".weight", gu,
                                 RAD_ACCESS_CONDITIONAL, l, e));
            d.push_back(f.weight(b + "ffn_down_exps." + std::to_string(e) + ".weight", dn,
                                 RAD_ACCESS_CONDITIONAL, l, e));
        }
        f.op("moe_gemm", g, false);
        f.op("moe_gemm", d, false);
    }
    WeightFootprint wf;
    weight_footprint(f.prog, &wf, TablePlacement::Vram, TablePlacement::Disk, false, true);
    CHECK(wf.expert_spare > 0);

    const int64_t host = 100 * MiB;
    auto plan_with = [&](int64_t floor, Plan* p) {
        Config c = base_config();
        c.placement = "expert_tiered";
        c.vram_weights_mib = (wf.statics + floor + MiB - 1) / MiB;
        c.host_pool_mib = host / MiB;
        PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
        return Planner(in).plan(p);
    };

    const int64_t floor = expert_vram_floor(wf, host);
    CHECK(floor > 0 && floor < wf.experts);
    Plan p;
    CHECK_OK(plan_with(floor, &p));
    CHECK(p.unfit.empty());
    CHECK_EQ(count_tier(f.prog, p, Tier::SSD), 0);
    CHECK(p.totals.bytes[(int)Tier::VRAM] + p.slab_overhead <= p.vram_budget);

    /* A floor counting only the experts the pool cannot hold plus one unit of slack strands
     * some, because of the spare slots. */
    Plan q;
    CHECK(plan_with(wf.experts - host + wf.expert_unit_max, &q) == RAD_E_NOMEM);
    CHECK(!q.unfit.empty());
}

/* Lever VA "shadow": RADIANCE_PLACE_SHADOW_SLOTS sets the shadow slots a class gets (8..32; unset or
 * out of range the shipped 32), and every place that counts them agrees -- the expert floor's spare
 * (weight_footprint) shrinks by the difference times each class's stride, and the plan gives each
 * class min(count, residents / 4). Unset is the shipped arithmetic exactly. */
TEST(the_shadow_slot_count_is_a_start_switch_every_counter_reads) {
    Fixture f;
    const rad_weight m = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {m}, false);
    for (int l = 0; l < 8; ++l) {
        const int64_t gu = l < 4 ? 600 * KiB : 1 * MiB, dn = l < 4 ? 300 * KiB : 500 * KiB;
        std::vector<rad_weight> g, d;
        for (int e = 0; e < 160; ++e) {
            const std::string b = "blk." + std::to_string(l) + ".";
            g.push_back(f.weight(b + "ffn_gate_up_exps." + std::to_string(e) + ".weight", gu,
                                 RAD_ACCESS_CONDITIONAL, l, e));
            d.push_back(f.weight(b + "ffn_down_exps." + std::to_string(e) + ".weight", dn,
                                 RAD_ACCESS_CONDITIONAL, l, e));
        }
        f.op("moe_gemm", g, false);
        f.op("moe_gemm", d, false);
    }
    auto spare_at = [&](const char* v) {
        if (v) setenv("RADIANCE_PLACE_SHADOW_SLOTS", v, 1);
        else unsetenv("RADIANCE_PLACE_SHADOW_SLOTS");
        WeightFootprint wf;
        weight_footprint(f.prog, &wf, TablePlacement::Vram, TablePlacement::Disk, false, true);
        return wf.expert_spare;
    };
    unsetenv("RADIANCE_PLACE_SHADOW_SLOTS");
    CHECK_EQ(place_shadow_slots(), RAD_PLACE_SHADOW_SLOTS);
    const int64_t s32 = spare_at(nullptr), s16 = spare_at("16"), s8 = spare_at("8");
    CHECK_EQ(place_shadow_slots(), 8);
    CHECK_EQ(spare_at("32"), s32);
    CHECK_EQ(spare_at("7"), s32);        /* out of range: the shipped count */
    CHECK_EQ(spare_at("33"), s32);
    CHECK_EQ(spare_at("x"), s32);
    /* Two classes (two strides): 16 fewer slots each, then 8 more fewer. */
    CHECK(s32 > s16 && s16 > s8);
    CHECK_EQ(s32 - s16, 2 * (s16 - s8));

    /* The plan: two classes of 4 x 160 = 640 experts, three quarters of the experts' bytes resident
     * (at least 128 of either class whichever fills first), each take min(count, residents / 4) =
     * the count shadow slots. */
    auto plan_at = [&](const char* v, Plan* p) {
        if (v) setenv("RADIANCE_PLACE_SHADOW_SLOTS", v, 1);
        else unsetenv("RADIANCE_PLACE_SHADOW_SLOTS");
        WeightFootprint wf;
        weight_footprint(f.prog, &wf, TablePlacement::Vram, TablePlacement::Disk, false, true);
        Config c = base_config();
        c.placement = "expert_tiered";
        c.vram_weights_mib = (wf.statics + wf.experts * 3 / 4 + wf.expert_spare) / MiB;
        c.host_pool_mib = 4096;
        PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
        return Planner(in).plan(p);
    };
    for (const char* v : { (const char*)nullptr, "16", "8" }) {
        Plan p;
        CHECK_OK(plan_at(v, &p));
        const int64_t want = v ? std::atoll(v) : RAD_PLACE_SHADOW_SLOTS;
        int dyn = 0;
        for (const SlabClass& sc : p.classes)
            if (sc.n_shadow > 0) {
                ++dyn;
                CHECK_EQ(sc.n_shadow, want);
            }
        CHECK(p.dynamic);
        CHECK_EQ(dyn, 2);
    }
    unsetenv("RADIANCE_PLACE_SHADOW_SLOTS");
}

TEST(planner_warm_starts_from_the_container_profile) {
    Fixture f;
    std::vector<rad_weight> ex;
    build_moe(f, 8, 1 * MiB, &ex);

    /* Experts 5, 6 and 7 are popular in the calibration profile. The profile is only a warm
     * start: it decides which experts begin resident. */
    std::vector<RadFileProfile> prof;
    for (int e = 0; e < 8; ++e) prof.push_back(RadFileProfile{0, e, e >= 5 ? 0.3f : 0.01f, 0.0f});

    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 6;      /* 1 MiB embedding + three experts + one shadow slot */
    c.host_pool_mib = 64;

    PlannerInput in{&f.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));

    for (const MoveUnit& mu : p.units) {
        if (mu.expert < 0) continue;
        if (mu.expert >= 5) CHECK(mu.tier == Tier::VRAM);
        else                CHECK(mu.tier == Tier::HostPinned);
    }
}

TEST(planner_refuses_an_offload_strategy_with_no_budget) {
    /* Every pool is budgeted explicitly (spec §6). An offload strategy without a budget would
     * have to infer one, making benchmarks irreproducible. */
    Fixture f;
    build_dense(f, 4, 1 * MiB, true);
    Config c = base_config();
    c.placement = "layer_offload";
    c.vram_weights_mib = 0;

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_EQ(Planner(in).plan(&p), RAD_E_INVAL);
}

TEST(deterministic_mode_pins_placement_to_static) {
    Fixture f;
    std::vector<rad_weight> ex;
    build_moe(f, 8, 1 * MiB, &ex);

    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 5;
    c.host_pool_mib = 64;
    c.deterministic = true;

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan a, b;
    CHECK_OK(Planner(in).plan(&a));
    CHECK_OK(Planner(in).plan(&b));

    /* Identical plans across runs, and nothing movable, so the heat engine stays idle and
     * residency (hence summation order) is fixed for the run (spec §17). */
    CHECK_EQ(digest(f.prog, a), digest(f.prog, b));
    CHECK(!a.dynamic);
    for (const MoveUnit& mu : a.units) CHECK(!mu.movable);

    HeatEngine h;
    CHECK_OK(h.init(a, HeatParams{}));
    CHECK(!h.enabled());
    std::vector<Swap> sw;
    CHECK_OK(h.step(&sw));
    CHECK(sw.empty());

    /* Control: with determinism off the same fixture is movable. */
    c.deterministic = false;
    PlannerInput in2{&f.prog, &c, 0, 1, nullptr, 0};
    Plan d;
    CHECK_OK(Planner(in2).plan(&d));
    CHECK(d.dynamic);
    int movable = 0;
    for (const MoveUnit& mu : d.units) if (mu.movable) ++movable;
    CHECK_EQ(movable, 8);
}

TEST(planner_reads_routed_experts_it_cannot_hold_from_the_container) {
    /* Two routed layers of eight 1.5 MiB experts, a VRAM budget for a few and a host pool for
     * two. With the file tier on, the rest go there and the plan still fits: they are served by
     * reading the whole layer into one of two buffers charged to the same VRAM budget. The
     * budget also carries the unconditional hot cache — each resident expert may hold a shadow
     * slot (up to the cap) — so it is sized for residents plus their shadow slots. */
    Fixture f;
    build_moe_layers(f, 2, 8, 1 * MiB, MiB / 2);

    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 26;
    /* The file staging reserve (four slots of the widest unit plus the read windows) and room
     * for two pooled experts. */
    const int64_t reserve = 4 * (MiB + MiB / 2) + RAD_PLACE_FILE_WINDOWS * RAD_PLACE_FILE_WINDOW_BYTES;
    c.host_pool_mib = (reserve + 3 * MiB) / MiB;
    c.weights_disk_tier = true;

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    CHECK(p.fits());
    CHECK_EQ(p.file_windows, (int64_t)RAD_PLACE_FILE_WINDOWS * RAD_PLACE_FILE_WINDOW_BYTES);

    std::vector<int64_t> per_layer(2, 0);
    int ssd = 0, pooled = 0, resident = 0;
    for (const MoveUnit& mu : p.units) {
        if (mu.expert < 0) continue;
        if (mu.tier == Tier::SSD) {
            ++ssd;
            /* Staged, never movable: the heat engine promotes from a pool slot, which a file-tier
             * unit lacks. */
            CHECK(mu.site == Site::DeviceStaged);
            CHECK(!mu.movable);
            per_layer[(size_t)mu.layer] += align_up(mu.bytes, RAD_ALIGN_UNIT);
        } else if (mu.tier == Tier::HostPinned) {
            ++pooled;
        } else if (mu.tier == Tier::VRAM) {
            ++resident;
        }
    }
    CHECK(ssd > 0);
    CHECK_EQ(pooled, 2);
    CHECK(resident > 0);
    CHECK_EQ(resident + pooled + ssd, 16);
    /* Two buffers, each sized for the largest layer's file-tier units at the stager's packing. */
    CHECK_EQ(p.file_layer_max, std::max(per_layer[0], per_layer[1]));
    CHECK(p.file_stage_vram >= 2 * p.file_layer_max + (int64_t)RAD_ALIGN_UNIT);
    /* Residents, shadow slots and the two buffers fit the VRAM budget, so the mover cannot
     * overrun the pool. */
    CHECK(p.totals.bytes[(int)Tier::VRAM] + p.slab_overhead + p.file_stage_vram <= p.vram_budget);
    /* The prefetch ring is unused for these; the file stager has its own buffers. */
    for (const SlabClass& sc : p.classes) CHECK_EQ(sc.n_stage, (int64_t)0);

    /* Without the tier the same budgets strand them, and the refusal names the flag. */
    c.weights_disk_tier = false;
    c.host_pool_mib = 3;
    PlannerInput in2{&f.prog, &c, 0, 1, nullptr, 0};
    Plan q;
    CHECK_EQ(Planner(in2).plan(&q), RAD_E_NOMEM);
    CHECK(!q.unfit.empty());
    bool named = false;
    for (const Plan::Unfit& u : q.unfit)
        if (u.why.find("--weights-disk-tier") != std::string::npos) named = true;
    CHECK(named);
}

TEST(weight_class_key_collapses_indices) {
    CHECK_EQ(weight_class_key("blk.12.ffn_gate_exps.3.weight"), std::string("blk.*.ffn_gate_exps.*.weight"));
    CHECK_EQ(weight_class_key("token_embd.weight"), std::string("token_embd.weight"));
}

/* ================================================================== the heat engine */
namespace {

/* An eight-expert MoE with four resident, ready for the heat engine. */
struct HeatFixture {
    Fixture f;
    Plan    plan;
    Config  cfg;

    explicit HeatFixture(int n_expert = 8, int64_t vram_mib = 7) {
        std::vector<rad_weight> ex;
        build_moe(f, n_expert, 1 * MiB, &ex);
        cfg = base_config();
        cfg.placement = "expert_tiered";
        cfg.vram_weights_mib = vram_mib;
        cfg.host_pool_mib = 64;
        PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
        Planner(in).plan(&plan);
    }

    int32_t unit_of_expert(int32_t e) const {
        for (int32_t i = 0; i < (int32_t)plan.units.size(); ++i)
            if (plan.units[(size_t)i].expert == e) return i;
        return -1;
    }
};

}  /* namespace */

TEST(heat_promotes_a_hot_pooled_expert) {
    HeatFixture hf;
    HeatEngine h;
    HeatParams hp;
    CHECK_OK(h.init(hf.plan, hp));
    CHECK(h.enabled());

    /* Expert 7 is pooled (no profile, so the first four win on unit order). Ten tokens route to
     * it, and the credit is that count, not a flat one: an expert chosen by several tokens is
     * likelier to be chosen again. */
    const int32_t hot = hf.unit_of_expert(7);
    CHECK(hot >= 0);
    CHECK(h.tier(hot) != Tier::VRAM);

    const int32_t ids[1] = {7};
    const int32_t counts[1] = {10};
    h.observe_ids(0, ids, counts, 1);

    std::vector<Swap> sw;
    CHECK_OK(h.step(&sw));
    CHECK(!sw.empty());
    if (!sw.empty()) {
        CHECK_EQ(sw[0].promote, hot);
        CHECK(h.tier(sw[0].demote) == Tier::VRAM);
        /* Promotion and demotion come as a pair; promoting alone would overfill the slab. */
        CHECK(sw[0].promote != sw[0].demote);
    }
}

TEST(heat_does_not_thrash_on_an_alternating_pattern) {
    /* The four resident and four pooled experts are selected in strict alternation, so both
     * halves are of equal value and their heats converge within one decay step. A swap here moves
     * two shards over the link for no gain, on the link the zero-copy tier uses.
     *
     * The guards (hysteresis, min_gain) are the only defence; there is no admission filter. The
     * same pattern with guards removed is the control, since an engine that never proposes would
     * also score zero. */
    auto run = [](HeatParams hp) {
        HeatFixture hf;
        HeatEngine h;
        h.init(hf.plan, hp);
        CHECK(h.tier(hf.unit_of_expert(0)) == Tier::VRAM);
        CHECK(h.tier(hf.unit_of_expert(7)) != Tier::VRAM);

        const int32_t resident[4] = {0, 1, 2, 3};
        const int32_t pooled[4] = {4, 5, 6, 7};
        const int32_t ones[4] = {1, 1, 1, 1};

        uint64_t proposed = 0;
        for (int step = 0; step < 200; ++step) {
            h.observe_ids(0, (step & 1) ? pooled : resident, ones, 4);
            std::vector<Swap> sw;
            h.step(&sw);
            /* Nothing is issued, so release the units; otherwise busy flags, not policy, would
             * silence the engine. */
            for (const Swap& s : sw) h.abandon(s);
            proposed += sw.size();
        }
        return proposed;
    };

    HeatParams shipped;                    /* hysteresis 1.25, min_gain 1.5 */
    const uint64_t guarded = run(shipped);

    HeatParams none = shipped;
    none.hysteresis = 1.0f;
    none.min_gain = 0.0f;
    const uint64_t unguarded = run(none);

    CHECK_EQ(guarded, (uint64_t)0);
    /* Control: without guards the pattern churns whenever the pooled half was credited last. */
    CHECK(unguarded > 100);
}

/* A prefill chunk is credited as one capped histogram. Ten times the cap's selections credits a
 * tenth of each count, keeping the experts' order while one chunk cannot outweigh the decode steps
 * around it; a histogram under the cap is credited in full. */
TEST(heat_caps_what_one_histogram_credits) {
    HeatFixture hf;
    HeatEngine h;
    HeatParams hp;
    hp.credit_cap = 512.0f;
    CHECK_OK(h.init(hf.plan, hp));
    const int32_t a = hf.unit_of_expert(4), b = hf.unit_of_expert(5), c = hf.unit_of_expert(6);

    const int32_t big_ids[2] = {4, 5};
    const int32_t big[2] = {4000, 1120};
    h.observe_ids(0, big_ids, big, 2);
    CHECK(std::fabs(h.heat(a) - 400.0f) < 1e-3f);
    CHECK(std::fabs(h.heat(b) - 112.0f) < 1e-3f);

    const int32_t small_ids[1] = {6};
    const int32_t small[1] = {12};
    h.observe_ids(0, small_ids, small, 1);
    CHECK_EQ(h.heat(c), 12.0f);
    CHECK(std::fabs(h.heat(a) - 400.0f * hp.decay) < 1e-3f);
}

/* A step with prefill rows counts as a share of a step (HeatParams::prefill_share): its decay is
 * decay^share and its credit is scaled by the share. Share 0 leaves every heat where the decode
 * steps left it and still prices the routing; share 1 is the plain step, bit for bit. */
TEST(heat_credits_a_prefill_step_at_its_share) {
    HeatFixture hf;
    HeatEngine h, plain;
    HeatParams hp;
    CHECK_OK(h.init(hf.plan, hp));
    CHECK_OK(plain.init(hf.plan, hp));
    const int32_t a = hf.unit_of_expert(4), b = hf.unit_of_expert(5);

    int32_t dec[8] = {0, 0, 0, 0, 10, 0, 0, 0};
    h.observe(0, dec, 8, 1.0f, 1.0f);
    plain.observe(0, dec, 8);
    CHECK_EQ(h.heat(a), plain.heat(a));
    CHECK_EQ(h.heat(a), 10.0f);

    /* A prefill chunk at share 0: nothing decays, nothing is credited, the routing is counted. */
    const uint64_t routed = h.stats().routed;
    int32_t pf[8] = {0, 0, 0, 0, 0, 300, 0, 0};
    h.observe(0, pf, 8, 1.0f, 0.0f);
    CHECK_EQ(h.heat(a), 10.0f);
    CHECK_EQ(h.heat(b), 0.0f);
    CHECK_EQ(h.stats().routed, routed + 1);
    std::vector<Swap> sw;
    CHECK_OK(h.step(&sw));
    for (const Swap& s : sw) CHECK(s.promote != b);
    for (const Swap& s : sw) h.abandon(s);

    /* Share 0.5, under the cap: half the credit and half a step's decay. */
    int32_t half[8] = {0, 0, 0, 0, 0, 8, 0, 0};
    h.observe(0, half, 8, 1.0f, 0.5f);
    CHECK(std::fabs(h.heat(a) - 10.0f * std::pow(hp.decay, 0.5f)) < 1e-4f);
    CHECK(std::fabs(h.heat(b) - 4.0f) < 1e-5f);

    /* The engine's share of a step's rows. */
    CHECK_EQ(heat_step_share(1.0f, 8192, 0), 1.0f);
    CHECK_EQ(heat_step_share(0.0f, 8192, 0), 0.0f);
    CHECK_EQ(heat_step_share(0.0f, 4, 4), 1.0f);
    CHECK_EQ(heat_step_share(0.0f, 0, 0), 1.0f);
    CHECK(std::fabs(heat_step_share(0.0f, 8192, 3) - 3.0f / 8192.0f) < 1e-7f);
    CHECK(std::fabs(heat_step_share(0.25f, 100, 20) - 0.4f) < 1e-6f);
}

/* Dual heat (HeatParams::prefill_decay): decode rows credit the decode heat, prefill rows a prefill
 * heat that decays by prefill_decay at every credited step; the ranking reads their sum. A prompt
 * leaves the decode heat as it found it, and its own heat is gone a few steps after it. */
TEST(heat_dual_keeps_the_decode_heat_through_a_prompt) {
    HeatFixture hf;
    HeatEngine h;
    HeatParams hp;
    hp.prefill_decay = 0.5f;
    CHECK_OK(h.init(hf.plan, hp));
    CHECK(h.dual());
    const int32_t a = hf.unit_of_expert(4), b = hf.unit_of_expert(5);

    int32_t dec[8] = {0, 0, 0, 0, 10, 0, 0, 0};
    h.observe(0, dec, 8, 1.0f, 1.0f, 0.0f);                 /* a decode step */
    CHECK_EQ(h.heat(a), 10.0f);

    int32_t pf[8] = {0, 0, 0, 0, 0, 100, 0, 0};
    h.observe(0, pf, 8, 1.0f, 0.0f, 1.0f);                  /* a prefill step: decode heat untouched */
    CHECK_EQ(h.heat(a), 10.0f);
    CHECK_EQ(h.heat(b), 100.0f);
    std::vector<Swap> sw;
    CHECK_OK(h.step(&sw));
    bool b_in = false;
    for (const Swap& s : sw) { b_in = b_in || s.promote == b; h.abandon(s); }
    CHECK(b_in);                                             /* the prompt's expert comes in */

    int32_t other[8] = {0, 0, 0, 0, 0, 0, 1, 0};
    for (int k = 0; k < 3; ++k) h.observe(0, other, 8, 1.0f, 1.0f, 0.0f);
    CHECK(std::fabs(h.heat(b) - 100.0f * 0.125f) < 1e-3f);   /* 0.5^3 */
    CHECK(std::fabs(h.heat(a) - 10.0f * hp.decay * hp.decay * hp.decay) < 1e-4f);

    /* A mixed step: a quarter decode rows. */
    int32_t mix[8] = {0, 0, 0, 0, 8, 0, 0, 0};
    const float before_a = h.heat(a), before_b = h.heat(b);
    h.observe(0, mix, 8, 1.0f, 0.25f, 0.75f);
    const float hd = (before_a) * std::pow(hp.decay, 0.25f) + 8.0f * 0.25f;   /* expert 4: decode part */
    CHECK(std::fabs(h.heat(a) - (hd + 8.0f * 0.75f)) < 1e-3f);
    CHECK(std::fabs(h.heat(b) - before_b * 0.5f) < 1e-3f);
}

/* HeatParams::decode_pin: under dual heat the decode-hottest residents are no promotion's victim, so
 * a prompt takes only the rest of the resident set. Fixture: experts 0-3 resident, 4-7 pooled. */
TEST(heat_decode_pin_keeps_the_decode_core_through_a_prompt) {
    HeatFixture hf;
    HeatEngine h;
    HeatParams hp;
    hp.prefill_decay = 0.7f;
    hp.decode_pin = 0.5f;
    CHECK_OK(h.init(hf.plan, hp));
    std::vector<Swap> sw;
    /* Decode heat on residents 0 and 1 (hot) and 2 (warm); 3 stays cold. */
    int32_t dec[8] = {4, 3, 1, 0, 0, 0, 0, 0};
    h.observe(0, dec, 8, 1.0f, 1.0f, 0.0f);
    CHECK_OK(h.step(&sw));                     /* takes the thresholds: the top half of 4 = 0 and 1 */
    for (const Swap& s : sw) h.abandon(s);
    /* A prompt routes heavily to all four pooled experts. */
    int32_t pf[8] = {0, 0, 0, 0, 60, 50, 40, 30};
    h.observe(0, pf, 8, 1.0f, 0.0f, 1.0f);
    CHECK_OK(h.step(&sw));
    const int32_t e0 = hf.unit_of_expert(0), e1 = hf.unit_of_expert(1);
    const int32_t e2 = hf.unit_of_expert(2), e3 = hf.unit_of_expert(3);
    bool demoted0 = false, demoted1 = false, demoted2 = false, demoted3 = false;
    for (const Swap& s : sw) {
        demoted0 = demoted0 || s.demote == e0; demoted1 = demoted1 || s.demote == e1;
        demoted2 = demoted2 || s.demote == e2; demoted3 = demoted3 || s.demote == e3;
        h.abandon(s);
    }
    CHECK(!demoted0 && !demoted1);             /* the decode core stays */
    CHECK(demoted2 && demoted3);               /* the rest goes to the prompt */
    CHECK_EQ(sw.size(), (size_t)2);
}

TEST(heat_respects_the_move_budget) {
    HeatFixture hf;
    HeatEngine h;
    HeatParams hp;
    hp.moves_per_step = 3;
    hp.min_gain = 0.5f;
    CHECK_OK(h.init(hf.plan, hp));

    /* Every pooled expert is hot, so the guards refuse nothing and only the move budget can bound
     * the proposals. */
    const int32_t ids[4] = {4, 5, 6, 7};
    const int32_t counts[4] = {20, 20, 20, 20};
    h.observe_ids(0, ids, counts, 4);

    std::vector<Swap> sw;
    CHECK_OK(h.step(&sw));
    CHECK_EQ((int)sw.size(), 3);

    /* No unit appears twice: a proposal marks both halves busy, or the mover would repeat a
     * transfer. */
    for (size_t i = 0; i < sw.size(); ++i)
        for (size_t j = i + 1; j < sw.size(); ++j) {
            CHECK(sw[i].promote != sw[j].promote);
            CHECK(sw[i].demote != sw[j].demote);
        }
}

namespace {

/* A xorshift32 draw below n. */
struct Rnd {
    uint32_t x;
    uint32_t operator()(uint32_t n) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x % n; }
};

/* The heat tests' plan: an embedding and four layers of 16 experts (expert e of `bytes(e)`),
 * expert_tiered with `vram_mib` of VRAM for weights. */
template <class Bytes>
Plan expert_plan(Fixture& f, Bytes bytes, int64_t vram_mib, int64_t host_mib) {
    const rad_weight m = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {m}, false);
    for (int l = 0; l < 4; ++l)
        for (int e = 0; e < 16; ++e) {
            const rad_weight w = f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." +
                                              std::to_string(e) + ".weight",
                                          bytes(e), RAD_ACCESS_CONDITIONAL, l, e);
            f.op("moe_gemm", {w}, false);
        }
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = vram_mib;
    cfg.host_pool_mib = host_mib;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    Plan plan;
    CHECK_OK(Planner(in).plan(&plan));
    return plan;
}

/* What step() must propose: up to `moves` picks on `ref`, a copy of the engine, each pair marked
 * busy as step() marks it. */
std::vector<Swap> repeated_picks(HeatEngine& ref, int moves) {
    std::vector<Swap> want;
    for (int mv = 0; mv < moves; ++mv) {
        Swap sw;
        if (!ref.pick(&sw)) break;
        ref.set_busy(sw.promote, true);
        ref.set_busy(sw.demote, true);
        want.push_back(sw);
    }
    return want;
}

bool same_swaps(const std::vector<Swap>& a, const std::vector<Swap>& b) {
    bool same = a.size() == b.size();
    for (size_t i = 0; same && i < a.size(); ++i)
        same = a[i].promote == b[i].promote && a[i].demote == b[i].demote;
    return same;
}

/* The mover's side of proposed swaps: three in four land, the rest are abandoned. */
void land_or_abandon(HeatEngine& h, const std::vector<Swap>& got, Rnd& rnd) {
    for (const Swap& sw : got) {
        if (rnd(4) == 0) { h.abandon(sw); continue; }
        h.set_tier(sw.promote, Tier::VRAM);
        h.set_tier(sw.demote, Tier::HostPinned);
        h.set_busy(sw.promote, false);
        h.set_busy(sw.demote, false);
    }
}

}  /* namespace */

/* step() ranks every movable unit once and proposes from both ends; pick() states the policy one
 * pair per call. They must agree exactly: same pairs in the same order, same units left busy, same
 * stopping point. Checked over random heats with frequent ties (small integer counts), random busy
 * units, and four layers with differing resident counts, exercising every tie-break. */
TEST(heat_step_proposes_exactly_what_repeated_picks_would) {
    Fixture f;
    const Plan plan = expert_plan(f, [](int) { return 1 * MiB; }, 29, 128);

    Rnd rnd{0x9E3779B9u};
    int agreed = 0;
    for (int trial = 0; trial < 400; ++trial) {
        HeatParams hp;
        hp.moves_per_step = 1 + (int)rnd(8);
        hp.min_gain = (float)rnd(3);
        hp.hysteresis = 1.0f + 0.25f * (float)rnd(3);
        HeatEngine h;
        CHECK_OK(h.init(plan, hp));
        if (!h.enabled()) return;
        const int32_t n_unit = (int32_t)plan.units.size();
        /* Uneven residency across layers exercises the resident-count tie-break. */
        for (int k = 0; k < 6; ++k) {
            const int32_t u = (int32_t)rnd((uint32_t)n_unit);
            h.set_tier(u, h.tier(u) == Tier::VRAM ? Tier::HostPinned : Tier::VRAM);
        }
        for (int l = 0; l < 4; ++l) {
            int32_t ids[16], counts[16];
            for (int e = 0; e < 16; ++e) { ids[e] = e; counts[e] = (int32_t)rnd(4); }
            h.observe_ids(l, ids, counts, 16);
        }
        for (int k = 0; k < 5; ++k) h.set_busy((int32_t)rnd((uint32_t)n_unit), true);

        HeatEngine ref = h;
        const std::vector<Swap> want = repeated_picks(ref, hp.moves_per_step);
        std::vector<Swap> got;
        CHECK_OK(h.step(&got));
        bool same = same_swaps(got, want);
        for (int32_t u = 0; same && u < n_unit; ++u) same = h.busy(u) == ref.busy(u);
        CHECK(same);
        if (same) ++agreed;
    }
    CHECK_EQ(agreed, 400);
}

/* Two slab classes, as on a rank holding an uneven slice of every expert (three blocks of one
 * parity, two of the other), so even and odd experts' units differ in size. A swap stays inside a
 * class (the promotion takes and the demotion frees a slot of that class), each class has its own
 * move budget, and step() still matches repeated picks. */
TEST(heat_swaps_stay_inside_a_slab_class) {
    Fixture f;
    const Plan plan = expert_plan(f, [](int e) { return (e % 2 ? 2 : 3) * MiB; }, 81, 256);
    int expert_classes = 0;
    for (const SlabClass& sc : plan.classes) expert_classes += sc.name.rfind("expert", 0) == 0;
    CHECK_EQ(expert_classes, 2);

    Rnd rnd{0x2545F491u};
    int agreed = 0, crossed = 0, proposed = 0;
    for (int trial = 0; trial < 400; ++trial) {
        HeatParams hp;
        hp.moves_per_step = 1 + (int)rnd(8);
        hp.min_gain = (float)rnd(3);
        hp.hysteresis = 1.0f + 0.25f * (float)rnd(3);
        HeatEngine h;
        CHECK_OK(h.init(plan, hp));
        if (!h.enabled()) return;
        const int32_t n_unit = (int32_t)plan.units.size();
        for (int k = 0; k < 6; ++k) {
            const int32_t u = (int32_t)rnd((uint32_t)n_unit);
            h.set_tier(u, h.tier(u) == Tier::VRAM ? Tier::HostPinned : Tier::VRAM);
        }
        /* Some layers route only one parity, so one class can run out of candidates while the
         * other still has pairs. */
        for (int l = 0; l < 4; ++l) {
            int32_t ids[16], counts[16];
            const int only = (int)rnd(3);
            for (int e = 0; e < 16; ++e) {
                ids[e] = e;
                counts[e] = (only < 2 && e % 2 != only) ? 0 : (int32_t)rnd(5);
            }
            h.observe_ids(l, ids, counts, 16);
        }
        for (int k = 0; k < 5; ++k) h.set_busy((int32_t)rnd((uint32_t)n_unit), true);

        /* Reference: repeated picks, at most `moves_per_step` per class. A pick from a class at
         * its budget is set aside, busy in the copy only. */
        HeatEngine ref = h;
        std::vector<Swap> want;
        std::vector<uint8_t> aside((size_t)n_unit, 0);
        std::vector<int> per(plan.classes.size(), 0);
        for (int guard = 0; guard < n_unit; ++guard) {
            Swap sw;
            if (!ref.pick(&sw)) break;
            ref.set_busy(sw.promote, true);
            ref.set_busy(sw.demote, true);
            int& n = per[(size_t)plan.units[(size_t)sw.promote].slab_class];
            if (n >= hp.moves_per_step) {
                aside[(size_t)sw.promote] = aside[(size_t)sw.demote] = 1;
                continue;
            }
            ++n;
            want.push_back(sw);
        }
        std::vector<Swap> got;
        CHECK_OK(h.step(&got));
        bool same = same_swaps(got, want);
        for (int32_t u = 0; same && u < n_unit; ++u)
            same = aside[(size_t)u] || h.busy(u) == ref.busy(u);
        CHECK(same);
        if (same) ++agreed;
        for (const Swap& sw : got) {
            ++proposed;
            crossed += plan.units[(size_t)sw.promote].slab_class !=
                       plan.units[(size_t)sw.demote].slab_class;
        }
    }
    CHECK_EQ(agreed, 400);
    CHECK_EQ(crossed, 0);
    CHECK(proposed > 0);
}

/* The same agreement across dispatches. step() maintains each layer's two ends incrementally
 * through decays, credits, tier changes and units entering or leaving flight, so a long run mixing
 * all four is compared dispatch by dispatch against pick() on a copy. */
TEST(heat_step_agrees_with_picks_over_a_run_of_dispatches) {
    Fixture f;
    const Plan plan = expert_plan(f, [](int) { return 1 * MiB; }, 29, 128);

    Rnd rnd{0x2545F491u};
    for (int run = 0; run < 20; ++run) {
        HeatParams hp;
        hp.moves_per_step = 1 + (int)rnd(3);
        hp.min_gain = 1.0f + (float)rnd(4);
        hp.hysteresis = 1.0f + 0.25f * (float)rnd(4);
        HeatEngine h;
        CHECK_OK(h.init(plan, hp));
        if (!h.enabled()) return;
        const int32_t n_unit = (int32_t)plan.units.size();
        int agreed = 0, proposed = 0;
        for (int d = 0; d < 300; ++d) {
            /* Per-dispatch histograms: mostly quiet, a few hot experts, occasional bursts. */
            for (int l = 0; l < 4; ++l) {
                int32_t counts[16];
                for (int e = 0; e < 16; ++e)
                    counts[e] = rnd(5) == 0 ? (int32_t)rnd(d % 37 == 0 ? 40 : 6) : 0;
                h.observe(l, counts, 16, 1.0f);
            }
            HeatEngine ref = h;
            const std::vector<Swap> want = repeated_picks(ref, hp.moves_per_step);
            std::vector<Swap> got;
            CHECK_OK(h.step(&got));
            const bool same = same_swaps(got, want);
            CHECK(same);
            if (same) ++agreed;
            proposed += (int)got.size();
            /* Most swaps land, some are abandoned, and occasionally a unit changes tier
             * independently. */
            land_or_abandon(h, got, rnd);
            if (rnd(10) == 0) {
                const int32_t u = (int32_t)rnd((uint32_t)n_unit);
                h.set_tier(u, h.tier(u) == Tier::VRAM ? Tier::HostPinned : Tier::VRAM);
            }
        }
        CHECK_EQ(agreed, 300);
        CHECK(proposed > 0);
    }
}

/* Histograms are matched to units by expert id, so the layouts that could break that are checked:
 * an expert count that is not a whole number of blocks, an expert id no unit holds, an immovable
 * expert, two units naming one expert, a movable unit with a layer but no expert id, one with no
 * layer, and histograms shorter or longer than the layer. Every heat and priced read is compared
 * per dispatch with a per-unit model, and every proposal with pick() on a copy. Layers are skipped
 * at random so step(), not the next observe(), rebuilds an end a tier change invalidated. */
TEST(heat_credits_and_prices_every_layout_the_plan_can_have) {
    Plan plan;
    plan.dynamic = true;
    const int n_ex[5] = {5, 17, 33, 16, 1};
    auto add = [&](int32_t layer, int32_t expert, bool movable, int64_t bytes) {
        MoveUnit mu;
        mu.layer = layer; mu.expert = expert; mu.movable = movable; mu.bytes = bytes;
        mu.tier = plan.units.size() % 3 == 0 ? Tier::VRAM : Tier::HostPinned;
        plan.units.push_back(mu);
        return (int32_t)plan.units.size() - 1;
    };
    /* by_expert[l][e]: the unit a histogram entry credits (the last unit naming it), or -1. */
    std::vector<std::vector<int32_t>> by_expert(5);
    for (int l = 0; l < 5; ++l) {
        by_expert[(size_t)l].assign((size_t)n_ex[l], -1);
        for (int e = 0; e < n_ex[l]; ++e) {
            if (l == 2 && (e == 7 || e == 20)) continue;                 /* a hole */
            by_expert[(size_t)l][(size_t)e] = add(l, e, e % 7 != 6, (int64_t)(1 + l * 64 + e) << 10);
        }
    }
    by_expert[1][3] = add(1, 3, true, 5 << 10);                          /* a second unit for (1, 3) */
    add(3, -1, true, 7 << 10);
    add(3, -1, true, 9 << 10);
    add(-1, -1, true, 11 << 10);
    add(-1, -1, true, 13 << 10);
    add(-1, -1, false, 15 << 10);
    const int32_t n_unit = (int32_t)plan.units.size();

    HeatParams hp;
    hp.moves_per_step = 3;
    HeatEngine h;
    CHECK_OK(h.init(plan, hp));
    CHECK(h.enabled());

    std::vector<float> want((size_t)n_unit, 0.0f);
    uint64_t routed = 0, resident = 0, stream = 0;
    Rnd rnd{0x9E3779B9u};
    int agreed = 0, proposed = 0, compared = 0;
    for (int d = 0; d < 400; ++d) {
        for (int l = 0; l < 5; ++l) {
            if (rnd(6) == 0) continue;
            /* Shorter than, equal to, or longer than the layer; entries past the layer's last
             * expert must be ignored, not read as the next layer's. */
            const int n = std::max(0, n_ex[l] + (int)rnd(9) - 4);
            std::vector<int32_t> counts((size_t)n + 1);   /* never empty: a null histogram is ignored */
            for (int e = 0; e < n; ++e) counts[(size_t)e] = rnd(3) == 0 ? (int)rnd(7) - 1 : 0;
            const float w = rnd(4) == 0 ? 3.0f : 1.0f;
            const uint64_t passes = w >= 1.0f ? (uint64_t)(w + 0.5f) : 1u;
            h.observe(l, counts.data(), n, w);
            for (int32_t u = 0; u < n_unit; ++u)
                if (plan.units[(size_t)u].layer == l) want[(size_t)u] = want[(size_t)u] * hp.decay;
            for (int e = 0; e < std::min(n, n_ex[l]); ++e) {
                const int32_t u = by_expert[(size_t)l][(size_t)e];
                if (u < 0 || counts[(size_t)e] <= 0) continue;
                want[(size_t)u] = want[(size_t)u] + (float)counts[(size_t)e] * w;
                routed += passes;
                if (h.tier(u) == Tier::VRAM) resident += passes;
                else stream += (uint64_t)plan.units[(size_t)u].bytes * passes;
            }
        }
        for (int32_t u = 0; u < n_unit; ++u) {
            if (!plan.units[(size_t)u].movable) continue;
            CHECK_EQ(h.heat(u), want[(size_t)u]);
            ++compared;
        }
        CHECK_EQ(h.stats().routed, routed);
        CHECK_EQ(h.stats().routed_resident, resident);
        CHECK_EQ(h.stats().stream_bytes, stream);

        HeatEngine ref = h;
        const std::vector<Swap> expect = repeated_picks(ref, hp.moves_per_step);
        std::vector<Swap> got;
        CHECK_OK(h.step(&got));
        const bool same = same_swaps(got, expect);
        CHECK(same);
        if (same) ++agreed;
        proposed += (int)got.size();
        land_or_abandon(h, got, rnd);
        if (rnd(5) == 0) {
            const int32_t u = (int32_t)rnd((uint32_t)n_unit);
            h.set_tier(u, h.tier(u) == Tier::VRAM ? Tier::HostPinned : Tier::VRAM);
        }
    }
    CHECK_EQ(agreed, 400);
    CHECK(proposed > 0);
    CHECK(compared > 0);
}

TEST(heat_is_off_when_nothing_is_movable) {
    Fixture f;
    build_dense(f, 4, 1 * MiB, false);
    Config c = base_config();
    c.placement = "all_vram";
    c.vram_weights_mib = 64;
    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));

    HeatEngine h;
    CHECK_OK(h.init(p, HeatParams{}));
    CHECK(!h.enabled());   /* all in VRAM: the mover never runs either */
}

/* ================================================================== the mover */

/* A dispatch's compute work, standing in for the layer's kernels. Every mover test that drives
 * dispatches submits this to the compute stream. With an empty compute stream:
 *
 *   The quarantine barrier is vacuous. It is an event on the compute stream meaning "every kernel
 *   that could still name the freed slot has retired"; on an empty stream it completes before the
 *   mover's transfer starts.
 *
 *   The lead gate is a no-op. Its host wait paces the dispatch thread to the card, and so supplies
 *   the mover with slots; on an empty stream it paces nothing.
 *
 *   The loop outruns the transfers. A transfer takes microseconds and an empty iteration
 *   nanoseconds, so a dispatch-count bound assumes a relation between dispatch rate and link
 *   latency that does not hold (on the host backend the worker may not even be scheduled).
 */
struct ComputeWork {
    static constexpr int64_t kBytes = 2 * 1024 * 1024;
    void* a = nullptr;
    void* b = nullptr;

    ComputeWork() {
        a = rad_dev_alloc(kBytes, RAD_MEM_DEVICE);
        b = rad_dev_alloc(kBytes, RAD_MEM_DEVICE);
    }
    ~ComputeWork() {
        if (a) rad_dev_free(a, RAD_MEM_DEVICE);
        if (b) rad_dev_free(b, RAD_MEM_DEVICE);
    }
    ComputeWork(const ComputeWork&) = delete;
    ComputeWork& operator=(const ComputeWork&) = delete;

    /* Issued right after begin_dispatch, where a layer's launches go: the mover records its
     * ordering gate after them, which is why engine_tick sits at the end of a layer dispatch. */
    void run(RadStream s) const {
        if (a && b) rad_memcpy_async(a, b, kBytes, s);
    }
};

namespace {

/* Loops waiting for the mover are bounded by wall-clock time, not dispatch count. The lead gate
 * paces this thread to the compute stream only; on a loaded machine the host backend's mover
 * worker can go unscheduled for hundreds of dispatches, so a count bound fails spuriously while a
 * deadline fails only if the mover has stopped. */
struct Deadline {
    std::chrono::steady_clock::time_point end;
    explicit Deadline(int seconds = 60)
        : end(std::chrono::steady_clock::now() + std::chrono::seconds(seconds)) {}
    bool passed() const { return std::chrono::steady_clock::now() >= end; }
};

bool any_busy(const HeatEngine& h, const Plan& p) {
    for (int32_t u = 0; u < (int32_t)p.units.size(); ++u)
        if (h.busy(u)) return true;
    return false;
}

}  /* namespace */

TEST(slot_pool_hands_out_and_takes_back) {
    SlotPool s;
    s.init(4, 64);
    CHECK(s.empty());
    CHECK_EQ(s.take(), (int64_t)-1);   /* starvation is the normal steady state, not an error */
    s.add_free(2);
    s.add_free(3);
    CHECK_EQ(s.n_free(), (int64_t)2);
    /* Lowest first, so occupied slots pack toward the bottom and the top can be handed back. */
    CHECK_EQ(s.take(), (int64_t)2);
    CHECK_EQ(s.take(), (int64_t)3);
    CHECK(s.empty());
}

/* take_where returns the lowest free slot the predicate accepts and leaves the others free, still
 * handed out lowest first (Mover::pool_slot_for uses it to keep a layer's pool slots together). */
TEST(a_slot_pool_takes_the_lowest_slot_a_predicate_wants) {
    SlotPool s;
    s.init(8, 64);
    for (int64_t k : {1, 3, 4, 6, 7}) s.add_free(k);
    CHECK_EQ(s.take_where([](int64_t k) { return k % 3 == 0; }), (int64_t)3);
    CHECK_EQ(s.take_where([](int64_t k) { return k == 5; }), (int64_t)-1);   /* not free */
    CHECK_EQ(s.n_free(), (int64_t)4);
    CHECK_EQ(s.take(), (int64_t)1);
    CHECK_EQ(s.take_where([](int64_t k) { return k > 4; }), (int64_t)6);
    CHECK_EQ(s.take(), (int64_t)4);
    CHECK_EQ(s.take(), (int64_t)7);
    CHECK(s.empty());
}

TEST(a_slot_pool_grows_only_into_the_capacity_it_was_given) {
    SlotPool s;
    s.init(2, 64, 5);
    CHECK_EQ(s.size(), (int64_t)2);
    CHECK_EQ(s.capacity(), (int64_t)5);
    CHECK_EQ(s.take(), (int64_t)-1);   /* both live slots are held by the plan */

    s.set_target(4);
    CHECK_EQ(s.size(), (int64_t)4);
    CHECK_EQ(s.n_free(), (int64_t)2);
    CHECK_EQ(s.take(), (int64_t)2);
    CHECK_EQ(s.take(), (int64_t)3);

    s.set_target(99);                  /* clamped to the capacity */
    CHECK_EQ(s.size(), (int64_t)5);
    CHECK_EQ(s.take(), (int64_t)4);
    CHECK_EQ(s.take(), (int64_t)-1);
}

TEST(a_slot_pool_shrinks_past_what_nothing_holds) {
    SlotPool s;
    s.init(2, 64, 6);
    s.set_target(6);
    CHECK_EQ(s.take(), (int64_t)2);
    CHECK_EQ(s.take(), (int64_t)3);
    /* 4 and 5 are free, so the mark falls to 4 at once and stops at held slot 3. */
    s.set_target(0);
    CHECK_EQ(s.size(), (int64_t)4);
    CHECK_EQ(s.n_free(), (int64_t)0);
    CHECK_EQ(s.take(), (int64_t)-1);   /* nothing above the target is handed out */

    s.add_free(3);
    CHECK_EQ(s.size(), (int64_t)3);
    s.add_free(2);
    CHECK_EQ(s.size(), (int64_t)2);    /* the original live set is the floor */
}

TEST(a_slot_a_shrink_stranded_is_never_handed_out_twice) {
    SlotPool s;
    s.init(0, 64, 4);
    s.set_target(4);
    CHECK_EQ(s.n_free(), (int64_t)4);
    s.set_target(2);                   /* 2 and 3 were free, so the mark falls at once */
    CHECK_EQ(s.size(), (int64_t)2);
    CHECK_EQ(s.n_free(), (int64_t)2);
    s.set_target(4);                   /* regrows without duplicating heap entries */
    CHECK_EQ(s.n_free(), (int64_t)4);
    CHECK_EQ(s.take(), (int64_t)0);
    CHECK_EQ(s.take(), (int64_t)1);
    CHECK_EQ(s.take(), (int64_t)2);
    CHECK_EQ(s.take(), (int64_t)3);
    CHECK_EQ(s.take(), (int64_t)-1);
}

TEST(a_slot_pool_regrows_every_slot_a_shrink_dropped) {
    /* A dropped slot that take() skipped on the way to a lower one. */
    {
        SlotPool s;
        s.init(0, 64, 4);
        s.set_target(4);
        s.set_target(2);
        CHECK_EQ(s.take(), (int64_t)0);
        CHECK_EQ(s.take(), (int64_t)1);
        CHECK_EQ(s.take(), (int64_t)-1);   /* 2 and 3 are above the target */
        s.set_target(4);
        CHECK_EQ(s.n_free(), (int64_t)2);
        CHECK_EQ(s.take(), (int64_t)2);
        CHECK_EQ(s.take(), (int64_t)3);
        CHECK_EQ(s.take(), (int64_t)-1);
    }
    /* A slot held above the target at shrink time, freed afterwards. */
    {
        SlotPool s;
        s.init(2, 64, 6);
        s.set_target(6);
        CHECK_EQ(s.take(), (int64_t)2);
        CHECK_EQ(s.take(), (int64_t)3);
        CHECK_EQ(s.take(), (int64_t)4);
        s.set_target(2);
        CHECK_EQ(s.size(), (int64_t)5);    /* the mark stops at the slot 4 holds */
        s.add_free(4);
        CHECK_EQ(s.size(), (int64_t)4);
        s.set_target(6);
        CHECK_EQ(s.size(), (int64_t)6);
        CHECK_EQ(s.n_free(), (int64_t)2);
        CHECK_EQ(s.take(), (int64_t)4);
        CHECK_EQ(s.take(), (int64_t)5);
        CHECK_EQ(s.take(), (int64_t)-1);
        /* The full capacity is back: every slot returned comes out once. */
        for (int64_t k = 2; k < 6; ++k) s.add_free(k);
        CHECK_EQ(s.n_free(), (int64_t)4);
        for (int64_t k = 2; k < 6; ++k) CHECK_EQ(s.take(), k);
        CHECK_EQ(s.take(), (int64_t)-1);
    }
}

TEST(file_tier_alignment_is_the_container_alignment) {
    /* O_DIRECT needs aligned offsets, lengths and buffers, and every RadFileEntry offset is
     * RAD_ALIGN_UNIT-aligned, so the fast path needs no head adjustment. */
    CHECK_EQ(FileTier::direct_align(1), (int64_t)RAD_ALIGN_UNIT);
    CHECK_EQ(FileTier::direct_align(RAD_ALIGN_UNIT), (int64_t)RAD_ALIGN_UNIT);
    CHECK_EQ(FileTier::direct_align(RAD_ALIGN_UNIT + 1), (int64_t)(2 * RAD_ALIGN_UNIT));
    FileTier t;
    CHECK(!t.ok());
    CHECK_EQ(t.read(0, 16, nullptr, 0), RAD_E_STATE);
}

TEST(mover_publishes_addresses_for_every_tier) {
    HeatFixture hf;
    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(hf.f.prog, hf.plan, mc));

    ResidencyTable* rt = m.residency();
    for (rad_weight w = 1; (size_t)w < hf.f.prog.weights.size(); ++w) {
        const WeightSlot* s = rt->lookup(w);
        CHECK(s != nullptr);
        /* Every unit here is in VRAM or the pinned pool, so every weight has an address (a
         * file-tier unit has none until staged). */
        if (s) CHECK(s->ptr != nullptr);
    }
    CHECK(rt->lookup(9999u) == nullptr);
}

namespace {
/* A position-hashed container byte, so a weight read from the wrong offset or copied to the wrong
 * place in its unit mismatches on almost every byte. */
uint8_t container_byte(int64_t i) {
    uint64_t z = (uint64_t)i + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (uint8_t)((z ^ (z >> 31)) >> 56);
}

/* What a published weight holds, read back off the device after the mover's copies. */
bool published_matches(Mover& m, const Program& prog, rad_weight w,
                       const std::vector<uint8_t>& img, RadStream s) {
    const WeightSlot* slot = m.residency()->lookup(w);
    if (!slot || !slot->ptr) return false;
    const WeightInfo& wi = prog.weights[w];
    std::vector<uint8_t> got((size_t)wi.stored_bytes);
    rad_stream_sync(m.transfer_stream());
    if (rad_memcpy_async(got.data(), slot->ptr, wi.stored_bytes, s) < 0) return false;
    rad_stream_sync(s);
    return std::memcmp(got.data(), img.data() + wi.file_offset, (size_t)wi.stored_bytes) == 0;
}
}  /* namespace */

TEST(the_file_stager_reads_each_routed_layer_from_the_container) {
    /* Three routed layers of four 20 MiB experts; 0 and 2 are popular and stay resident, so 1
     * and 3 of each layer are read from the container. This places resident bytes between
     * file-tier ones (skipped, not read through), makes a layer's file-tier part (40 MiB) wider
     * than a read window (32 MiB) so weights split across windows, and leaves each weight a
     * non-whole number of blocks so the memory layout differs from the container's. A hole between
     * layers is skipped too. */
    Fixture f;
    const int64_t gu = 14 * MiB + 1000, dn = 6 * MiB + 24;
    const int L = 3;
    build_moe_layers(f, L, 4, gu, dn);

    int64_t off = 4 * (int64_t)RAD_ALIGN_UNIT;
    int32_t prev = -1;
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w) {
        WeightInfo& wi = f.prog.weights[w];
        if (prev >= 0 && wi.decl.group.layer != prev) off += 2 * MiB;   /* the hole */
        prev = wi.decl.group.layer;
        wi.stored_bytes = wi.logical_bytes;
        wi.file_offset = (uint64_t)off;
        off = align_up(off + wi.stored_bytes, RAD_ALIGN_UNIT);
    }
    std::vector<uint8_t> img((size_t)off);
    for (int64_t i = 0; i < off; ++i) img[(size_t)i] = container_byte(i);
    const std::string path = "place_test_file_tier.rad";
    {
        FILE* fp = std::fopen(path.c_str(), "wb");
        CHECK(fp != nullptr);
        if (!fp) return;
        CHECK_EQ(std::fwrite(img.data(), 1, img.size(), fp), img.size());
        std::fclose(fp);
    }
    {
        DirectFile probe;
        if (probe.open(path.c_str(), RAD_DIO_READ) < 0) {
            std::printf("  SKIP the working directory has no O_DIRECT\n");
            std::remove(path.c_str());
            return;
        }
    }

    std::vector<RadFileProfile> prof;
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < 4; ++e)
            prof.push_back(RadFileProfile{l, e, e == 0 ? 0.5f : e == 2 ? 0.4f : 0.01f, 0.0f});
    Config c = base_config();
    c.placement = "expert_tiered";
    c.deterministic = true;          /* no shadow slots, so residents are exactly the fill's */
    c.vram_weights_mib = 210;
    c.host_pool_mib = (4 * 21 * MiB + RAD_PLACE_FILE_WINDOWS * RAD_PLACE_FILE_WINDOW_BYTES) / MiB + 1;
    c.weights_disk_tier = true;
    PlannerInput in{&f.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    std::vector<std::vector<rad_weight>> file_w((size_t)L), res_w((size_t)L);
    for (const MoveUnit& mu : p.units) {
        if (mu.expert < 0) continue;
        CHECK(mu.tier == ((mu.expert & 1) ? Tier::SSD : Tier::VRAM));
        for (rad_weight w : mu.weights)
            (mu.tier == Tier::SSD ? file_w : res_w)[(size_t)mu.layer].push_back(w);
    }

    Mover m;
    MoverConfig mc;
    mc.container_path = path;
    CHECK_OK(m.init(f.prog, p, mc));
    RadStream s = nullptr;
    CHECK_OK(rad_stream_create(&s, 0));
    CHECK_OK(m.bind_compute_stream(s));
    FileStager fs;
    CHECK_OK(fs.init(f.prog, p, &m));
    CHECK(fs.enabled());
    CHECK_EQ(fs.n_layers(), (size_t)L);

    /* Whether every file-tier weight of layer `l` is published with its container bytes (want),
     * or none is. */
    auto all = [&](int l, bool want) {
        int ok = 0;
        for (rad_weight w : file_w[(size_t)l]) {
            const WeightSlot* slot = m.residency()->lookup(w);
            const bool have = slot && slot->ptr;
            if (have != want) continue;
            if (!want || published_matches(m, f.prog, w, img, s)) ++ok;
        }
        return ok == (int)file_w[(size_t)l].size();
    };
    for (int l = 0; l < L; ++l) CHECK(all(l, false));

    /* Two passes; in the second the stager knows where a pass ends. Op 0 is the embedding and
     * layer l's expert ops are 2l+1 and 2l+2. */
    for (int pass = 0; pass < 2; ++pass) {
        RadBatch b{};
        CHECK(fs.begin_pass(&b));
        bool resync = false;
        CHECK_OK(fs.before_op(0, s, &resync));          /* the pass's first op reads layer 0 */
        CHECK(resync);
        CHECK(all(0, true) && all(1, false) && all(2, false));
        CHECK_OK(fs.before_op(1, s, &resync));          /* layer 0 starts; layer 1 read ahead */
        CHECK(all(0, true) && all(1, true) && all(2, false));
        CHECK_OK(fs.after_op(1, s));
        CHECK_OK(fs.before_op(1, s, &resync));          /* a second slice of layer 0: nothing */
        CHECK(!resync);
        CHECK_OK(fs.before_op(2, s, &resync));
        CHECK_OK(fs.before_op(3, s, &resync));          /* layer 1 starts: 0 released, 2 read */
        CHECK(all(0, false) && all(1, true) && all(2, true));
        CHECK_OK(fs.before_op(4, s, &resync));
        CHECK_OK(fs.before_op(5, s, &resync));          /* layer 2 starts: 1 released */
        CHECK(all(0, false) && all(1, false) && all(2, true));
        CHECK_OK(fs.before_op(6, s, &resync));
        CHECK_OK(fs.end_pass(s));
        for (int l = 0; l < L; ++l) CHECK(all(l, false));
    }
    /* A resident expert is never touched. */
    for (int l = 0; l < L; ++l)
        for (rad_weight w : res_w[(size_t)l]) {
            const WeightSlot* slot = m.residency()->lookup(w);
            CHECK(slot && slot->ptr);
        }
    /* Three layers per pass, every unit read once, and each contiguous run of a window one read:
     * a layer's 40 MiB takes two 32 MiB windows, the first holding expert 1 and the start of
     * expert 3 (two runs, the resident expert 2 between them skipped, not read), the second the
     * rest of expert 3. */
    CHECK_EQ(m.stats().ssd_layers, (uint64_t)(2 * L));
    CHECK_EQ(m.stats().ssd_units, (uint64_t)(2 * L * 2));
    CHECK_EQ(m.stats().ssd_preads, (uint64_t)(2 * L * 3));
    rad_stream_sync(m.transfer_stream());
    rad_stream_destroy(s);
    std::remove(path.c_str());
}

namespace {
/* Every weight of `f` in a container image, each on RAD_ALIGN_UNIT in declared order with a 2 MiB
 * hole between layers, written to `path` with each byte container_byte(offset). Empty when the
 * working directory has no O_DIRECT (the caller skips). */
std::vector<uint8_t> write_container(Fixture& f, const std::string& path) {
    int64_t off = 4 * (int64_t)RAD_ALIGN_UNIT;
    int32_t prev = -1;
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w) {
        WeightInfo& wi = f.prog.weights[w];
        if (prev >= 0 && wi.decl.group.layer != prev) off += 2 * MiB;
        prev = wi.decl.group.layer;
        wi.stored_bytes = wi.logical_bytes;
        wi.file_offset = (uint64_t)off;
        off = align_up(off + wi.stored_bytes, RAD_ALIGN_UNIT);
    }
    std::vector<uint8_t> img((size_t)off);
    for (int64_t i = 0; i < off; ++i) img[(size_t)i] = container_byte(i);
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return {};
    const bool wrote = std::fwrite(img.data(), 1, img.size(), fp) == img.size();
    std::fclose(fp);
    DirectFile probe;
    if (!wrote || probe.open(path.c_str(), RAD_DIO_READ) < 0) {
        std::remove(path.c_str());
        return {};
    }
    return img;
}

/* A routing-count source like Ctx::route_counts_device over a MoE block declared once: one counts
 * buffer that every routed layer's router rewrites (glm5next shares its counts this way), so a
 * read that took the counts before its own layer's router ran would see another layer's. A layer
 * in `missing` has not reported yet. `asked` counts the stager's questions. */
struct SharedCounts {
    int32_t* dev = nullptr;
    int64_t  n = 0;
    std::vector<int32_t> missing;
    int      asked = 0;
    explicit SharedCounts(int64_t n_expert) : n(n_expert) {
        dev = (int32_t*)rad_dev_alloc(n_expert * (int64_t)sizeof(int32_t), RAD_MEM_DEVICE);
    }
    ~SharedCounts() { if (dev) rad_dev_free(dev, RAD_MEM_DEVICE); }
    /* The router of the rows about to run, on the host backend's shared memory. */
    void route(std::initializer_list<int32_t> c) {
        int64_t i = 0;
        for (int32_t v : c) dev[i++] = v;
    }
    static const int32_t* get(void* ud, int32_t layer, int64_t* n_expert) {
        SharedCounts& s = *(SharedCounts*)ud;
        ++s.asked;
        *n_expert = 0;
        if (std::find(s.missing.begin(), s.missing.end(), layer) != s.missing.end()) return nullptr;
        *n_expert = s.n;
        return s.dev;
    }
};

/* What one routed unit's weights are published as right now: the container's bytes, the zero
 * region (a skipped expert), or nothing. */
enum class Pub { Bytes, Zeros, Null, Other };
Pub published(Mover& m, const Plan& p, const Program& prog, int32_t unit,
              const std::vector<uint8_t>& img, RadStream s) {
    Pub got = Pub::Bytes;
    for (rad_weight w : p.units[(size_t)unit].weights) {
        const WeightSlot* slot = m.residency()->lookup(w);
        if (!slot || !slot->ptr) return Pub::Null;
        if (published_matches(m, prog, w, img, s)) continue;
        std::vector<uint8_t> head(256);
        rad_stream_sync(m.transfer_stream());
        if (rad_memcpy_async(head.data(), slot->ptr, (int64_t)head.size(), s) < 0) return Pub::Other;
        rad_stream_sync(s);
        bool zero = true;
        for (uint8_t v : head) zero = zero && v == 0;
        got = zero ? Pub::Zeros : Pub::Other;
    }
    return got;
}

int32_t unit_at(const Plan& p, int32_t layer, int32_t expert) {
    for (int32_t i = 0; i < (int32_t)p.units.size(); ++i)
        if (p.units[(size_t)i].layer == layer && p.units[(size_t)i].expert == expert) return i;
    return -1;
}
}  /* namespace */

/* A layer is read with the counts its own router wrote, at its own trigger. Three routed layers
 * of four 3 MiB experts, 1 and 3 on the file tier, every router writing one shared counts buffer.
 * A read taken before a layer's router ran -- at the pass's first op, or ahead at the previous
 * layer's trigger -- would filter the layer by another layer's counts and leave a routed expert
 * to be computed from the zero region. A second slice of a layer's rows routes again, and what it
 * routes that the first did not is read then. */
TEST(the_file_stager_reads_a_layer_with_the_counts_its_own_router_wrote) {
    Fixture f;
    const int L = 3;
    build_moe_layers(f, L, 4, 2 * MiB + 1000, MiB + 24);
    f.prog.meta.n_expert = 4;
    const std::string path = "place_test_counts.rad";
    const std::vector<uint8_t> img = write_container(f, path);
    if (img.empty()) {
        std::printf("  SKIP the working directory has no O_DIRECT\n");
        return;
    }
    std::vector<RadFileProfile> prof;
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < 4; ++e)
            prof.push_back(RadFileProfile{l, e, e == 0 ? 0.5f : e == 2 ? 0.4f : 0.01f, 0.0f});
    /* Six residents, the two file buffers and the embedding fill the card; the host pool is the
     * file tier's staging and nothing more. */
    const int64_t stride = align_up(align_up(2 * MiB + 1000, RAD_ALIGN_UNIT) + MiB + 24,
                                    RAD_ALIGN_UNIT);
    Config c = base_config();
    c.placement = "expert_tiered";
    c.deterministic = true;
    c.vram_weights_mib = 32;
    c.host_pool_mib = (RAD_PLACE_FILE_STAGE_SLOTS * stride +
                       RAD_PLACE_FILE_WINDOWS * RAD_PLACE_FILE_WINDOW_BYTES) / MiB + 1;
    c.weights_disk_tier = true;
    PlannerInput in{&f.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    for (const MoveUnit& mu : p.units)
        if (mu.expert >= 0) CHECK(mu.tier == ((mu.expert & 1) ? Tier::SSD : Tier::VRAM));

    Mover m;
    MoverConfig mc;
    mc.container_path = path;
    CHECK_OK(m.init(f.prog, p, mc));
    RadStream s = nullptr;
    CHECK_OK(rad_stream_create(&s, 0));
    CHECK_OK(m.bind_compute_stream(s));
    SharedCounts counts(4);
    /* What the last pass's last router left: both file-tier experts of every layer routed. */
    counts.route({0, 1, 0, 1});
    FileStager fs;
    CHECK_OK(fs.init(f.prog, p, &m, &SharedCounts::get, &counts));
    REQUIRE_EQ(fs.n_layers(), (size_t)L);
    auto pub = [&](int l, int e) { return published(m, p, f.prog, unit_at(p, l, e), img, s); };
    auto none = [&](int l) { return pub(l, 1) == Pub::Null && pub(l, 3) == Pub::Null; };

    /* Op 0 is the embedding; layer l's expert ops are 2l+1 and 2l+2. */
    RadBatch b{};
    CHECK(fs.begin_pass(&b));
    bool resync = false;
    CHECK_OK(fs.before_op(0, s, &resync));
    /* Nothing yet: no counts for layer 0 exist before its router has run. */
    CHECK(!resync);
    for (int l = 0; l < L; ++l) CHECK(none(l));

    counts.route({0, 2, 0, 0});                       /* layer 0's router: expert 1 only */
    CHECK_OK(fs.before_op(1, s, &resync));
    CHECK(resync);
    CHECK(pub(0, 1) == Pub::Bytes);
    CHECK(pub(0, 3) == Pub::Zeros);                   /* not routed: the zero region, not read */
    CHECK(none(1));                                   /* layer 1's router has not run */
    CHECK(none(2));
    CHECK_OK(fs.after_op(1, s));
    /* A second slice of layer 0's rows that routes nothing new reads and publishes nothing. */
    const int64_t waits0 = fs.waits();
    counts.route({0, 5, 0, 0});
    CHECK_OK(fs.before_op(1, s, &resync));
    CHECK(!resync);
    CHECK_EQ(fs.waits(), waits0);
    CHECK(pub(0, 1) == Pub::Bytes && pub(0, 3) == Pub::Zeros);
    CHECK_OK(fs.after_op(1, s));
    CHECK_OK(fs.before_op(2, s, &resync));

    counts.route({0, 0, 0, 5});                       /* layer 1's router: expert 3 only */
    CHECK_OK(fs.before_op(3, s, &resync));
    CHECK(none(0));                                   /* released */
    CHECK(pub(1, 3) == Pub::Bytes);
    CHECK(pub(1, 1) == Pub::Zeros);
    CHECK(none(2));
    /* A second slice of layer 1's rows routes expert 1 as well: read now, and waited on. */
    const int64_t waits = fs.waits();
    counts.route({0, 7, 0, 0});
    CHECK_OK(fs.before_op(3, s, &resync));
    CHECK(resync);
    CHECK_EQ(fs.waits(), waits + 1);
    CHECK(pub(1, 1) == Pub::Bytes);
    CHECK(pub(1, 3) == Pub::Bytes);
    /* A third routes nothing new: no read, no wait. */
    counts.route({0, 0, 0, 1});
    CHECK_OK(fs.before_op(3, s, &resync));
    CHECK(!resync);
    CHECK_EQ(fs.waits(), waits + 1);
    CHECK_OK(fs.before_op(4, s, &resync));

    counts.route({0, 1, 0, 1});
    CHECK_OK(fs.before_op(5, s, &resync));
    CHECK(none(0) && none(1));
    CHECK(pub(2, 1) == Pub::Bytes && pub(2, 3) == Pub::Bytes);
    CHECK_OK(fs.before_op(6, s, &resync));
    CHECK_OK(fs.end_pass(s));
    for (int l = 0; l < L; ++l) CHECK(none(l));
    /* Two experts skipped at a trigger (layer 0's 3, layer 1's 1), one of them read by the
     * second slice; five units read, each once. */
    CHECK_EQ(m.stats().ssd_skipped_units, (uint64_t)2);
    CHECK_EQ(m.stats().ssd_units, (uint64_t)5);

    /* A layer the source has no counts for (it has not reported) is read whole, so it can be read
     * ahead as before: layer 1 at layer 0's trigger. A counted one is not. */
    counts.missing = {1};
    CHECK(fs.begin_pass(&b));
    CHECK_OK(fs.before_op(0, s, &resync));
    counts.route({0, 0, 0, 3});
    CHECK_OK(fs.before_op(1, s, &resync));
    CHECK(pub(0, 3) == Pub::Bytes && pub(0, 1) == Pub::Zeros);
    CHECK(pub(1, 1) == Pub::Bytes && pub(1, 3) == Pub::Bytes);
    CHECK(none(2));
    CHECK_OK(fs.before_op(2, s, &resync));
    CHECK_OK(fs.before_op(3, s, &resync));
    CHECK(pub(1, 1) == Pub::Bytes && pub(1, 3) == Pub::Bytes);
    CHECK(none(2));
    CHECK_OK(fs.before_op(4, s, &resync));
    counts.route({0, 4, 0, 0});
    CHECK_OK(fs.before_op(5, s, &resync));
    CHECK(pub(2, 1) == Pub::Bytes && pub(2, 3) == Pub::Zeros);
    CHECK_OK(fs.before_op(6, s, &resync));
    CHECK_OK(fs.end_pass(s));
    for (int l = 0; l < L; ++l) CHECK(none(l));

    /* With no layer counted, the first one is read at the pass's first op, as before. */
    counts.missing = {0, 1, 2};
    CHECK(fs.begin_pass(&b));
    CHECK_OK(fs.before_op(0, s, &resync));
    CHECK(resync);
    CHECK(pub(0, 1) == Pub::Bytes && pub(0, 3) == Pub::Bytes);
    CHECK(none(1));
    CHECK_OK(fs.end_pass(s));
    for (int l = 0; l < L; ++l) CHECK(none(l));

    /* A pass whose rows route nearly every expert -- 64 rows an expert on average, here four
     * experts at top-1, so 256 rows -- is read whole and ahead like a layer without counts: the
     * counts are never asked for, so no trigger drains the stream, though they are there. One
     * row fewer is read exactly. */
    f.prog.meta.n_expert_used = 1;
    counts.missing.clear();
    FileStager wf;
    CHECK_OK(wf.init(f.prog, p, &m, &SharedCounts::get, &counts));
    CHECK_EQ(wf.whole_rows(), (int64_t)256);
    CHECK_EQ(fs.whole_rows(), (int64_t)0);            /* top-k unknown: always exact */
    counts.route({0, 0, 0, 0});                       /* routes nothing, were it asked */
    const int asked = counts.asked;
    RadBatch big{};
    big.n_tok = 256;
    CHECK(wf.begin_pass(&big));
    CHECK_OK(wf.before_op(0, s, &resync));
    CHECK(resync);
    CHECK(pub(0, 1) == Pub::Bytes && pub(0, 3) == Pub::Bytes);
    CHECK(none(1));
    CHECK_OK(wf.before_op(1, s, &resync));
    CHECK(pub(0, 1) == Pub::Bytes && pub(0, 3) == Pub::Bytes);
    CHECK(pub(1, 1) == Pub::Bytes && pub(1, 3) == Pub::Bytes);   /* ahead, at layer 0's trigger */
    CHECK_OK(wf.before_op(1, s, &resync));             /* another slice: nothing left to read */
    CHECK(!resync);
    CHECK_OK(wf.before_op(2, s, &resync));
    CHECK_OK(wf.before_op(3, s, &resync));
    CHECK(none(0));
    CHECK(pub(2, 1) == Pub::Bytes && pub(2, 3) == Pub::Bytes);
    for (rad_op op = 4; op <= 6; ++op) CHECK_OK(wf.before_op(op, s, &resync));
    CHECK_OK(wf.end_pass(s));
    CHECK_EQ(counts.asked, asked);
    for (int l = 0; l < L; ++l) CHECK(none(l));

    big.n_tok = 255;
    CHECK(wf.begin_pass(&big));
    CHECK_OK(wf.before_op(0, s, &resync));
    CHECK(none(0));
    counts.route({0, 2, 0, 0});
    CHECK_OK(wf.before_op(1, s, &resync));
    CHECK(pub(0, 1) == Pub::Bytes && pub(0, 3) == Pub::Zeros);
    CHECK(none(1));
    CHECK(counts.asked > asked);
    CHECK_OK(wf.end_pass(s));

    rad_stream_sync(m.transfer_stream());
    rad_stream_destroy(s);
    std::remove(path.c_str());
}

/* The pool is a cache of the file tier under a dynamic plan. A read that finds it full gives its
 * coldest pooled unit back to the file tier when that unit is colder than the one read, never one
 * of the layer being read or of one whose ops are about to run; the unit given back -- here one
 * the plan put in the pool, in a layer with nothing on the file tier -- is read back by its own
 * layer's trigger; and a read whose only copy is a deposit is waited on before the layer's ops. */
TEST(a_full_pool_gives_back_its_coldest_unit_and_the_stager_reads_it_again) {
    Fixture f;
    const int L = 3;
    build_moe_layers(f, L, 4, MiB + 1000, MiB / 2 + 24);
    f.prog.meta.n_expert = 4;
    const std::string path = "place_test_cache.rad";
    const std::vector<uint8_t> img = write_container(f, path);
    if (img.empty()) {
        std::printf("  SKIP the working directory has no O_DIRECT\n");
        return;
    }
    /* Rank order: layer 0's experts, then layer 1's, then layer 2's. Layer 0's four fill the
     * pool and the rest go to the file tier, so layer 0 has nothing there. The card holds the
     * embedding and the two file buffers; a resident would also need a hot-cache shadow slot,
     * and the plan has no room for the pair. */
    std::vector<RadFileProfile> prof;
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < 4; ++e)
            prof.push_back(RadFileProfile{l, e, 0.9f - 0.3f * (float)l - 0.05f * (float)e, 0.0f});
    const int64_t stride = align_up(align_up(MiB + 1000, RAD_ALIGN_UNIT) + MiB / 2 + 24,
                                    RAD_ALIGN_UNIT);
    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 15;
    const int64_t reserve = RAD_PLACE_FILE_STAGE_SLOTS * stride +
                            RAD_PLACE_FILE_WINDOWS * RAD_PLACE_FILE_WINDOW_BYTES;
    c.host_pool_mib = (reserve + 4 * stride) / MiB + 1;
    c.weights_disk_tier = true;
    PlannerInput in{&f.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    REQUIRE(p.dynamic);
    auto tier_of = [&](int l, int e) { return p.units[(size_t)unit_at(p, l, e)].tier; };
    for (int e = 0; e < 4; ++e) {
        REQUIRE(tier_of(0, e) == Tier::HostPinned);
        REQUIRE(tier_of(1, e) == Tier::SSD);
        REQUIRE(tier_of(2, e) == Tier::SSD);
    }

    Mover m;
    MoverConfig mc;
    mc.container_path = path;
    CHECK_OK(m.init(f.prog, p, mc));
    RadStream s = nullptr;
    CHECK_OK(rad_stream_create(&s, 0));
    CHECK_OK(m.bind_compute_stream(s));
    HeatEngine h;
    CHECK_OK(h.init(p, HeatParams{}));
    REQUIRE(h.enabled());
    SharedCounts counts(4);
    FileStager fs;
    CHECK_OK(fs.init(f.prog, p, &m, &SharedCounts::get, &counts));
    /* Layer 0 is covered though the plan put none of it on the file tier: a deposit may give its
     * pooled units back to the file tier. */
    REQUIRE_EQ(fs.n_layers(), (size_t)L);
    auto pub = [&](int l, int e) { return published(m, p, f.prog, unit_at(p, l, e), img, s); };

    /* Where the pooled units are published: their pool slots, which this test never fills (the
     * load phase does), so they are compared by address. */
    auto addr = [&](int l, int e) {
        return m.residency()->lookup(p.units[(size_t)unit_at(p, l, e)].weights.front())->ptr;
    };
    void* const pooled[3] = { addr(0, 1), addr(0, 2), addr(0, 3) };
    for (void* q : pooled) CHECK(q != nullptr);

    /* Layer 2's expert 0 has routed before; nothing else has. */
    const int32_t hist[4] = {3, 0, 0, 0};
    h.observe(2, hist, 4);
    CHECK_OK(m.begin_dispatch(1, &h));

    RadBatch b{};
    bool resync = false;
    CHECK(fs.begin_pass(&b));
    CHECK_OK(fs.before_op(0, s, &resync));
    counts.route({1, 0, 0, 0});
    CHECK_OK(fs.before_op(1, s, &resync));            /* layer 0: nothing on the file tier */
    CHECK(!resync);
    CHECK_OK(fs.before_op(2, s, &resync));
    /* Layer 1's expert 2 is as cold as every pooled unit: not worth a slot, read into the
     * buffer. */
    counts.route({0, 0, 2, 0});
    CHECK_OK(fs.before_op(3, s, &resync));
    CHECK(pub(1, 2) == Pub::Bytes);
    CHECK_EQ(m.stats().pool_evictions, (uint64_t)0);
    CHECK_OK(fs.before_op(4, s, &resync));
    /* Layer 2's expert 0 is warmer: the coldest pooled unit outside layer 2 goes back to the file
     * tier, the lowest of the equally cold ones -- layer 0's expert 0 -- and its weights point at
     * the zero region until its own layer reads it. */
    counts.route({3, 0, 0, 0});
    CHECK_OK(fs.before_op(5, s, &resync));
    CHECK(pub(2, 0) == Pub::Bytes);
    CHECK_EQ(m.stats().pool_evictions, (uint64_t)1);
    CHECK(pub(0, 0) == Pub::Zeros);
    CHECK(m.on_file_tier({unit_at(p, 0, 0)}));
    CHECK(addr(0, 1) == pooled[0] && addr(0, 2) == pooled[1] && addr(0, 3) == pooled[2]);
    CHECK_OK(fs.before_op(6, s, &resync));
    CHECK_OK(fs.end_pass(s));

    /* The pool slot it gave up comes back after its quarantine. */
    for (int d = 2; d < 5; ++d) {
        CHECK_OK(rad_stream_sync(s));
        CHECK_OK(m.begin_dispatch(d, &h));
    }

    /* Layer 0's trigger routes the unit back: it is read into the free pool slot -- a read
     * whose only copy is that deposit, which the stream waits on all the same. */
    CHECK(fs.begin_pass(&b));
    CHECK_OK(fs.before_op(0, s, &resync));
    counts.route({1, 0, 0, 0});
    const int64_t waits = fs.waits();
    CHECK_OK(fs.before_op(1, s, &resync));
    CHECK(resync);
    CHECK_EQ(m.stats().ssd_deposits, (uint64_t)1);
    CHECK_EQ(fs.waits(), waits + 1);
    CHECK(pub(0, 0) == Pub::Bytes);
    CHECK(!m.on_file_tier({unit_at(p, 0, 0)}));
    counts.route({0, 0, 0, 0});
    for (rad_op op = 2; op <= 6; ++op) CHECK_OK(fs.before_op(op, s, &resync));
    CHECK_OK(fs.end_pass(s));
    /* A deposit outlives the pass: the unit stays in its pool slot. */
    CHECK(pub(0, 0) == Pub::Bytes);

    rad_stream_sync(m.transfer_stream());
    rad_stream_sync(s);
    rad_stream_destroy(s);
    std::remove(path.c_str());
}

/* A layer with nothing on the file tier is held by neither buffer, yet its ops are about to be
 * issued: a read-ahead of the next layer that finds the pool full must not give one of its pooled
 * units back (the weights would point at the zero region for an op still to come), while the same
 * pass's read-ahead from the next layer on is free to take it. */
TEST(a_read_ahead_never_takes_a_pooled_unit_of_the_layer_about_to_run) {
    Fixture f;
    const int L = 3;
    build_moe_layers(f, L, 4, MiB + 1000, MiB / 2 + 24);
    f.prog.meta.n_expert = 4;
    const std::string path = "place_test_cache2.rad";
    const std::vector<uint8_t> img = write_container(f, path);
    if (img.empty()) {
        SKIP("the working directory has no O_DIRECT");
    }
    /* Rank order: layer 0's experts, then layer 1's, then layer 2's. Layer 0's four fill the
     * pool and the rest go to the file tier, so layer 0 has nothing there. The card holds the
     * embedding and the two file buffers; a resident would also need a hot-cache shadow slot,
     * and the plan has no room for the pair. */
    std::vector<RadFileProfile> prof;
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < 4; ++e)
            prof.push_back(RadFileProfile{l, e, 0.9f - 0.3f * (float)l - 0.05f * (float)e, 0.0f});
    const int64_t stride = align_up(align_up(MiB + 1000, RAD_ALIGN_UNIT) + MiB / 2 + 24,
                                    RAD_ALIGN_UNIT);
    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 15;
    const int64_t reserve = RAD_PLACE_FILE_STAGE_SLOTS * stride +
                            RAD_PLACE_FILE_WINDOWS * RAD_PLACE_FILE_WINDOW_BYTES;
    c.host_pool_mib = (reserve + 4 * stride) / MiB + 1;
    c.weights_disk_tier = true;
    PlannerInput in{&f.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    REQUIRE(p.dynamic);
    auto tier_of = [&](int l, int e) { return p.units[(size_t)unit_at(p, l, e)].tier; };
    for (int e = 0; e < 4; ++e) {
        REQUIRE(tier_of(0, e) == Tier::HostPinned);
        REQUIRE(tier_of(1, e) == Tier::SSD);
        REQUIRE(tier_of(2, e) == Tier::SSD);
    }

    Mover m;
    MoverConfig mc;
    mc.container_path = path;
    CHECK_OK(m.init(f.prog, p, mc));
    RadStream s = nullptr;
    CHECK_OK(rad_stream_create(&s, 0));
    CHECK_OK(m.bind_compute_stream(s));
    HeatEngine h;
    CHECK_OK(h.init(p, HeatParams{}));
    REQUIRE(h.enabled());
    SharedCounts counts(4);
    FileStager fs;
    CHECK_OK(fs.init(f.prog, p, &m, &SharedCounts::get, &counts));
    /* Layer 0 is covered though the plan put none of it on the file tier: a deposit may give its
     * pooled units back to the file tier. */
    REQUIRE_EQ(fs.n_layers(), (size_t)L);
    auto pub = [&](int l, int e) { return published(m, p, f.prog, unit_at(p, l, e), img, s); };

    /* Where the pooled units are published: their pool slots, which this test never fills (the
     * load phase does), so they are compared by address. */
    auto addr = [&](int l, int e) {
        return m.residency()->lookup(p.units[(size_t)unit_at(p, l, e)].weights.front())->ptr;
    };
    void* const pooled[3] = { addr(0, 1), addr(0, 2), addr(0, 3) };
    for (void* q : pooled) CHECK(q != nullptr);

    void* const pooled0 = addr(0, 0);
    /* Layers 1 and 2 are read whole, ahead (no counts for them); each has one warm expert. */
    counts.missing = {1, 2};
    const int32_t hist1[4] = {0, 0, 5, 0}, hist2[4] = {3, 0, 0, 0};
    h.observe(1, hist1, 4);
    h.observe(2, hist2, 4);
    CHECK_OK(m.begin_dispatch(1, &h));

    RadBatch b{};
    bool resync = false;
    CHECK(fs.begin_pass(&b));
    CHECK_OK(fs.before_op(0, s, &resync));
    counts.route({1, 0, 0, 0});
    CHECK_OK(fs.before_op(1, s, &resync));            /* layer 0 starts; layer 1 read ahead */
    CHECK_EQ(m.stats().pool_evictions, (uint64_t)0);
    CHECK(addr(0, 0) == pooled0);
    CHECK(addr(0, 1) == pooled[0] && addr(0, 2) == pooled[1] && addr(0, 3) == pooled[2]);
    CHECK(pub(1, 2) == Pub::Bytes);
    CHECK_OK(fs.before_op(2, s, &resync));
    CHECK_OK(fs.before_op(3, s, &resync));            /* layer 1 starts; layer 2 read ahead */
    CHECK_EQ(m.stats().pool_evictions, (uint64_t)1);
    CHECK(pub(2, 0) == Pub::Bytes);
    CHECK_OK(fs.before_op(4, s, &resync));
    CHECK_OK(fs.before_op(5, s, &resync));
    CHECK_OK(fs.before_op(6, s, &resync));
    CHECK_OK(fs.end_pass(s));

    /* A read-ahead the pass never reaches still copied (a deposit into the pool, say), and the
     * stream is ordered behind it when the pass ends. Once the slot layer 0 gave up is back, layer
     * 1 is read ahead at layer 0's trigger and the pass stops there. */
    for (int d = 2; d < 5; ++d) {
        CHECK_OK(rad_stream_sync(s));
        CHECK_OK(m.begin_dispatch(d, &h));
    }
    CHECK(fs.begin_pass(&b));
    CHECK_OK(fs.before_op(0, s, &resync));
    counts.route({1, 0, 0, 0});
    CHECK_OK(fs.before_op(1, s, &resync));
    const int64_t waits = fs.waits();
    CHECK_OK(fs.end_pass(s));
    CHECK_EQ(fs.waits(), waits + 1);

    rad_stream_sync(m.transfer_stream());
    rad_stream_sync(s);
    rad_stream_destroy(s);
    std::remove(path.c_str());
}

TEST(mover_promotes_and_demotes_through_the_shadow_slots) {
    HeatFixture hf;
    HeatEngine h;
    HeatParams hp;
    CHECK_OK(h.init(hf.plan, hp));

    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(hf.f.prog, hf.plan, mc));

    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));

    const int32_t hot = hf.unit_of_expert(4);
    const rad_weight hw = hf.plan.units[(size_t)hot].weights.front();
    void* before = m.residency()->lookup(hw)->ptr;
    const uint32_t gen_before = m.residency()->lookup(hw)->generation;

    /* Every pooled expert is wanted. Each iteration is a whole dispatch (retire, observe, decide,
     * issue), as a real caller runs it; slot supply only turns over if all four repeat.
     *
     * The pool free list starts empty, so the first round can only promote, into the shadow slot.
     * The pool slot that frees is available only after its copy lands and its quarantine clears,
     * many iterations later on a card. A loop that stops issuing early would never see a demotion
     * on a card, yet pass on the host backend where copies land within the dispatch; hence the
     * loop keeps issuing until both happen. */
    ComputeWork work;
    const int32_t ids[4] = {4, 5, 6, 7};
    const int32_t counts[4] = {10, 10, 10, 10};
    int d = 0;
    for (Deadline dl; !dl.passed(); ++d) {
        CHECK_OK(m.begin_dispatch(d, &h));
        work.run(compute);
        h.observe_ids(0, ids, counts, 4);
        std::vector<Swap> sw;
        CHECK_OK(h.step(&sw));
        for (const Swap& s : sw) m.issue(s, &h);
        if (m.stats().promotions >= 1 && m.stats().demotions >= 1) break;
    }
    /* Bounded, not exact: retire() publishes only transfers that have landed (it polls
     * rad_event_query), so the dispatch count depends on the link. Only convergence and both
     * halves of the swap are asserted. */

    CHECK(m.stats().promotions >= 1);
    CHECK(m.stats().demotions >= 1);
    CHECK(m.stats().h2d_bytes > 0);
    CHECK(m.stats().d2h_bytes > 0);
    /* The first round found no pool slot for its demotion, and the starvation counter records it. */
    CHECK(m.stats().starved_pool >= 1);

    const WeightSlot* after = m.residency()->lookup(hw);
    CHECK(after->ptr != before);
    CHECK(after->generation > gen_before);
    CHECK(h.tier(hot) == Tier::VRAM);

    /* Once the mover is quiescent nothing is left busy: every proposal was published or handed
     * back. A unit may still be busy when the loop above breaks (`busy` clears when the slot
     * leaves quarantine, several dispatches after the copy lands), so stop proposing and keep
     * retiring until it settles. */
    for (Deadline dl; any_busy(h, hf.plan) && !dl.passed(); ++d) {
        CHECK_OK(m.begin_dispatch(d, &h));
        work.run(compute);
    }
    for (int32_t u = 0; u < (int32_t)hf.plan.units.size(); ++u) CHECK(!h.busy(u));

    rad_stream_destroy(compute);
}

namespace {
int32_t resident_count(const HeatEngine& h, const Plan& p) {
    int32_t n = 0;
    for (int32_t u = 0; u < (int32_t)p.units.size(); ++u)
        if (h.tier(u) == Tier::VRAM) ++n;
    return n;
}
}  /* namespace */

/* ---- the loan. The KV cache lends the slab its unused VRAM, in place. A plain device allocation
 * stands in for the cache's carve: the mover is given the stretches and a loan in tokens, and
 * nothing about what the owner keeps there. */
namespace {
struct Loan {
    static constexpr int64_t kStrip = 4 * MiB;
    static constexpr int64_t kUnitBytes = 64 * 1024;   /* bytes of a stretch per owner unit */
    static constexpr int64_t kUnitTokens = 16;
    void* mem = nullptr;
    std::vector<LoanStrip> strips;
    Loan() {
        mem = rad_dev_alloc(2 * kStrip, RAD_MEM_DEVICE);
        for (int k = 0; k < 2; ++k) {
            LoanStrip st;
            st.top = (char*)mem + (k + 1) * kStrip;
            st.bytes = kStrip;
            st.unit_bytes = kUnitBytes;
            st.unit_tokens = kUnitTokens;
            strips.push_back(st);
        }
    }
    ~Loan() { if (mem) rad_dev_free(mem, RAD_MEM_DEVICE); }
    bool inside(const void* p) const {
        return (const char*)p >= (const char*)mem && (const char*)p < (const char*)mem + 2 * kStrip;
    }
    /* Everything the stretches can hold. */
    static constexpr int64_t kAll = kStrip / kUnitBytes * kUnitTokens;
};

struct LoanRig {
    HeatFixture hf;
    HeatEngine  h;
    Mover       m;
    Loan        loan;
    RadStream   compute = nullptr;
    ComputeWork work;
    int         d = 0;
    int32_t     planned = 0;
    /* None by default: on a slab this small the production count would leave most of the loan
     * empty. Tests of turnover set their own. */
    int         turnover = 0;

    explicit LoanRig(int n_expert = 8) : hf(n_expert) {}

    int build() {
        HeatParams hp;
        RAD_TRY(h.init(hf.plan, hp));
        MoverConfig mc;
        mc.turnover_slots = turnover;
        RAD_TRY(m.init(hf.f.prog, hf.plan, mc));
        RAD_TRY(rad_stream_create(&compute, 0));
        RAD_TRY(m.bind_compute_stream(compute));
        RAD_TRY(m.lend_from(Mover::kLendKV, loan.strips));
        planned = resident_count(h, hf.plan);
        return RAD_OK;
    }
    ~LoanRig() { if (compute) { rad_stream_sync(compute); rad_stream_destroy(compute); } }

    /* One dispatch as the engine runs it: retire, the step's work, then the loan's fill. */
    int dispatch() {
        RAD_TRY(m.begin_dispatch(d++, &h));
        work.run(compute);
        return m.balance(&h);
    }
    int32_t pooled() const {
        int32_t n = 0;
        for (int32_t u = 0; u < (int32_t)hf.plan.units.size(); ++u)
            if (hf.plan.units[(size_t)u].tier == Tier::HostPinned &&
                hf.plan.units[(size_t)u].movable) ++n;
        return n;
    }
    const void* addr(int32_t u) {
        return m.residency()->lookup(hf.plan.units[(size_t)u].weights.front())->ptr;
    }
};
}  /* namespace */

/* Lever KSL (RADIANCE_KVRAM_LEND=1, tp8 loop D138): the KVRAM slot cache lends as a second token lender (Mover::kLendSlots)
 * beside the KV cache, into the same slab: each lender's loan fills only its own stretches, a recall of one leaves the other's
 * units where they are, a reclaim to 0 empties its memory (loan_held 0, no unit addressed inside it), and it is carved once. */
TEST(the_kvram_slot_cache_lends_beside_the_kv_cache_and_recalls_alone) {
    LoanRig r(24);
    CHECK_OK(r.build());                    /* lends kLendKV from r.loan */
    Loan slots;                             /* the slot cache's stretches */
    CHECK_OK(r.m.lend_from(Mover::kLendSlots, slots.strips));
    CHECK_EQ(r.m.lend_from(Mover::kLendSlots, slots.strips), RAD_E_STATE);   /* carved once */
    CHECK(r.m.loan_ceiling(Mover::kLendSlots) > 0);
    CHECK_EQ(r.m.loan_held(Mover::kLendSlots), (int64_t)0);
    auto count = [&](int* in_s, int* in_k) {
        *in_s = *in_k = 0;
        for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u) {
            *in_s += slots.inside(r.addr(u));
            *in_k += r.loan.inside(r.addr(u));
        }
    };
    /* only the slot cache lends: every unit the fill moves lands in its stretches, none in the KV cache's */
    CHECK_OK(r.m.set_loan(Mover::kLendSlots, Loan::kAll));
    for (Deadline dl; (r.m.flex_used_bytes() == 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();) CHECK_OK(r.dispatch());
    int in_s = 0, in_k = 0;
    count(&in_s, &in_k);
    CHECK(in_s > 0);
    CHECK_EQ(in_k, 0);
    CHECK(r.m.loan_held(Mover::kLendSlots) > 0);
    CHECK_EQ(r.m.loan_held(Mover::kLendKV), (int64_t)0);
    /* a reclaim to 0 empties the slot cache's memory: nothing held, no unit addressed inside it */
    CHECK_OK(r.m.reclaim(Mover::kLendSlots, 0, &r.h));
    CHECK_EQ(r.m.loan_held(Mover::kLendSlots), (int64_t)0);
    int s0 = 0, k0 = 0;
    count(&s0, &k0);
    CHECK_EQ(s0, 0);
    CHECK_EQ(k0, 0);
    /* the KV cache's loan fills its own stretches; the slot cache's loan offered again then moves none of those units */
    CHECK_OK(r.m.set_loan(Mover::kLendKV, Loan::kAll));
    for (Deadline dl; (r.m.loan_held(Mover::kLendKV) == 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();) CHECK_OK(r.dispatch());
    int s1 = 0, k1 = 0;
    count(&s1, &k1);
    CHECK(k1 > 0);
    CHECK_EQ(s1, 0);
    CHECK_OK(r.m.set_loan(Mover::kLendSlots, Loan::kAll));
    for (int k = 0; k < 6; ++k) CHECK_OK(r.dispatch());
    for (Deadline dl; any_busy(r.h, r.hf.plan) && !dl.passed();) CHECK_OK(r.dispatch());
    int s2 = 0, k2 = 0;
    count(&s2, &k2);
    CHECK_EQ(k2, k1);
    std::printf("  KSL lender: %d units in the slot cache's stretches alone (KV %d); after its reclaim %d / %d; KV loan %d / %d; "
                "both loans %d / %d (slots / KV)\n", in_s, in_k, s0, k0, s1, k1, s2, k2);
}

TEST(the_lent_slots_hold_nothing_until_a_loan_covers_them) {
    LoanRig r;
    CHECK_OK(r.build());
    CHECK(r.pooled() > 0);
    /* Capacity exists but nothing is offered: the stretches are the owner's until lent. */
    CHECK(r.m.flex_capacity() > 0);
    CHECK_EQ(r.m.flex_offered_bytes(), (int64_t)0);
    CHECK_EQ(r.m.flex_used_bytes(), (int64_t)0);
    CHECK_EQ(r.m.loan_held(Mover::kLendKV), (int64_t)0);
    /* A dispatch with nothing lent fills nothing. */
    CHECK_OK(r.dispatch());
    CHECK_EQ(r.m.stats().promotions, (uint64_t)0);
    CHECK_OK(r.m.set_loan(Mover::kLendKV, Loan::kAll));
    CHECK(r.m.flex_offered_bytes() > 0);
    CHECK_EQ(r.m.lend_from(Mover::kLendKV, r.loan.strips), RAD_E_STATE);   /* carved once */

    /* A mover with nothing to borrow has nothing to lend into; not an error. */
    HeatFixture hf;
    Mover none;
    MoverConfig nc;
    CHECK_OK(none.init(hf.f.prog, hf.plan, nc));
    CHECK_OK(none.lend_from(Mover::kLendKV, {}));
    CHECK_EQ(none.flex_capacity(), (int64_t)0);
    CHECK_OK(none.set_loan(Mover::kLendKV, Loan::kAll));
    CHECK_EQ(none.flex_offered_bytes(), (int64_t)0);
}

/* An empty lent slot wastes VRAM every step, so a loan is filled in the dispatch it arrives in:
 * every slot beyond the turnover slots at once, hottest units first. */
TEST(every_lent_slot_is_filled_in_one_dispatch) {
    LoanRig r;
    CHECK_OK(r.build());
    const int64_t slots = r.m.flex_capacity() / r.hf.plan.classes[0].stride;
    const int64_t expect = std::min<int64_t>(slots - r.m.turnover_slots(), r.pooled());
    CHECK(expect > 1);

    CHECK_OK(r.m.set_loan(Mover::kLendKV, Loan::kAll));
    CHECK_OK(r.dispatch());
    /* All issued in one call. */
    int64_t issued = 0;
    for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u) if (r.h.busy(u)) ++issued;
    CHECK_EQ(issued, expect);

    for (Deadline dl; resident_count(r.h, r.hf.plan) < r.planned + expect && !dl.passed();)
        CHECK_OK(r.dispatch());
    CHECK_EQ(resident_count(r.h, r.hf.plan), r.planned + (int32_t)expect);
    CHECK_EQ(r.m.flex_used_bytes(), expect * r.hf.plan.classes[0].stride);
    CHECK(r.m.loan_held(Mover::kLendKV) > 0);
    CHECK(r.m.loan_held(Mover::kLendKV) <= Loan::kAll);

    /* Every unit the fill promoted lives inside the stretches, at least one slot apart, never
     * overlapping and never in the alignment unit left empty at a stretch's top. */
    std::vector<const char*> at;
    for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u) {
        if (r.hf.plan.units[(size_t)u].tier != Tier::HostPinned) continue;
        const char* p = (const char*)r.addr(u);
        if (!r.loan.inside(p)) continue;
        at.push_back(p);
        for (const LoanStrip& st : r.loan.strips)
            if (p >= st.top - st.bytes && p < st.top)
                CHECK(p + r.hf.plan.classes[0].stride <= st.top - (int64_t)RAD_ALIGN_UNIT);
    }
    CHECK_EQ((int64_t)at.size(), expect);
    std::sort(at.begin(), at.end());
    for (size_t k = 1; k < at.size(); ++k)
        CHECK(at[k] - at[k - 1] >= r.hf.plan.classes[0].stride);
}

/* The turnover slots stay free, and a shrinking loan does not take them for good. The fill stops
 * that many slots short so the engine's swaps have somewhere to land. Free slots are at the loan's
 * top, which a reclaiming cache takes first; the mover then rebuilds them by dropping the coldest
 * lent units, which still have host copies, so nothing crosses the link. */
TEST(the_turnover_slots_stay_free_and_are_rebuilt_by_drops) {
    LoanRig r(24);
    r.turnover = 2;
    CHECK_OK(r.build());
    CHECK_EQ(r.m.turnover_slots(), (int64_t)2);
    const int64_t slots = r.m.flex_capacity() / r.hf.plan.classes[0].stride;
    CHECK(r.pooled() > slots);           /* more candidates than room: only the reserve stops the fill */

    CHECK_OK(r.m.set_loan(Mover::kLendKV, Loan::kAll));
    for (Deadline dl; (r.m.flex_used_bytes() == 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        CHECK_OK(r.dispatch());
    const int32_t full = resident_count(r.h, r.hf.plan);
    CHECK_EQ(full, r.planned + (int32_t)(slots - 2));
    CHECK_EQ(r.m.flex_used_bytes(), (slots - 2) * r.hf.plan.classes[0].stride);

    /* The fill packs from the bottom, so a loan cut to what is held takes exactly the free top
     * slots, and the next dispatch drops two lent units to free two more. */
    const int64_t held = r.m.loan_held(Mover::kLendKV);
    CHECK(held < Loan::kAll);
    const uint64_t d2h = r.m.stats().d2h_bytes;
    CHECK_OK(r.m.set_loan(Mover::kLendKV, held));
    for (Deadline dl; (r.m.stats().dropped < 2 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        CHECK_OK(r.dispatch());
    for (int k = 0; k < 4; ++k) CHECK_OK(r.dispatch());
    CHECK_EQ(r.m.stats().dropped, (uint64_t)2);
    CHECK_EQ(r.m.stats().d2h_bytes, d2h);                          /* nothing crossed the link */
    CHECK_EQ(resident_count(r.h, r.hf.plan), full - 2);
    CHECK_EQ(r.m.flex_used_bytes(), (slots - 4) * r.hf.plan.classes[0].stride);

    /* A staging step fills them (it swaps nothing, and a unit left out is one its stager must
     * copy). The next ordinary step drops the two coldest again. */
    CHECK_OK(r.m.begin_dispatch(r.d++, &r.h));
    r.work.run(r.compute);
    CHECK_OK(r.m.balance(&r.h, /*turnover=*/false));
    for (Deadline dl; any_busy(r.h, r.hf.plan) && !dl.passed();) {
        CHECK_OK(r.m.begin_dispatch(r.d++, &r.h));
        r.work.run(r.compute);
        CHECK_OK(r.m.balance(&r.h, false));
    }
    CHECK_EQ(resident_count(r.h, r.hf.plan), full);
    for (Deadline dl; (r.m.stats().dropped < 4 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        CHECK_OK(r.dispatch());
    CHECK_EQ(resident_count(r.h, r.hf.plan), full - 2);
    CHECK_EQ(r.m.stats().d2h_bytes, d2h);

    /* While held, an idle tick fills them as a staging step does; once released, the next drops
     * them. */
    r.m.hold_turnover(true);
    for (Deadline dl; (resident_count(r.h, r.hf.plan) < full || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        CHECK_OK(r.m.idle_tick(&r.h));
    CHECK_EQ(resident_count(r.h, r.hf.plan), full);
    r.m.hold_turnover(false);
    for (Deadline dl; (r.m.stats().dropped < 6 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        CHECK_OK(r.m.idle_tick(&r.h));
    CHECK_EQ(resident_count(r.h, r.hf.plan), full - 2);
    CHECK_EQ(r.m.stats().d2h_bytes, d2h);
}

namespace {
/* Stamp every weight of every unit with its own bytes (check=false), or verify them where the
 * residency table now says they are (check=true), via device copies so it also runs on a card. */
uint8_t stamp_byte(rad_weight w, size_t i) {
    uint32_t v = (uint32_t)w * 0x9E3779B1u ^ (uint32_t)i * 0x85EBCA6Bu;
    v ^= v >> 15; v *= 0x2C1B3C6Du; v ^= v >> 12; v *= 0x297A2D39u; v ^= v >> 15;
    return (uint8_t)v;
}
int stamp_units(LoanRig& r, bool check, int* bad) {
    RadStream s = nullptr;
    RAD_TRY(rad_stream_create(&s, 0));
    std::vector<uint8_t> buf;
    for (const MoveUnit& mu : r.hf.plan.units)
        for (rad_weight w : mu.weights) {
            const size_t n = (size_t)r.hf.f.prog.weights[w].logical_bytes;
            void* at = r.m.residency()->lookup(w)->ptr;
            buf.resize(n);
            if (check) {
                RAD_TRY(rad_memcpy_async(buf.data(), at, (int64_t)n, s));
                RAD_TRY(rad_stream_sync(s));
                for (size_t i = 0; i < n; ++i)
                    if (buf[i] != stamp_byte(w, i)) { ++*bad; break; }
            } else {
                for (size_t i = 0; i < n; ++i) buf[i] = stamp_byte(w, i);
                RAD_TRY(rad_memcpy_async(at, buf.data(), (int64_t)n, s));
                RAD_TRY(rad_stream_sync(s));
            }
        }
    rad_stream_destroy(s);
    return RAD_OK;
}
/* A full loan, every unit stamped, then one swap whose budgeted victim finds the pool full: the
 * promotion lands in a working slot and the victim takes the host copy of a lent unit. */
int donate_once(LoanRig& r, bool held = false) {
    RAD_TRY(stamp_units(r, false, nullptr));
    RAD_TRY(r.m.set_loan(Mover::kLendKV, Loan::kAll));
    for (Deadline dl; (r.m.flex_used_bytes() == 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        RAD_TRY(r.dispatch());
    int32_t hot = -1, cold = -1;
    for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u) {
        if (!r.hf.plan.units[(size_t)u].movable) continue;
        if (hot < 0 && r.h.tier(u) != Tier::VRAM) hot = u;
        if (cold < 0 && r.h.tier(u) == Tier::VRAM && !r.loan.inside(r.addr(u))) cold = u;
    }
    if (hot < 0 || cold < 0) return RAD_E_STATE;
    Swap sw;
    sw.promote = hot;
    sw.demote = cold;
    r.h.set_busy(hot, true);
    r.h.set_busy(cold, true);
    r.m.hold_turnover(held);
    RAD_TRY(r.m.issue(sw, &r.h));
    for (Deadline dl; any_busy(r.h, r.hf.plan) && !dl.passed();) RAD_TRY(r.dispatch());
    if (held) return r.h.tier(hot) == Tier::VRAM && r.h.tier(cold) == Tier::VRAM ? RAD_OK : RAD_E_STATE;
    return r.h.tier(hot) == Tier::VRAM && r.h.tier(cold) != Tier::VRAM ? RAD_OK : RAD_E_STATE;
}
}  /* namespace */

/* A budgeted victim with no free pool slot takes a lent unit's host copy (Mover::donor_slot); the
 * pool is sized to its units, so otherwise the budgeted range turns over only as fast as working
 * slots free up. A recall then moves the donor (it has no host copy to drop to), and every unit's
 * bytes stay where its table entry says. */
TEST(a_budgeted_victim_takes_a_lent_units_host_copy_and_a_recall_moves_the_donor) {
    LoanRig r(24);
    r.turnover = 2;
    CHECK_OK(r.build());
    CHECK_OK(donate_once(r));
    CHECK_EQ(r.m.stats().donated, (uint64_t)1);
    CHECK_EQ(r.m.stats().starved_pool, (uint64_t)0);
    int bad = 0;
    CHECK_OK(stamp_units(r, true, &bad));
    CHECK_EQ(bad, 0);

    CHECK_OK(r.m.reclaim(Mover::kLendKV, 0, &r.h));
    CHECK_EQ(r.m.stats().relocated, (uint64_t)1);
    CHECK_EQ(r.m.loan_held(Mover::kLendKV), (int64_t)0);
    for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u)
        CHECK(!r.loan.inside(r.addr(u)));
    /* The donor stays in VRAM: a working slot was free for it. */
    CHECK_EQ(resident_count(r.h, r.hf.plan), r.planned + 1);
    CHECK_OK(stamp_units(r, true, &bad));
    CHECK_EQ(bad, 0);
}

/* Holds the compute stream behind a long copy on another stream, so anything recorded on it
 * afterwards (a quarantine barrier) stays pending until the copy finishes. */
struct ComputeHold {
    static constexpr int64_t kBytes = 64ll << 20;
    void* a = nullptr;
    void* b = nullptr;
    RadStream s = nullptr;
    RadEvent e = nullptr;

    int hold(RadStream compute, int rounds) {
        a = rad_dev_alloc(kBytes, RAD_MEM_DEVICE);
        b = rad_dev_alloc(kBytes, RAD_MEM_DEVICE);
        if (!a || !b) return RAD_E_NOMEM;
        RAD_TRY(rad_stream_create(&s, 0));
        RAD_TRY(rad_event_create(&e));
        for (int i = 0; i < rounds; ++i) RAD_TRY(rad_memcpy_async(a, b, kBytes, s));
        RAD_TRY(rad_event_record(e, s));
        return rad_event_wait(compute, e);
    }
    ~ComputeHold() {
        if (s) { rad_stream_sync(s); rad_stream_destroy(s); }
        if (e) rad_event_destroy(e);
        if (a) rad_dev_free(a, RAD_MEM_DEVICE);
        if (b) rad_dev_free(b, RAD_MEM_DEVICE);
    }
};

/* Lever MQB (RADIANCE_MOVER_QB=1, DRAFTER track round 73): every move one retire() quarantines shares
 * ONE compute-stream record. Checked: (1) the swap loop converges with no unit left busy, and the
 * records number at most the moves (one a retire), against the unset form's one a move; (2) no slot
 * leaves quarantine before the compute stream passes the point: moves published while the stream
 * is held behind a long copy stay busy until the hold's event has signalled. */
namespace {
struct MqbRun {
    uint64_t quarantined = 0, points = 0, held_busy = 0, early_free = 0, held_set = 0, one_retire_moves = 0, one_retire_points = 0, bad_points = 0;
    int dispatches = 0;
    bool swapped = false;
};
void mqb_run(bool qb, MqbRun* out) {
    const bool qb_on_ = qb;
    if (qb) setenv("RADIANCE_MOVER_QB", "1", 1);
    else unsetenv("RADIANCE_MOVER_QB");
    HeatFixture hf(32, 24);   /* several shadow slots, so one round promotes several units at once */
    HeatEngine h;
    HeatParams hp;
    CHECK_OK(h.init(hf.plan, hp));
    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(hf.f.prog, hf.plan, mc));
    unsetenv("RADIANCE_MOVER_QB");
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));
    ComputeWork work;
    const int32_t ids[4] = {4, 5, 6, 7};
    const int32_t counts[4] = {10, 10, 10, 10};
    int d = 0;
    for (Deadline dl; !dl.passed(); ++d) {
        CHECK_OK(m.begin_dispatch(d, &h));
        work.run(compute);
        h.observe_ids(0, ids, counts, 4);
        std::vector<Swap> sw;
        CHECK_OK(h.step(&sw));
        for (const Swap& s : sw) m.issue(s, &h);
        if (d >= 200) break;   /* a warm-up: whatever these experts' heat moves first */
    }
    /* (2): settle (no swaps, the stream drained, every quarantine cleared); then ONE round of swaps
     * (other experts hot), the compute stream held behind a long copy, and dispatches until those
     * moves are quarantined -- behind the hold. While the hold is pending each of them must stay busy. */
    CHECK_OK(rad_stream_sync(compute));
    for (Deadline dl; any_busy(h, hf.plan) && !dl.passed(); ++d) {
        CHECK_OK(m.begin_dispatch(d, &h));
        CHECK_OK(rad_stream_sync(compute));
    }
    const int32_t ids2[4] = {20, 21, 22, 23};
    bool swapped = false;
    for (Deadline dl(30); !swapped && !dl.passed(); ++d) {
        CHECK_OK(m.begin_dispatch(d, &h));
        h.observe_ids(0, ids2, counts, 4);
        std::vector<Swap> sw;
        CHECK_OK(h.step(&sw));
        for (const Swap& s : sw) m.issue(s, &h);
        swapped = !sw.empty();
    }
    out->swapped = swapped;
    if (swapped) {
        /* The round's copies landed before the hold, so ONE retire publishes them all (a swap is a
         * promotion and a demotion) and quarantines them behind the hold. */
        ComputeHold hold;
        CHECK_OK(hold.hold(compute, 128));
        /* issue() only lists the copies; the next retire sends them (flush_moves) and may publish
         * some; after the transfer stream drains, the one after publishes the rest. Each retire's
         * moves and records are kept: under MQB a retire with moves has exactly one record. */
        for (int k = 0; k < 2; ++k) {
            if (k == 1) CHECK_OK(rad_stream_sync(m.transfer_stream()));
            const uint64_t q0 = m.stats().quarantined, p0 = m.stats().quarantine_points;
            CHECK_OK(m.begin_dispatch(d++, &h));
            const uint64_t mv = m.stats().quarantined - q0, pt = m.stats().quarantine_points - p0;
            if (mv > out->one_retire_moves) { out->one_retire_moves = mv; out->one_retire_points = pt; }
            if (qb_on_ && mv > 0 && pt != 1) ++out->bad_points;
            if (!qb_on_ && pt != mv) ++out->bad_points;
        }
        std::vector<int32_t> busy;
        for (int32_t u = 0; u < (int32_t)hf.plan.units.size(); ++u) if (h.busy(u)) busy.push_back(u);
        out->held_set = busy.size();
        for (int i = 0; i < 4 && rad_event_query(hold.e) == 0; ++i, ++d) {
            CHECK_OK(m.begin_dispatch(d, &h));
            if (rad_event_query(hold.e) != 0) break;   /* the point may have passed during the call */
            for (int32_t u : busy) {
                if (h.busy(u)) ++out->held_busy;
                else ++out->early_free;
            }
        }
        CHECK_OK(rad_stream_sync(compute));
    }
    for (Deadline dl; any_busy(h, hf.plan) && !dl.passed(); ++d) {
        CHECK_OK(m.begin_dispatch(d, &h));
        work.run(compute);
    }
    for (int32_t u = 0; u < (int32_t)hf.plan.units.size(); ++u) CHECK(!h.busy(u));
    out->quarantined = m.stats().quarantined;
    out->points = m.stats().quarantine_points;
    out->dispatches = d;
    CHECK_OK(rad_stream_sync(compute));
    rad_stream_destroy(compute);
}
}  /* namespace */

TEST(lever_mqb_quarantines_a_retires_moves_behind_one_record) {
    MqbRun a, b;
    mqb_run(false, &a);
    mqb_run(true, &b);
    std::printf("    MQB: unset %llu moves quarantined by %llu records over %d dispatches (held set %llu, busy %llu, early %llu, swapped %d, one retire %llu moves / %llu records); "
                "on %llu by %llu over %d (held set %llu, busy %llu, early %llu, swapped %d, one retire %llu moves / %llu records)\n",
                (unsigned long long)a.quarantined, (unsigned long long)a.points, a.dispatches,
                (unsigned long long)a.held_set, (unsigned long long)a.held_busy, (unsigned long long)a.early_free, (int)a.swapped,
                (unsigned long long)a.one_retire_moves, (unsigned long long)a.one_retire_points,
                (unsigned long long)b.quarantined, (unsigned long long)b.points, b.dispatches,
                (unsigned long long)b.held_set, (unsigned long long)b.held_busy, (unsigned long long)b.early_free, (int)b.swapped,
                (unsigned long long)b.one_retire_moves, (unsigned long long)b.one_retire_points);
    CHECK_EQ(a.points, a.quarantined);              /* unset: one record a move, as before */
    CHECK(b.quarantined >= 2);
    CHECK(b.points >= 1);
    CHECK(b.points <= b.quarantined);
    CHECK(b.points <= (uint64_t)b.dispatches);      /* at most one a retire */
    CHECK(b.swapped);
    CHECK(b.held_set >= 1);
    CHECK(b.held_busy >= 1);                         /* the hold was still pending: the check ran */
    CHECK(b.one_retire_moves >= 2);                  /* a swap's two moves in one retire ... */
    CHECK_EQ(b.one_retire_points, (uint64_t)1);      /* ... behind ONE record */
    CHECK_EQ(a.one_retire_points, a.one_retire_moves);
    CHECK_EQ(a.bad_points, (uint64_t)0);
    CHECK_EQ(b.bad_points, (uint64_t)0);
    CHECK_EQ(b.early_free, (uint64_t)0);            /* no slot left quarantine before the stream passed */
    CHECK_EQ(a.early_free, (uint64_t)0);
}

/* A recall right after a donation, with the card behind: the swap's copies have landed but the
 * slots they freed (the victim's budgeted slot, the promoted unit's pool slot) are still in
 * quarantine behind the compute stream. The donor is owed those slots (donor_slot), so the recall
 * drains the stream before looking; otherwise it finds none, stops, and strands the slots it
 * already reclaimed from other units. */
TEST(a_recall_moves_a_donor_whose_slots_are_still_in_quarantine) {
    LoanRig r(24);
    r.turnover = 2;
    CHECK_OK(r.build());
    CHECK_OK(stamp_units(r, false, nullptr));
    CHECK_OK(r.m.set_loan(Mover::kLendKV, Loan::kAll));
    for (Deadline dl; (r.m.flex_used_bytes() == 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        CHECK_OK(r.dispatch());
    int32_t hot = -1, cold = -1;
    for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u) {
        if (!r.hf.plan.units[(size_t)u].movable) continue;
        if (hot < 0 && r.h.tier(u) != Tier::VRAM) hot = u;
        if (cold < 0 && r.h.tier(u) == Tier::VRAM && !r.loan.inside(r.addr(u))) cold = u;
    }
    CHECK(hot >= 0 && cold >= 0);
    if (hot < 0 || cold < 0) return;

    CHECK_OK(r.m.begin_dispatch(r.d++, &r.h));
    r.work.run(r.compute);
    Swap sw;
    sw.promote = hot;
    sw.demote = cold;
    r.h.set_busy(hot, true);
    r.h.set_busy(cold, true);
    CHECK_OK(r.m.issue(sw, &r.h));
    CHECK_EQ(r.m.stats().donated, (uint64_t)1);
    ComputeHold hold;
    CHECK_OK(hold.hold(r.compute, 48));
    CHECK_EQ(rad_event_query(hold.e), 0);           /* the card is still behind at recall time */

    CHECK_OK(r.m.reclaim(Mover::kLendKV, 0, &r.h));
    CHECK_EQ(r.m.stats().relocated, (uint64_t)1);
    CHECK_EQ(r.m.stats().stranded, (uint64_t)0);
    CHECK_EQ(r.m.loan_held(Mover::kLendKV), (int64_t)0);
    for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u)
        CHECK(!r.loan.inside(r.addr(u)));
    int bad = 0;
    CHECK_OK(stamp_units(r, true, &bad));
    CHECK_EQ(bad, 0);
}

/* No donation while the turnover slots are held (through a prompt and the steps after it): the
 * demotion is starved and the budgeted victim stays. */
TEST(a_held_turnover_takes_no_host_copy) {
    LoanRig r(24);
    r.turnover = 2;
    CHECK_OK(r.build());
    CHECK_OK(donate_once(r, /*held=*/true));
    CHECK_EQ(r.m.stats().donated, (uint64_t)0);
    CHECK(r.m.stats().starved_pool >= 1);
    int bad = 0;
    CHECK_OK(stamp_units(r, true, &bad));
    CHECK_EQ(bad, 0);
}

/* A demotion of a unit with no slab slot is refused before it looks for a pool slot: with the
 * pool full that search takes a lent unit's host copy, which the refusal could not give back. */
TEST(a_demotion_with_no_slab_slot_takes_no_host_copy) {
    LoanRig r(24);
    r.turnover = 2;
    CHECK_OK(r.build());
    CHECK_OK(r.m.set_loan(Mover::kLendKV, Loan::kAll));
    for (Deadline dl; (r.m.flex_used_bytes() == 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        CHECK_OK(r.dispatch());
    int32_t pooled = -1;
    for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size() && pooled < 0; ++u)
        if (r.hf.plan.units[(size_t)u].movable && r.h.tier(u) != Tier::VRAM) pooled = u;
    CHECK(pooled >= 0);
    if (pooled < 0) return;

    CHECK_OK(r.m.begin_dispatch(r.d++, &r.h));
    r.work.run(r.compute);
    Swap sw;
    sw.demote = pooled;
    r.h.set_busy(pooled, true);
    CHECK_EQ(r.m.issue(sw, &r.h), RAD_E_FULL);
    CHECK_EQ(r.m.stats().donated, (uint64_t)0);
    CHECK(!r.h.busy(pooled));
}

/* A loan shrinking under a donor moves it out before the slot is given back (balance's sweep):
 * an on-card copy into the budgeted slot its victim left, and the shrink completes once it lands.
 * The working slot it took is rebuilt by demoting the coldest budgeted unit, and every unit's
 * bytes stay where its table entry says. */
TEST(a_shrinking_loan_moves_a_donor_out_before_its_slot_is_given_back) {
    LoanRig r(24);
    r.turnover = 2;
    CHECK_OK(r.build());
    CHECK_OK(donate_once(r));
    CHECK_EQ(r.m.stats().donated, (uint64_t)1);
    const uint64_t d2h = r.m.stats().d2h_bytes;

    CHECK_OK(r.m.set_loan(Mover::kLendKV, 0));
    for (Deadline dl; (r.m.loan_held(Mover::kLendKV) > 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        CHECK_OK(r.dispatch());
    CHECK_EQ(r.m.loan_held(Mover::kLendKV), (int64_t)0);
    CHECK_EQ(r.m.flex_used_bytes(), (int64_t)0);
    CHECK_EQ(r.m.stats().relocated, (uint64_t)1);
    CHECK_EQ(r.m.stats().d2h_bytes - d2h, (uint64_t)r.hf.plan.classes[0].stride);
    CHECK_EQ(resident_count(r.h, r.hf.plan), r.planned);
    for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u)
        CHECK(!r.loan.inside(r.addr(u)));
    int bad = 0;
    CHECK_OK(stamp_units(r, true, &bad));
    CHECK_EQ(bad, 0);
}

/* A unit in a lent slot keeps its host copy, so giving the slot back changes its address without
 * a copy across the link. */
TEST(a_shrinking_loan_drops_units_without_copying_them) {
    LoanRig r;
    CHECK_OK(r.build());
    CHECK_OK(r.m.set_loan(Mover::kLendKV, Loan::kAll));
    for (Deadline dl; (r.m.flex_used_bytes() == 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        CHECK_OK(r.dispatch());
    const int32_t full = resident_count(r.h, r.hf.plan);
    CHECK(full > r.planned);
    const uint64_t d2h = r.m.stats().d2h_bytes;

    CHECK_OK(r.m.set_loan(Mover::kLendKV, 0));
    for (Deadline dl; (r.m.loan_held(Mover::kLendKV) > 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        CHECK_OK(r.dispatch());
    CHECK_EQ(r.m.loan_held(Mover::kLendKV), (int64_t)0);
    CHECK_EQ(r.m.flex_used_bytes(), (int64_t)0);
    CHECK_EQ(resident_count(r.h, r.hf.plan), r.planned);
    CHECK_EQ(r.m.stats().d2h_bytes, d2h);                          /* nothing crossed the link */
    CHECK_EQ(r.m.stats().dropped, (uint64_t)(full - r.planned));
    for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u)
        CHECK(!r.loan.inside(r.addr(u)));
}

/* reclaim() returns the memory before it returns: every unit past the loan is back on its host
 * copy, and nothing that could still read the slot is in flight. */
TEST(a_recall_takes_the_slots_back_before_it_returns) {
    LoanRig r;
    CHECK_OK(r.build());
    CHECK_OK(r.m.set_loan(Mover::kLendKV, Loan::kAll));
    CHECK_OK(r.dispatch());                 /* a fill in flight, the hard case */
    CHECK(any_busy(r.h, r.hf.plan));

    CHECK_OK(r.m.reclaim(Mover::kLendKV, 0, &r.h));
    CHECK_EQ(r.m.loan_held(Mover::kLendKV), (int64_t)0);
    CHECK_EQ(r.m.flex_used_bytes(), (int64_t)0);
    CHECK_EQ(resident_count(r.h, r.hf.plan), r.planned);
    CHECK(!any_busy(r.h, r.hf.plan));
    for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u)
        CHECK(!r.loan.inside(r.addr(u)));

    /* The slots are usable again once the loan returns. */
    CHECK_OK(r.m.set_loan(Mover::kLendKV, Loan::kAll));
    for (Deadline dl; (r.m.flex_used_bytes() == 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        CHECK_OK(r.dispatch());
    CHECK(resident_count(r.h, r.hf.plan) > r.planned);
}

/* ---- lever DL: the drafter's expert slab, lent to the trunk while the drafter does not draft. Two trunk
 * layers of eight 1 MiB experts and a drafter layer of four 2 MiB experts (a stride of its own, so a class
 * of its own), the drafter's hot enough to be resident; every unit carries its own byte pattern. Lent, the
 * drafter's units are read at their host copies and pooled trunk units fill its slab; recalled, the trunk
 * units leave and the drafter's are copied back, every byte the same throughout and no byte shared. */
namespace {
struct DraftLendRig {
    static constexpr int kL = 2, kE = 8, kD = 4;
    Fixture     f;
    Plan        plan;
    Config      cfg;
    HeatEngine  h;
    Mover       m;
    RadStream   compute = nullptr;
    ComputeWork work;
    int         d = 0;
    std::vector<int32_t> drafter, trunk, statics;
    std::vector<std::vector<uint8_t>> want;   /* by unit: its bytes */
    const char* lo = nullptr;                  /* the drafter's slab, [lo, hi) */
    const char* hi = nullptr;

    /* dense: lever Z0-W's case -- the drafter's own static weights beside its experts (a block's q_b and attn_kv,
     * the walk's and the context pass's model-level ones) and a trunk layer's, all placed statically. */
    explicit DraftLendRig(int32_t keep_from = kL, int vram_mib = 24, bool dense = false) {
        const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
        f.op("embed", {emb}, false);
        if (dense) {
            f.op("trunk_dense", { f.weight("blk.0.attn_q_b.weight", 1 * MiB, RAD_ACCESS_PER_TOKEN, 0, -1) }, false);
            f.op("draft_dense", { f.weight("blk." + std::to_string(kL) + ".attn_q_b.weight", 3 * MiB, RAD_ACCESS_PER_TOKEN, kL, -1),
                                  f.weight("blk." + std::to_string(kL) + ".attn_kv.weight", 1 * MiB, RAD_ACCESS_PER_TOKEN, kL, -1),
                                  f.weight("blk." + std::to_string(kL) + ".attn_output_b.weight", 2 * MiB, RAD_ACCESS_PER_TOKEN, kL, -1) },
                 false);
            f.op("draft_model", { f.weight("dspark.fc.weight", 1 * MiB, RAD_ACCESS_PER_TOKEN, -1, -1),
                                  f.weight("dspark.markov_w1.weight", 2 * MiB, RAD_ACCESS_PER_TOKEN, -1, -1) }, false);
        }
        for (int l = 0; l < kL; ++l) {
            std::vector<rad_weight> g;
            for (int e = 0; e < kE; ++e)
                g.push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." + std::to_string(e) + ".weight",
                                     1 * MiB, RAD_ACCESS_CONDITIONAL, l, e));
            f.op("moe" + std::to_string(l), g, false);
        }
        std::vector<rad_weight> dg;
        for (int e = 0; e < kD; ++e)
            dg.push_back(f.weight("blk." + std::to_string(kL) + ".ffn_gate_exps." + std::to_string(e) + ".weight",
                                  2 * MiB, RAD_ACCESS_CONDITIONAL, kL, e));
        f.op("moe_draft", dg, false);
        cfg = base_config();
        cfg.placement = "expert_tiered";
        cfg.vram_weights_mib = vram_mib;
        cfg.host_pool_mib = 64;
        std::vector<RadFileProfile> prof;
        for (int e = 0; e < kD; ++e) prof.push_back(RadFileProfile{kL, e, 0.9f, 0.0f});
        for (int l = 0; l < kL; ++l)
            for (int e = 0; e < kE; ++e) prof.push_back(RadFileProfile{l, e, 0.1f - 0.01f * (float)e, 0.0f});
        PlannerInput in{&f.prog, &cfg, 0, 1, prof.data(), (int64_t)prof.size()};
        (void)Planner(in).plan(&plan);
        keep = keep_from;
    }
    int32_t keep = kL;
    ~DraftLendRig() { if (compute) { rad_stream_sync(compute); rad_stream_destroy(compute); } }

    char* addr(int32_t u) {
        const MoveUnit& mu = plan.units[(size_t)u];
        return (char*)m.residency()->lookup(mu.weights.front())->ptr - mu.offset.front();
    }
    int build() {
        HeatParams hp;
        RAD_TRY(h.init(plan, hp));
        MoverConfig mc;
        mc.turnover_slots = 0;
        mc.draft_keep_from = keep;
        RAD_TRY(m.init(f.prog, plan, mc));
        RAD_TRY(rad_stream_create(&compute, 0));
        RAD_TRY(m.bind_compute_stream(compute));
        /* The load: each routed unit's own pattern where it was published (and, dense, each static unit's). */
        want.assign(plan.units.size(), {});
        for (int32_t u = 0; u < (int32_t)plan.units.size(); ++u) {
            const MoveUnit& mu = plan.units[(size_t)u];
            if (mu.expert < 0) {
                if (mu.tier != Tier::VRAM || mu.slab_slot >= 0) continue;
                statics.push_back(u);
                want[(size_t)u].resize((size_t)mu.bytes);
                for (size_t i = 0; i < want[(size_t)u].size(); ++i)
                    want[(size_t)u][i] = (uint8_t)(u * 77 + i * 13 + (i >> 11));
                RAD_TRY(rad_memcpy_async(addr(u), want[(size_t)u].data(), mu.bytes, compute));
                continue;
            }
            (mu.layer >= kL ? drafter : trunk).push_back(u);
            want[(size_t)u].resize((size_t)mu.bytes);
            for (size_t i = 0; i < want[(size_t)u].size(); ++i)
                want[(size_t)u][i] = (uint8_t)(u * 131 + i * 7 + (i >> 12));
            RAD_TRY(rad_memcpy_async(addr(u), want[(size_t)u].data(), mu.bytes, compute));
        }
        RAD_TRY(rad_stream_sync(compute));
        lo = nullptr;
        for (int32_t u : drafter)
            if (h.tier(u) == Tier::VRAM && (!lo || addr(u) < lo)) lo = addr(u);
        RAD_TRY(m.draft_lend_setup());
        hi = lo ? lo + m.draft_slab_bytes() : nullptr;
        return RAD_OK;
    }
    int dispatch() {
        RAD_TRY(m.begin_dispatch(d++, &h));
        work.run(compute);
        return m.balance(&h);
    }
    bool in_slab(int32_t u) { const char* p = addr(u); return lo && p >= lo && p < hi; }
    /* Lever Z0-W: every static unit's bytes as loaded. */
    bool statics_ok() {
        rad_stream_sync(compute);
        rad_stream_sync(m.transfer_stream());
        for (int32_t u : statics)
            if (std::memcmp(addr(u), want[(size_t)u].data(), want[(size_t)u].size()) != 0) return false;
        return true;
    }
    /* Whether a trunk unit's bytes sit inside a static unit's. */
    bool trunk_in_statics() {
        for (int32_t t : trunk)
            for (int32_t s : statics)
                if (addr(t) >= addr(s) && addr(t) < addr(s) + plan.units[(size_t)s].bytes) return true;
        return false;
    }
    /* Every routed unit's bytes as loaded, wherever it is published now. */
    bool bytes_ok() {
        rad_stream_sync(compute);
        rad_stream_sync(m.transfer_stream());
        for (int32_t u : drafter)
            if (std::memcmp(addr(u), want[(size_t)u].data(), want[(size_t)u].size()) != 0) return false;
        for (int32_t u : trunk)
            if (std::memcmp(addr(u), want[(size_t)u].data(), want[(size_t)u].size()) != 0) return false;
        return true;
    }
    /* No two routed units share a byte. */
    bool disjoint() {
        std::vector<std::pair<const char*, const char*>> sp;
        for (int32_t u = 0; u < (int32_t)plan.units.size(); ++u)
            if (plan.units[(size_t)u].expert >= 0) sp.emplace_back(addr(u), addr(u) + plan.units[(size_t)u].bytes);
        std::sort(sp.begin(), sp.end());
        for (size_t i = 1; i < sp.size(); ++i)
            if (sp[i].first < sp[i - 1].second) return false;
        return true;
    }
    /* Dispatches until the lend is in `state` and every move has settled (a parked drafter unit stays
     * busy on purpose). */
    int drive(int state) {
        for (Deadline dl; !dl.passed();) {
            RAD_TRY(dispatch());
            if (m.draft_lend_state() != state) continue;
            bool busy = false;
            for (int32_t u : trunk) busy = busy || h.busy(u);
            if (state != Mover::kDlLent)
                for (int32_t u : drafter) busy = busy || h.busy(u);
            if (!busy) return RAD_OK;
        }
        return RAD_E_STATE;
    }
};
}  /* namespace */

/* ---- lever PRB (PREFILL TEAM 1126 build round 1): the prompt-resident body. Four trunk layers of eight 1 MiB experts, a
 * budget that holds about half of them; MoverConfig::trunk_keep gives every unit a host copy. prompt_swap moves the pooled
 * units of layer 0 into the slots of resident units of layers 1-3 and back: every unit's bytes stay its own
 * wherever it is published, no two units share a byte, the host pool is never written, and the swap back returns the very
 * residency the prompt found -- twenty times over, with the compute stream busy across every swap. */
namespace {
struct PrbRig {
    static constexpr int kL = 4, kE = 8, kB = 1;
    Fixture     f;
    Plan        plan;
    Config      cfg;
    HeatEngine  h;
    Mover       m;
    RadStream   compute = nullptr;
    ComputeWork work;
    std::vector<int32_t> units;
    std::vector<std::vector<uint8_t>> want;
    Loan        loan;   /* lever IFL's tests (tp8 loop R114): an arena lender when build(.., true) */
    int32_t     keep_from = -1;   /* lever PHK (PRB track dev1129): MoverConfig::trunk_keep_from */
    int         d = 0;
    int dispatch() {   /* lever PHK's heat swaps: as LoanRig's */
        RAD_TRY(m.begin_dispatch(d++, &h));
        work.run(compute);
        return m.balance(&h);
    }
    PrbRig() {
        for (int l = 0; l < kL; ++l) {
            std::vector<rad_weight> g;
            for (int e = 0; e < kE; ++e)
                g.push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." + std::to_string(e) + ".weight",
                                     1 * MiB, RAD_ACCESS_CONDITIONAL, l, e));
            f.op("moe" + std::to_string(l), g, false);
        }
        cfg = base_config();
        cfg.placement = "expert_tiered";
        cfg.vram_weights_mib = 20;
        cfg.host_pool_mib = 64;
        std::vector<RadFileProfile> prof;
        for (int l = 0; l < kL; ++l)
            for (int e = 0; e < kE; ++e) prof.push_back(RadFileProfile{l, e, 0.1f - 0.01f * (float)e, 0.0f});
        PlannerInput in{&f.prog, &cfg, 0, 1, prof.data(), (int64_t)prof.size()};
        (void)Planner(in).plan(&plan);
    }
    ~PrbRig() { if (compute) { rad_stream_sync(compute); rad_stream_destroy(compute); } }
    char* addr(int32_t u) {
        const MoveUnit& mu = plan.units[(size_t)u];
        return (char*)m.residency()->lookup(mu.weights.front())->ptr - mu.offset.front();
    }
    int build(bool keep = true, bool lend = false) {
        HeatParams hp;
        RAD_TRY(h.init(plan, hp));
        MoverConfig mc;
        mc.turnover_slots = 0;
        mc.trunk_keep = keep;
        mc.trunk_layers = kL;
        mc.trunk_keep_from = keep_from;
        RAD_TRY(m.init(f.prog, plan, mc));
        RAD_TRY(rad_stream_create(&compute, 0));
        RAD_TRY(m.bind_compute_stream(compute));
        if (lend) RAD_TRY(m.lend_from(Mover::kLendArena, loan.strips));   /* before PRB's keep, as the engine's bring-up */
        want.assign(plan.units.size(), {});
        for (int32_t u = 0; u < (int32_t)plan.units.size(); ++u) {
            const MoveUnit& mu = plan.units[(size_t)u];
            if (mu.expert < 0) continue;
            units.push_back(u);
            want[(size_t)u].resize((size_t)mu.bytes);
            for (size_t i = 0; i < want[(size_t)u].size(); ++i) want[(size_t)u][i] = (uint8_t)(u * 131 + i * 7 + (i >> 12));
            RAD_TRY(rad_memcpy_async(addr(u), want[(size_t)u].data(), mu.bytes, compute));
        }
        RAD_TRY(rad_stream_sync(compute));
        return m.prb_keep_setup();
    }
    bool bytes_ok() {
        rad_stream_sync(compute);
        rad_stream_sync(m.transfer_stream());
        for (int32_t u : units)
            if (std::memcmp(addr(u), want[(size_t)u].data(), want[(size_t)u].size()) != 0) return false;
        return true;
    }
    bool disjoint() {
        std::vector<std::pair<const char*, const char*>> sp;
        for (int32_t u : units) sp.emplace_back(addr(u), addr(u) + plan.units[(size_t)u].bytes);
        std::sort(sp.begin(), sp.end());
        for (size_t i = 1; i < sp.size(); ++i)
            if (sp[i].first < sp[i - 1].second) return false;
        return true;
    }
    std::vector<uint8_t> resident() {
        std::vector<uint8_t> r(plan.units.size(), 0);
        for (int32_t u : units) r[(size_t)u] = h.tier(u) == Tier::VRAM ? 1 : 0;
        return r;
    }
};
}  /* namespace */

TEST(lever_prb_prompt_swap_moves_the_body_in_and_back_by_address) {
    PrbRig r;
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build());
    REQUIRE(r.m.prb_keep());
    CHECK(r.bytes_ok());
    const std::vector<uint8_t> before = r.resident();
    std::vector<int32_t> body_pooled, other_res;
    for (int32_t u : r.units) {
        const MoveUnit& mu = r.plan.units[(size_t)u];
        if (mu.layer < PrbRig::kB && r.m.prb_pooled(u)) body_pooled.push_back(u);
        if (mu.layer >= PrbRig::kB && r.m.prb_resident(u)) other_res.push_back(u);
    }
    REQUIRE(!body_pooled.empty());
    REQUIRE(other_res.size() >= body_pooled.size());
    /* the host copies: every resident unit's pool bytes are its own */
    for (int k = 0; k < 20; ++k) {
        r.work.run(r.compute);   /* readers in flight across the swap */
        int64_t placed = 0, bytes = 0;
        std::vector<int32_t> out(other_res.begin(), other_res.begin() + (ptrdiff_t)body_pooled.size());
        CHECK_OK(r.m.prompt_swap(body_pooled, out, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)body_pooled.size());
        CHECK_EQ(bytes, (int64_t)body_pooled.size() * (int64_t)MiB);
        for (int32_t u : body_pooled) CHECK(r.m.prb_resident(u));
        for (int32_t u : body_pooled) CHECK(r.h.tier(u) == Tier::VRAM);
        for (int32_t u : out) CHECK(r.m.prb_pooled(u));
        for (int32_t u : r.units)
            if (r.plan.units[(size_t)u].layer < PrbRig::kB) CHECK(r.h.tier(u) == Tier::VRAM);   /* the whole body is on the card */
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
        r.work.run(r.compute);
        CHECK_OK(r.m.prompt_swap(out, body_pooled, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)out.size());
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
        CHECK(r.resident() == before);   /* the residency the prompt found */
    }
}

/* Lever PHK (PRB track dev1129 29.11., MoverConfig::trunk_keep_from = 1): PrbRig with the body's resident units (layer 0) given no
 * host copy. The keep pool shrinks by exactly their bytes; they are never PRB's victims (prb_resident false) while the resident units
 * of layers >= 1 are; prompt_swap moves the pooled body in and back by address twenty times (bytes, disjoint slots, the residency
 * the prompt found), as with every copy kept. Then heat swaps: promoting a pooled body unit against a kept unit frees its pool slot
 * (a classic promotion: no copy left) and the kept victim drops copylessly; demoting a resident body unit takes that free slot by a
 * copy (its bytes its own); a second such demotion with no slot free is refused (starved_pool) and moves nothing. */
TEST(lever_phk_host_copies_only_for_the_keep_layers_and_prb_swaps_as_before) {
    PrbRig ref;
    REQUIRE(ref.plan.dynamic);
    CHECK_OK(ref.build());
    PrbRig r;
    r.keep_from = 1;
    CHECK_OK(r.build());
    REQUIRE(r.m.prb_keep());
    int64_t body_res = 0;
    for (int32_t u : r.units)
        if (r.plan.units[(size_t)u].layer < 1 && r.plan.units[(size_t)u].tier == Tier::VRAM) ++body_res;
    REQUIRE(body_res >= 2);
    CHECK_EQ(r.m.phk_skipped(), body_res);
    CHECK_EQ(r.m.phk_skipped_bytes(), body_res * (int64_t)MiB);
    CHECK_EQ(ref.m.phk_skipped(), (int64_t)0);
    CHECK_EQ(r.m.prb_keep_bytes(), ref.m.prb_keep_bytes() - body_res * (int64_t)MiB);
    for (int32_t u : r.units)
        if (r.h.tier(u) == Tier::VRAM) CHECK(r.m.prb_resident(u) == (r.plan.units[(size_t)u].layer >= 1));
    CHECK(r.bytes_ok());
    const std::vector<uint8_t> before = r.resident();
    std::vector<int32_t> body_pooled, other_res;
    for (int32_t u : r.units) {
        const MoveUnit& mu = r.plan.units[(size_t)u];
        if (mu.layer < PrbRig::kB && r.m.prb_pooled(u)) body_pooled.push_back(u);
        if (mu.layer >= PrbRig::kB && r.m.prb_resident(u)) other_res.push_back(u);
    }
    REQUIRE(!body_pooled.empty());
    REQUIRE(other_res.size() >= body_pooled.size());
    std::vector<int32_t> out(other_res.begin(), other_res.begin() + (ptrdiff_t)body_pooled.size());
    for (int k = 0; k < 20; ++k) {
        r.work.run(r.compute);
        int64_t placed = 0, bytes = 0;
        CHECK_OK(r.m.prompt_swap(body_pooled, out, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)body_pooled.size());
        for (int32_t u : body_pooled) CHECK(r.m.prb_resident(u));   /* PRB's swap-ins keep their pool slot: the leave drops them */
        for (int32_t u : out) CHECK(r.m.prb_pooled(u));
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
        r.work.run(r.compute);
        CHECK_OK(r.m.prompt_swap(out, body_pooled, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)out.size());
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
        CHECK(r.resident() == before);
    }
    /* heat swaps over the mixed pool */
    int32_t pb = body_pooled.front(), kv = out.front(), q = -1, q2 = -1;
    for (int32_t u : r.units)
        if (r.plan.units[(size_t)u].layer < 1 && r.h.tier(u) == Tier::VRAM && !r.m.prb_resident(u)) { if (q < 0) q = u; else if (q2 < 0) q2 = u; }
    REQUIRE(q >= 0 && q2 >= 0);
    auto settle = [&]() { for (Deadline dl; (r.h.busy(pb) || r.h.busy(kv) || r.h.busy(q) || r.h.busy(q2)) && !dl.passed();) CHECK_OK(r.dispatch()); };
    Swap a; a.promote = pb; a.demote = kv;
    r.h.set_busy(pb, true); r.h.set_busy(kv, true);
    CHECK_OK(r.m.issue(a, &r.h));
    settle();
    CHECK(r.h.tier(pb) == Tier::VRAM);
    CHECK(r.h.tier(kv) != Tier::VRAM);
    CHECK(!r.m.prb_resident(pb));   /* a classic promotion: its pool slot went back to the pool */
    CHECK(r.m.prb_pooled(kv));      /* the kept unit dropped to its own copy */
    CHECK(r.bytes_ok());
    const uint64_t starved0 = r.m.stats().starved_pool;
    Swap b; b.demote = q;
    r.h.set_busy(q, true);
    CHECK_OK(r.m.issue(b, &r.h));
    settle();
    CHECK(r.h.tier(q) != Tier::VRAM);   /* took the free slot, by a copy */
    CHECK(r.m.prb_pooled(q));
    CHECK(r.bytes_ok());
    CHECK_EQ(r.m.stats().starved_pool, starved0);
    Swap c; c.demote = q2;
    r.h.set_busy(q2, true);
    CHECK(r.m.issue(c, &r.h) == RAD_E_FULL);   /* no pool slot free and no donor: refused */
    settle();
    CHECK(r.h.tier(q2) == Tier::VRAM);
    CHECK_EQ(r.m.stats().starved_pool, starved0 + 1);
    CHECK(r.bytes_ok());
    CHECK(r.disjoint());
}

/* Lever PFR (tp8 loop P146, Mover::prb_defer_next): a deferred swap does every piece of bookkeeping at once -- the in units resident at
 * their new slots, each weight published in transfer with its layer's event, the out units pooled, the counts -- and issues no copy:
 * with the transfer stream drained, the in units' slots do not hold their bytes yet, the residency says prb_deferred(), and
 * prb_settle does not settle them (their events are not recorded). The run phase's flush (residency()->prb_flush_deferred) issues
 * the copies: then every unit's bytes are right, the slots disjoint, the copy line reads the swap's bytes and names it deferred, and
 * settle runs as for any swap. A second swap while one is deferred issues that one first (the order kept); a swap without
 * prb_defer_next issues at once as before. Ten rounds with compute in flight end in the residency the swaps found. */
TEST(lever_pfr_a_deferred_swap_publishes_now_and_copies_at_the_flush) {
    PrbRig r;
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build());
    REQUIRE(r.m.prb_keep());
    const std::vector<uint8_t> before = r.resident();
    std::vector<int32_t> body_pooled, other_res;
    for (int32_t u : r.units) {
        const MoveUnit& mu = r.plan.units[(size_t)u];
        if (mu.layer < PrbRig::kB && r.m.prb_pooled(u)) body_pooled.push_back(u);
        if (mu.layer >= PrbRig::kB && r.m.prb_resident(u)) other_res.push_back(u);
    }
    REQUIRE(body_pooled.size() >= 2);
    REQUIRE(other_res.size() >= body_pooled.size());
    std::vector<int32_t> out(other_res.begin(), other_res.begin() + (ptrdiff_t)body_pooled.size());
    rad::ResidencyTable* res = r.m.residency();
    REQUIRE(res != nullptr);
    CHECK(!res->prb_deferred());
    auto slot_ok = [&](int32_t u) {
        return std::memcmp(r.addr(u), r.want[(size_t)u].data(), r.want[(size_t)u].size()) == 0;
    };
    for (int k = 0; k < 10; ++k) {
        r.work.run(r.compute);   /* readers in flight across the swap */
        int64_t placed = 0, bytes = 0;
        r.m.prb_defer_next(true);
        CHECK_OK(r.m.prompt_swap(body_pooled, out, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)body_pooled.size());
        CHECK_EQ(bytes, (int64_t)body_pooled.size() * (int64_t)MiB);
        CHECK(r.m.prb_deferred());
        CHECK(res->prb_deferred());
        for (int32_t u : body_pooled) CHECK(r.m.prb_resident(u));
        for (int32_t u : out) CHECK(r.m.prb_pooled(u));
        for (int32_t u : body_pooled) CHECK(res->lookup(r.plan.units[(size_t)u].weights.front())->ready != nullptr);
        rad_stream_sync(r.compute);
        rad_stream_sync(r.m.transfer_stream());
        int stale = 0;
        for (int32_t u : body_pooled) stale += slot_ok(u) ? 0 : 1;
        CHECK(stale > 0);                        /* nothing copied yet: the slots still hold their earlier units' bytes */
        r.m.prb_settle();                        /* not settled: the events are not recorded */
        for (int32_t u : body_pooled) CHECK(res->lookup(r.plan.units[(size_t)u].weights.front())->ready != nullptr);
        CHECK(r.m.prb_deferred());
        CHECK_OK(res->prb_flush_deferred(rad::ResidencyTable::kPfrRead));
        CHECK(!r.m.prb_deferred());
        CHECK(!res->prb_deferred());
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        {
            float ms = -1.0f;
            int64_t cb = -1;
            int got = 0;
            for (Deadline dl; !dl.passed() && got == 0;) got = r.m.prb_copy_time(&ms, &cb, nullptr);
            CHECK_EQ(got, 1);
            CHECK_EQ(cb, bytes);
            CHECK(r.m.prb_copy_pfr());
        }
        r.m.prb_settle();
        for (int32_t u : body_pooled) CHECK(res->lookup(r.plan.units[(size_t)u].weights.front())->ready == nullptr);
        /* back: deferred, then a second (undeferred) swap before any flush issues the deferred one first */
        r.work.run(r.compute);
        const size_t half = out.size() / 2;
        std::vector<int32_t> back1(out.begin(), out.begin() + (ptrdiff_t)half), drop1(body_pooled.begin(), body_pooled.begin() + (ptrdiff_t)half);
        std::vector<int32_t> back2(out.begin() + (ptrdiff_t)half, out.end()), drop2(body_pooled.begin() + (ptrdiff_t)half, body_pooled.end());
        r.m.prb_defer_next(true);
        CHECK_OK(r.m.prompt_swap(back1, drop1, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)back1.size());
        CHECK(r.m.prb_deferred());
        CHECK_OK(r.m.prompt_swap(back2, drop2, &r.h, &placed, &bytes));   /* not deferred: issues the first one, then its own */
        CHECK_EQ(placed, (int64_t)back2.size());
        CHECK(!r.m.prb_deferred());
        CHECK(!r.m.prb_copy_pfr());
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
        CHECK(r.resident() == before);   /* the residency the swaps found */
    }
    const Mover::PfrStats& st = r.m.pfr_stats();
    CHECK_EQ(st.deferred, (int64_t)20);
    CHECK_EQ(st.at_read, (int64_t)10);
    CHECK_EQ(st.at_other, (int64_t)10);
    CHECK_EQ(st.at_pass_end, (int64_t)0);
    /* a flush with nothing deferred is a no-op */
    CHECK_OK(res->prb_flush_deferred(rad::ResidencyTable::kPfrPassEnd));
    CHECK_EQ(r.m.pfr_stats().at_pass_end, (int64_t)0);
}

/* PREFILL round 116 (QUEUE R116 / P143): the PRB copy line's start -- card ms from the compute stream's mark at a swap's gate to its
 * copies' start on the transfer stream. A swap on an idle transfer stream starts at its gate (~0); one queued behind earlier transfer
 * work starts that work's length later. Marks only: the same units move, with the same bytes, either way. */
/* Lever FSB (tp8 loop D171, DECODE round 135, Mover::fsb_swap / fsb_publish / fsb_settle + place/fsb_pick.h): behind a BG body's segment
 * the next segment's pooled units are copied into the slots of the passed layers' coldest residents. The pick takes the next segment's
 * pooled units only (up to the budget) and as many victims of their class from the passed layers only; the swap drops the victims to
 * their host copies at once and copies the picked units in behind the compute stream, but leaves them PUBLISHED AT THEIR HOST COPIES and
 * in flight (busy, neither resident nor pooled: no other path takes them) until fsb_publish -- so a reader issued between reads the
 * right bytes in place and waits on nothing; prb_settle / fsb_settle before the publish change nothing; the publish puts each unit at
 * its slot (settled where the copy landed, else in transfer with its layer's event, settled by fsb_settle once it passed); a
 * prompt_swap naming an in-flight unit skips it. Twenty rounds, the body walking forward and back, compute in flight across every
 * swap: every unit's bytes are its own wherever it is published, no two share a byte, the resident count never changes, and nothing
 * stays in flight. */
TEST(lever_fsb_copies_the_next_segment_in_and_publishes_it_only_before_that_segment) {
    PrbRig r;
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build());
    REQUIRE(r.m.prb_keep());
    CHECK(r.bytes_ok());
    rad::ResidencyTable* res = r.m.residency();
    REQUIRE(res != nullptr);
    auto host_addr = [&](int32_t u) {   /* the unit's published address is its host copy (not a slab slot) */
        const MoveUnit& mu = r.plan.units[(size_t)u];
        const rad::WeightSlot* ws = res->lookup(mu.weights.front());
        return ws && r.h.tier(u) == Tier::HostPinned && ws->ready == nullptr;
    };
    auto n_res = [&]() { int n = 0; for (int32_t u : r.units) n += r.h.tier(u) == Tier::VRAM ? 1 : 0; return n; };
    const int res0 = n_res();
    /* the pick: layers [0, 2) passed, the next segment [2, 3), a budget of 3 */
    {
        const FsbPick pk = fsb_pick(r.plan, r.m, r.h, 0, 2, 2, 3, 3);
        REQUIRE(!pk.in.empty());
        CHECK(pk.in.size() <= 3);
        CHECK_EQ(pk.in.size(), pk.out.size());
        CHECK(pk.cand >= (int64_t)pk.in.size());
        for (int32_t u : pk.in) CHECK(r.plan.units[(size_t)u].layer == 2 && r.m.prb_pooled(u));
        for (int32_t u : pk.out) CHECK(r.plan.units[(size_t)u].layer < 2 && r.m.prb_resident(u));
        const FsbPick none = fsb_pick(r.plan, r.m, r.h, 0, 2, 2, 3, 0);
        CHECK(none.in.empty() && none.out.empty());
    }
    int64_t total_late = 0, total_landed = 0;
    for (int k = 0; k < 20; ++k) {
        /* odd rounds walk back: the body passed [2, 4), the next segment [0, 2) */
        const bool fwd = (k & 1) == 0;
        const FsbPick pk = fwd ? fsb_pick(r.plan, r.m, r.h, 0, 2, 2, 4, 4) : fsb_pick(r.plan, r.m, r.h, 2, 4, 0, 2, 4);
        if (pk.in.empty()) continue;
        r.work.run(r.compute);   /* readers in flight across the swap */
        int64_t placed = 0, bytes = 0;
        CHECK_OK(r.m.fsb_swap(pk.in, pk.out, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)pk.in.size());
        CHECK_EQ(bytes, placed * (int64_t)MiB);
        CHECK(r.m.fsb_unpublished());
        for (int32_t u : pk.in) {
            CHECK(r.m.fsb_holds(u));
            CHECK(r.h.busy(u));
            CHECK(!r.m.prb_pooled(u) && !r.m.prb_resident(u));   /* in flight: no other path takes it */
            CHECK(host_addr(u));                                 /* still read in place, waiting on nothing */
        }
        for (int32_t u : pk.out) CHECK(r.m.prb_pooled(u) && host_addr(u));
        /* a prompt_swap naming them skips them (no victim, no slot) */
        {
            int64_t p2 = 0, b2 = 0;
            CHECK_OK(r.m.prompt_swap(pk.in, std::vector<int32_t>{}, &r.h, &p2, &b2));
            CHECK_EQ(p2, 0);
        }
        CHECK(r.disjoint());
        std::vector<char*> at_host;
        for (int32_t u : pk.in) at_host.push_back(r.addr(u));
        if (k % 4 == 2) {
            /* published before the copies are known to have landed: in transfer with their layer's event, settled behind it */
            int64_t landed = 0, late = 0;
            CHECK_OK(r.m.fsb_publish(&r.h, &landed, &late));
            CHECK_EQ(landed + late, placed);
            total_late += late;
            total_landed += landed;
            CHECK(!r.m.fsb_unpublished());
            CHECK(r.bytes_ok());   /* syncs both streams: every published address holds its unit's bytes */
            r.m.prb_settle();
            r.m.fsb_settle(&r.h);
        } else {
            CHECK(r.bytes_ok());   /* the readers in between: right bytes in place (both streams drained here) */
            r.m.prb_settle();      /* PRB's settle and FSB's before the publish change nothing */
            r.m.fsb_settle(&r.h);
            for (int32_t u : pk.in) CHECK(r.m.fsb_holds(u) && host_addr(u));
            int64_t landed = 0, late = 0;
            CHECK_OK(r.m.fsb_publish(&r.h, &landed, &late));
            CHECK_EQ(landed, placed);   /* the copies had landed: published settled */
            CHECK_EQ(late, 0);
            total_landed += landed;
        }
        CHECK(!r.m.fsb_live());
        for (size_t i = 0; i < pk.in.size(); ++i) CHECK(r.addr(pk.in[i]) != at_host[i]);   /* moved to its slot at the publish */
        for (int32_t u : pk.in) {
            CHECK(!r.m.fsb_holds(u));
            CHECK(!r.h.busy(u));
            CHECK(r.m.prb_resident(u));
            CHECK(r.h.tier(u) == Tier::VRAM);
            CHECK(res->lookup(r.plan.units[(size_t)u].weights.front())->ready == nullptr);
        }
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        CHECK_EQ(n_res(), res0);   /* a swap moves residency, never adds or loses a slot */
    }
    CHECK(total_landed > 0);
    fprintf(stderr, "    lever FSB: 20 rounds, %lld units published settled, %lld in transfer\n", (long long)total_landed,
            (long long)total_late);
}

/* Lever FSP (tp8 loop D176, DECODE round 136, fn4 pp_xo_skip + 256 x J): before an idle follower issues a BG body whose X1 has not
 * landed, Engine::fsb_issue(h, t, h, h + kFspLayers, budget, pre) = fsb_pick over the body's whole range with the candidates' range
 * inside it: the candidates are the first layers' pooled units only, the victims the OTHER layers' residents only (never one of the
 * candidates' own layers, though they hold residents), coldest first; the swap is published at the pass's first segment right away
 * (in transfer where the copy has not landed), so the segment's kernels read the right bytes either way. Ten rounds with compute in
 * flight, alternating which half is first (the next body's start after the last one's): bytes, disjointness and the resident count
 * hold, nothing stays in flight. */
TEST(lever_fsp_copies_the_first_layers_in_from_the_others_and_publishes_at_the_first_segment) {
    PrbRig r;
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build());
    REQUIRE(r.m.prb_keep());
    CHECK(r.bytes_ok());
    auto n_res = [&]() { int n = 0; for (int32_t u : r.units) n += r.h.tier(u) == Tier::VRAM ? 1 : 0; return n; };
    const int res0 = n_res();
    int first_res = 0;   /* the first layers hold residents too: none may be a victim */
    for (int32_t u : r.units) first_res += r.plan.units[(size_t)u].layer < 2 && r.m.prb_resident(u) ? 1 : 0;
    {
        const FsbPick pk = fsb_pick(r.plan, r.m, r.h, 0, PrbRig::kL, 0, 2, 64);
        REQUIRE(!pk.in.empty());
        CHECK_EQ(pk.in.size(), pk.out.size());
        for (int32_t u : pk.in) CHECK(r.plan.units[(size_t)u].layer < 2 && r.m.prb_pooled(u));
        for (int32_t u : pk.out) CHECK(r.plan.units[(size_t)u].layer >= 2 && r.m.prb_resident(u));
        for (size_t i = 1; i < pk.out.size(); ++i) CHECK(r.h.heat(pk.out[i - 1]) <= r.h.heat(pk.out[i]));   /* coldest first */
        const FsbPick two = fsb_pick(r.plan, r.m, r.h, 0, PrbRig::kL, 0, 2, 2);
        CHECK(two.in.size() <= 2);
        fprintf(stderr, "    lever FSP pick: %zu of %lld pooled first-layer units in, %d first-layer residents never victims\n", pk.in.size(),
                (long long)pk.cand, first_res);
    }
    int64_t total = 0, late_n = 0;
    for (int k = 0; k < 10; ++k) {
        const bool lo = (k & 1) == 0;   /* odd rounds: layers [2, 4) are the body's first */
        const FsbPick pk = lo ? fsb_pick(r.plan, r.m, r.h, 0, PrbRig::kL, 0, 2, 3) : fsb_pick(r.plan, r.m, r.h, 0, PrbRig::kL, 2, 4, 3);
        if (pk.in.empty()) continue;
        for (int32_t u : pk.out) CHECK(lo ? r.plan.units[(size_t)u].layer >= 2 : r.plan.units[(size_t)u].layer < 2);
        r.work.run(r.compute);   /* the decode pass before the body still in flight */
        int64_t placed = 0, bytes = 0;
        CHECK_OK(r.m.fsb_swap(pk.in, pk.out, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)pk.in.size());
        CHECK(r.m.fsb_unpublished());
        int64_t landed = 0, late = 0;   /* the body's first segment: published at once */
        CHECK_OK(r.m.fsb_publish(&r.h, &landed, &late));
        CHECK_EQ(landed + late, placed);
        CHECK(!r.m.fsb_unpublished());
        late_n += late;
        total += placed;
        r.work.run(r.compute);   /* the segment's kernels read them (behind their layer's copy where it is in transfer) */
        CHECK(r.bytes_ok());
        r.m.prb_settle();
        r.m.fsb_settle(&r.h);
        CHECK(!r.m.fsb_live());
        for (int32_t u : pk.in) CHECK(r.m.prb_resident(u) && !r.h.busy(u) && r.h.tier(u) == Tier::VRAM);
        for (int32_t u : pk.out) CHECK(r.m.prb_pooled(u));
        CHECK(r.disjoint());
        CHECK_EQ(n_res(), res0);
    }
    CHECK(total > 0);
    fprintf(stderr, "    lever FSP: 10 rounds, %lld units in (%lld published in transfer)\n", (long long)total, (long long)late_n);
}

TEST(lever_prb_copy_line_says_when_the_copies_started_after_the_gate) {
    PrbRig r;
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build());
    REQUIRE(r.m.prb_keep());
    const std::vector<uint8_t> before = r.resident();
    std::vector<int32_t> body_pooled, other_res;
    for (int32_t u : r.units) {
        const MoveUnit& mu = r.plan.units[(size_t)u];
        if (mu.layer < PrbRig::kB && r.m.prb_pooled(u)) body_pooled.push_back(u);
        if (mu.layer >= PrbRig::kB && r.m.prb_resident(u)) other_res.push_back(u);
    }
    REQUIRE(body_pooled.size() >= 2);
    REQUIRE(other_res.size() >= body_pooled.size());
    std::vector<int32_t> out(other_res.begin(), other_res.begin() + (ptrdiff_t)body_pooled.size());
    /* 1. an idle transfer stream: the copies start at the gate */
    int64_t placed = 0, bytes = 0;
    float ms = -1.0f, st = -1.0f;
    int64_t cb = -1;
    CHECK_OK(r.m.prompt_swap(body_pooled, out, &r.h, &placed, &bytes));
    CHECK_EQ(placed, (int64_t)body_pooled.size());
    rad_stream_sync(r.compute);
    rad_stream_sync(r.m.transfer_stream());
    CHECK_EQ(r.m.prb_copy_time(&ms, &cb, &st), 1);
    CHECK(ms >= 0.0f);
    CHECK(st >= 0.0f);
    CHECK_EQ(cb, bytes);
    CHECK_EQ(r.m.prb_copy_time(&ms, &cb, &st), 0);   /* read once */
    CHECK(st < 0.0f);                                 /* nothing read: no start */
    CHECK(r.bytes_ok());
    r.m.prb_settle();
    /* 2. the way back, queued behind earlier transfer-stream work (a 192 MiB copy, timed by its own marks): the copies start that
     *    copy's length after the gate (the gate's compute mark lands at once: nothing runs on the compute stream) */
    const int64_t qb = 192 * MiB;
    void* qa = rad_dev_alloc(qb, RAD_MEM_DEVICE);
    void* qc = rad_dev_alloc(qb, RAD_MEM_DEVICE);
    REQUIRE(qa && qc);
    RadEvent q0 = nullptr, q1 = nullptr;
    REQUIRE(rad_event_create_local(&q0) == 0 && rad_event_create_local(&q1) == 0);
    rad_stream_sync(r.compute);
    CHECK_OK(rad_event_record(q0, r.m.transfer_stream()));
    CHECK_OK(rad_memcpy_async(qc, qa, qb, r.m.transfer_stream()));
    CHECK_OK(rad_event_record(q1, r.m.transfer_stream()));
    CHECK_OK(r.m.prompt_swap(out, body_pooled, &r.h, &placed, &bytes));
    CHECK_EQ(placed, (int64_t)out.size());
    rad_stream_sync(r.compute);
    rad_stream_sync(r.m.transfer_stream());
    float qms = -1.0f;
    CHECK_OK(rad_event_elapsed_ms(q0, q1, &qms));
    CHECK_EQ(r.m.prb_copy_time(&ms, &cb, &st), 1);
    CHECK(qms > 0.0f);
    CHECK(st >= 0.5f * qms);   /* behind the queued copy (the swap was issued right after it) */
    CHECK(ms >= 0.0f);
    CHECK_EQ(cb, bytes);
    CHECK(r.bytes_ok());
    CHECK(r.disjoint());
    r.m.prb_settle();
    CHECK(r.resident() == before);   /* the same moves as without the marks */
    rad_event_destroy(q0);
    rad_event_destroy(q1);
    rad_dev_free(qa, RAD_MEM_DEVICE);
    rad_dev_free(qc, RAD_MEM_DEVICE);
}

/* Lever PSS (tp8 loop R116, fn4 pp_prb_x bit 8192): a PRB swap copies on a transfer stream of its own. (1) Behind a long copy queued on
 * the shared transfer stream it starts at its gate (the same swap without PSS waits that copy's length: the test above); (2) the shared
 * stream waits on its end: syncing the shared stream alone finds the swap's copies landed, and a write into a slot the swap filled,
 * issued on the shared stream right after it, lands after the swap's copy;
 * (3) a PSS swap after a shared-stream swap whose copies are still queued waits for them: it drops that swap's units and refills their
 * slots, and every unit's bytes stay right. The same units move as without PSS (the residency at the end is the one the swaps found). */
TEST(lever_pss_a_prb_swap_on_its_own_stream_skips_the_queue_and_keeps_the_order) {
    PrbRig r;
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build());
    REQUIRE(r.m.prb_keep());
    const std::vector<uint8_t> before = r.resident();
    std::vector<int32_t> body_pooled, other_res;
    for (int32_t u : r.units) {
        const MoveUnit& mu = r.plan.units[(size_t)u];
        if (mu.layer < PrbRig::kB && r.m.prb_pooled(u)) body_pooled.push_back(u);
        if (mu.layer >= PrbRig::kB && r.m.prb_resident(u)) other_res.push_back(u);
    }
    REQUIRE(body_pooled.size() >= 2);
    REQUIRE(other_res.size() >= body_pooled.size());
    std::vector<int32_t> out(other_res.begin(), other_res.begin() + (ptrdiff_t)body_pooled.size());
    const int64_t qb = 384 * MiB;
    void* qa = rad_dev_alloc(qb, RAD_MEM_DEVICE);
    void* qc = rad_dev_alloc(qb, RAD_MEM_DEVICE);
    REQUIRE(qa && qc);
    RadEvent q0 = nullptr, q1 = nullptr;
    REQUIRE(rad_event_create_local(&q0) == 0 && rad_event_create_local(&q1) == 0);
    int64_t placed = 0, bytes = 0, cb = -1;
    float ms = -1.0f, qms = -1.0f;
    /* (1) behind the queued copy, with PSS: the swap does not wait for it */
    CHECK(r.m.prb_swap_stream() == nullptr);   /* made at the first PSS swap */
    rad_stream_sync(r.compute);
    CHECK_OK(rad_event_record(q0, r.m.transfer_stream()));
    CHECK_OK(rad_memcpy_async(qc, qa, qb, r.m.transfer_stream()));
    CHECK_OK(rad_event_record(q1, r.m.transfer_stream()));
    r.m.prb_own_stream(true);
    CHECK_OK(r.m.prompt_swap(body_pooled, out, &r.h, &placed, &bytes));
    CHECK_EQ(placed, (int64_t)body_pooled.size());
    REQUIRE(r.m.prb_swap_stream() != nullptr);
    rad_stream_sync(r.m.prb_swap_stream());
    float st_mid = -1.0f;
    {
        /* the swap's own copies have landed while the queued copy may still run: read the line as soon as its marks pass */
        int got = 0;
        for (Deadline dl; !dl.passed() && got == 0;) got = r.m.prb_copy_time(&ms, &cb, &st_mid);
        CHECK_EQ(got, 1);
    }
    rad_stream_sync(r.compute);
    rad_stream_sync(r.m.transfer_stream());
    CHECK_OK(rad_event_elapsed_ms(q0, q1, &qms));
    CHECK(qms > 0.0f);
    CHECK(st_mid >= 0.0f);
    CHECK(st_mid < 0.5f * qms);   /* not behind the queued copy */
    CHECK(r.m.prb_copy_pss());
    CHECK_EQ(cb, bytes);
    CHECK(r.bytes_ok());
    CHECK(r.disjoint());
    r.m.prb_settle();
    /* (2) the shared stream is ordered behind the swap: a write into the last unit the swap placed, issued on the shared stream right
     *     after the swap, is the bytes that stay (then the unit's own bytes are put back for the rest of the test) */
    std::vector<int32_t> back(out.begin(), out.end());
    CHECK_OK(r.m.prompt_swap(back, body_pooled, &r.h, &placed, &bytes));   /* PSS still on: the victims come back */
    CHECK_EQ(placed, (int64_t)back.size());
    rad_stream_sync(r.m.transfer_stream());   /* the shared stream alone: it waited on the swap's end, so every copy has landed */
    for (int32_t u : back) CHECK(std::memcmp(r.addr(u), r.want[(size_t)u].data(), r.want[(size_t)u].size()) == 0);
    const int32_t last = back.back();
    const int64_t lb = r.plan.units[(size_t)last].bytes;
    std::vector<uint8_t> junk((size_t)lb, 0xA5);
    char* slot = r.addr(last);
    CHECK_OK(rad_memcpy_async(slot, junk.data(), lb, r.m.transfer_stream()));
    rad_stream_sync(r.m.transfer_stream());
    rad_stream_sync(r.m.prb_swap_stream());
    CHECK(std::memcmp(slot, junk.data(), (size_t)lb) == 0);   /* the shared stream's write landed after the swap's copy */
    CHECK_OK(rad_memcpy_async(slot, r.want[(size_t)last].data(), lb, r.compute));
    rad_stream_sync(r.compute);
    CHECK(r.bytes_ok());
    r.m.prb_settle();
    /* (3) a shared-stream swap queued behind the long copy, then a PSS swap that drops its units and refills their slots */
    rad_stream_sync(r.compute);
    CHECK_OK(rad_memcpy_async(qc, qa, qb, r.m.transfer_stream()));
    r.m.prb_own_stream(false);
    CHECK_OK(r.m.prompt_swap(body_pooled, out, &r.h, &placed, &bytes));   /* its copies wait behind the long copy */
    CHECK_EQ(placed, (int64_t)body_pooled.size());
    r.m.prb_own_stream(true);
    CHECK_OK(r.m.prompt_swap(out, body_pooled, &r.h, &placed, &bytes));   /* drops them, the victims take their slots back */
    CHECK_EQ(placed, (int64_t)out.size());
    CHECK(r.bytes_ok());   /* the earlier swap's late copies did not land over the later one's */
    CHECK(r.disjoint());
    r.m.prb_settle();
    CHECK(r.resident() == before);
    r.m.prb_own_stream(false);
    rad_event_destroy(q0);
    rad_event_destroy(q1);
    rad_dev_free(qa, RAD_MEM_DEVICE);
    rad_dev_free(qc, RAD_MEM_DEVICE);
}

/* Lever PIE (tp8 loop P132, PREFILL round 111): the body enters while the leader is idle, the next head release adopts it
 * with a top-up -- the body units that left the card since (on the pair: the arena's recall of its lent slots) -- and the
 * prompt's leave restores the residency the idle entry found; or the next step is not a long prompt's body pass and the
 * leave comes first. Mover level: the two swaps' lists appended as Engine::prb_enter(how 1, then 2) appends them. */
TEST(lever_pie_idle_entry_then_top_up_then_leave_restores_the_residency) {
    PrbRig r;
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build());
    REQUIRE(r.m.prb_keep());
    const std::vector<uint8_t> before = r.resident();
    std::vector<int32_t> body_pooled, other_res;
    for (int32_t u : r.units) {
        const MoveUnit& mu = r.plan.units[(size_t)u];
        if (mu.layer < PrbRig::kB && r.m.prb_pooled(u)) body_pooled.push_back(u);
        if (mu.layer >= PrbRig::kB && r.m.prb_resident(u)) other_res.push_back(u);
    }
    REQUIRE(body_pooled.size() >= 2);
    REQUIRE(other_res.size() >= body_pooled.size());
    for (int k = 0; k < 10; ++k) {
        /* 1. the idle entry: part of the body (the rest stays pooled, as units in lent slots would at the pair's idle) */
        const size_t half = body_pooled.size() / 2;
        std::vector<int32_t> in1(body_pooled.begin(), body_pooled.begin() + (ptrdiff_t)half);
        std::vector<int32_t> out1(other_res.begin(), other_res.begin() + (ptrdiff_t)half);
        std::vector<int32_t> prb_in, prb_out;
        int64_t placed = 0, bytes = 0;
        CHECK_OK(r.m.prompt_swap(in1, out1, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)half);
        for (int32_t u : in1) if (r.m.prb_resident(u)) prb_in.push_back(u);
        for (int32_t u : out1) if (r.m.prb_pooled(u)) prb_out.push_back(u);
        CHECK_EQ(prb_in.size(), half);
        CHECK_EQ(prb_out.size(), half);
        /* the swap's copy line: once, with its bytes, after the copies landed */
        rad_stream_sync(r.m.transfer_stream());
        float ms = -1.0f;
        int64_t cb = -1;
        CHECK_EQ(r.m.prb_copy_time(&ms, &cb), 1);   /* the host backend times its events */
        CHECK(ms >= 0.0f);
        CHECK_EQ(cb, (int64_t)half * (int64_t)MiB);
        CHECK_EQ(r.m.prb_copy_time(&ms, &cb), 0);   /* read once */
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
        /* 2. the adopting head release: the top-up takes the body's units still pooled, against the next coldest victims */
        r.work.run(r.compute);
        std::vector<int32_t> in2, out2;
        for (int32_t u : body_pooled) if (r.m.prb_pooled(u)) in2.push_back(u);
        for (int32_t u : other_res) if (r.m.prb_resident(u)) out2.push_back(u);
        CHECK_EQ(in2.size(), body_pooled.size() - half);
        out2.resize(in2.size());
        CHECK_OK(r.m.prompt_swap(in2, out2, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)in2.size());
        for (int32_t u : in2) if (r.m.prb_resident(u)) prb_in.push_back(u);
        for (int32_t u : out2) if (r.m.prb_pooled(u)) prb_out.push_back(u);
        for (int32_t u : r.units)
            if (r.plan.units[(size_t)u].layer < PrbRig::kB) CHECK(r.h.tier(u) == Tier::VRAM);   /* the whole body on the card */
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
        /* 3. the leave: the appended victims back (lowest layer first, as prb_leave sorts them), the appended body out */
        r.work.run(r.compute);
        std::vector<int32_t> back = prb_out;
        std::stable_sort(back.begin(), back.end(), [&](int32_t a, int32_t c) {
            return r.plan.units[(size_t)a].layer < r.plan.units[(size_t)c].layer;
        });
        CHECK_OK(r.m.prompt_swap(back, prb_in, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)back.size());
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
        CHECK(r.resident() == before);   /* the residency the idle entry found */
    }
}

TEST(lever_pie_decides_adopt_leave_and_idle_entry_by_prbs_rule_and_pel_leaves_behind_the_last_head) {
    using rad::PieAct;
    /* PRB's enter rule: a body pass, no decode rows, >= min rows, >= rows to come */
    CHECK(rad::prb_enter_rule(true, 0, 2048, 2048, 13568, 8192));
    CHECK(!rad::prb_enter_rule(false, 0, 2048, 2048, 13568, 8192));   /* not a body pass (no PSK, or a pass past the body) */
    CHECK(!rad::prb_enter_rule(true, 16, 2048, 2048, 13568, 8192));   /* decode rows beside */
    CHECK(!rad::prb_enter_rule(true, 0, 1441, 2048, 13568, 8192));    /* a short piece */
    CHECK(!rad::prb_enter_rule(true, 0, 2048, 2048, 8191, 8192));     /* too little to come */
    /* the head release after an idle entry: the cold cells' first chunks adopt (16k / 64k / 130k: 13,568 / 63,232 /
     * 128,768 rows still to come at 2,048 rows), anything else leaves; no idle entry = PRB as before */
    CHECK(rad::pie_on_head_release(true, true, 0, 2048, 2048, 13568, 8192) == PieAct::kAdopt);
    CHECK(rad::pie_on_head_release(true, true, 0, 2048, 2048, 63232, 8192) == PieAct::kAdopt);
    CHECK(rad::pie_on_head_release(true, true, 0, 2048, 2048, 128768, 8192) == PieAct::kAdopt);
    CHECK(rad::pie_on_head_release(true, false, 32, 32, 2048, 0, 8192) == PieAct::kLeave);       /* a decode step */
    CHECK(rad::pie_on_head_release(true, true, 0, 917, 2048, 0, 8192) == PieAct::kLeave);        /* a short prompt */
    CHECK(rad::pie_on_head_release(true, true, 0, 2048, 2048, 4096, 8192) == PieAct::kLeave);    /* a 6k prompt */
    CHECK(rad::pie_on_head_release(true, true, 16, 2048, 2048, 29184, 8192) == PieAct::kLeave);  /* beside decode rows */
    CHECK(rad::pie_on_head_release(false, true, 0, 2048, 2048, 13568, 8192) == PieAct::kNone);
    /* the idle tick */
    const uint64_t ms = 1000000ull;
    CHECK(!rad::pie_idle_enters(0, 1, 10000 * ms, false));          /* off */
    CHECK(!rad::pie_idle_enters(500 * ms, 0, 10000 * ms, false));   /* the stretch not started */
    CHECK(!rad::pie_idle_enters(500 * ms, 100 * ms, 599 * ms, false));
    CHECK(rad::pie_idle_enters(500 * ms, 100 * ms, 600 * ms, false));
    CHECK(!rad::pie_idle_enters(500 * ms, 100 * ms, 600 * ms, true));   /* the body already in */
    CHECK(!rad::pie_idle_enters(500 * ms, 700 * ms, 600 * ms, false));  /* a clock before the stretch */
    /* lever PEL: only the last chunk's head (the step PRB's tail release would leave at), only with the body in */
    CHECK(rad::pel_leaves_at_head(true, true, 0, 4042, 4042));
    CHECK(!rad::pel_leaves_at_head(false, true, 0, 4042, 4042));   /* off: the tail release leaves, as PRB */
    CHECK(!rad::pel_leaves_at_head(true, false, 0, 4042, 4042));   /* the body already out (left, or never in) */
    CHECK(!rad::pel_leaves_at_head(true, true, 1, 4042, 4042));    /* a draft pass */
    CHECK(!rad::pel_leaves_at_head(true, true, 0, -1, 4041));      /* more chunks follow */
    CHECK(!rad::pel_leaves_at_head(true, true, 0, 4042, 4041));    /* another lane's step before it */
    /* lever RGH (tp8 loop P152): the leader holds the arena loan's regrow only with the bit, PRB on and the body held */
    CHECK(rad::rgh_holds(true, true, true, true));
    CHECK(!rad::rgh_holds(false, true, true, true));   /* a follower: its IFL sets the loan at FPIE's idle entry */
    CHECK(!rad::rgh_holds(true, false, true, true));   /* off: today's regrow */
    CHECK(!rad::rgh_holds(true, true, false, true));   /* no PRB on this start */
    CHECK(!rad::rgh_holds(true, true, true, false));   /* the body out (left, or never in): decode regrows as before */
    /* RADIANCE_PP_PRB_IDLE_MS */
    CHECK_EQ(rad::pie_parse_ms(nullptr), (uint64_t)0);
    CHECK_EQ(rad::pie_parse_ms(""), (uint64_t)0);
    CHECK_EQ(rad::pie_parse_ms("0"), (uint64_t)0);
    CHECK_EQ(rad::pie_parse_ms("-5"), (uint64_t)0);
    CHECK_EQ(rad::pie_parse_ms("500ms"), (uint64_t)0);
    CHECK_EQ(rad::pie_parse_ms("600001"), (uint64_t)0);
    CHECK_EQ(rad::pie_parse_ms("1"), ms);
    CHECK_EQ(rad::pie_parse_ms("500"), 500 * ms);
    CHECK_EQ(rad::pie_parse_ms("600000"), 600000 * ms);
}

/* Lever FPIE (tp8 loop R113, PREFILL round 113): PIE on the follower. The idle time in force: RADIANCE_PP_FOL_PRB_IDLE_MS at the
 * follower's start wins; else fn4 pp_prb_x bit 32 at 3,000 ms; else off (today). At the first run frame after its idle entry the
 * follower adopts the body for the frame PRB's follower rule enters at (the leader keeps its body: frame bit 12; a prompt-only
 * pass of >= min rows that stops short of the last layer) and leaves first for any other frame. The START 57 colds' first
 * frames (16k / 64k / 130k: 2,048 rows, keep, a PSK body pass) adopt; a decode frame, a short prompt's frame, a frame the leader
 * does not keep (its own body out: no PIE / PRB entry there) and a MIXED frame leave. */
TEST(lever_fpie_idle_time_and_the_first_frames_adopt_or_leave) {
    using rad::PieAct;
    const uint64_t ms = 1000000ull;
    CHECK_EQ(rad::fpie_idle_ns(0, 0), (uint64_t)0);                    /* today */
    CHECK_EQ(rad::fpie_idle_ns(0, 27), (uint64_t)0);                   /* the stack's pp_prb_x 27: no bit 32 */
    CHECK_EQ(rad::fpie_idle_ns(0, 31), (uint64_t)0);
    CHECK_EQ(rad::fpie_idle_ns(0, 32), 3000 * ms);                     /* bit 32 in process */
    CHECK_EQ(rad::fpie_idle_ns(0, 59), 3000 * ms);                     /* 27 + 32 */
    CHECK_EQ(rad::fpie_idle_ns(0, 63), 3000 * ms);
    CHECK_EQ(rad::fpie_idle_ns(0, -1), (uint64_t)0);                   /* never set: no bits */
    CHECK_EQ(rad::fpie_idle_ns(500 * ms, 0), 500 * ms);                /* the start's env: on without the bit */
    CHECK_EQ(rad::fpie_idle_ns(500 * ms, 59), 500 * ms);               /* the env's time wins over the bit's */
    CHECK_EQ(rad::fpie_idle_ns(rad::pie_parse_ms("3000"), 0), 3000 * ms);
    CHECK_EQ(rad::fpie_idle_ns(rad::pie_parse_ms("0"), 0), (uint64_t)0);
    CHECK_EQ(rad::fpie_idle_ns(rad::pie_parse_ms("x"), 32), 3000 * ms);   /* a bad env value = unset */
    /* the idle tick: the follower's stretch starts at its first tick after a step frame, enters once N has passed */
    CHECK(!rad::pie_idle_enters(rad::fpie_idle_ns(0, 27), 100 * ms, 10000 * ms, false));
    CHECK(!rad::pie_idle_enters(rad::fpie_idle_ns(0, 59), 100 * ms, 3099 * ms, false));
    CHECK(rad::pie_idle_enters(rad::fpie_idle_ns(0, 59), 100 * ms, 3100 * ms, false));
    CHECK(!rad::pie_idle_enters(rad::fpie_idle_ns(0, 59), 100 * ms, 3100 * ms, true));   /* the body in (a prompt's) */
    /* the first run frame after the idle entry */
    CHECK(rad::fpie_on_frame(true, true, true, 0, 2048, 2048) == PieAct::kAdopt);     /* a cold's chunk 0 the leader keeps */
    CHECK(rad::fpie_on_frame(true, true, true, 0, 4096, 2048) == PieAct::kAdopt);     /* a span piece */
    CHECK(rad::fpie_on_frame(true, false, true, 0, 2048, 2048) == PieAct::kLeave);    /* the leader does not keep (its body out) */
    CHECK(rad::fpie_on_frame(true, true, false, 0, 2113, 2048) == PieAct::kLeave);    /* a pass through every layer */
    CHECK(rad::fpie_on_frame(true, false, false, 32, 32, 2048) == PieAct::kLeave);    /* a decode frame */
    CHECK(rad::fpie_on_frame(true, true, true, 16, 2048, 2048) == PieAct::kLeave);    /* decode rows beside */
    CHECK(rad::fpie_on_frame(true, true, true, 0, 917, 2048) == PieAct::kLeave);      /* a short prompt */
    CHECK(rad::fpie_on_frame(false, true, true, 0, 2048, 2048) == PieAct::kNone);     /* no idle entry: PRB's follower rule as before */
    CHECK_EQ(rad::kPrbXFpie, 32);
    CHECK_EQ(rad::kFpieDefaultMs, (uint64_t)3000);
}

/* Lever FEL (tp8 loop R113, PREFILL round 113): the follower's early leave. Its flags: RADIANCE_PP_FOL_EARLY_LEAVE 1 / 2 / 3 at the
 * follower's start wins, else pp_prb_x 64 (FEL) + 128 (the cone fill) + 256 (armed passes too); 128 / 256 alone are nothing. The
 * split: only the prompt's last pass with PRB's body in, a lone prompt pass that runs whole today, unarmed unless 256, at a
 * declared boundary strictly inside the pass (START 57's 16k: the last pass [10, 31) at --pp-cut 10,31 -> [10, 20) + [20, 31);
 * 64k / 130k's last pass is armed at the full plan's level: as before without 256). */
TEST(lever_fel_mode_and_which_last_pass_runs_as_body_and_cone_segments) {
    using rad::kFelOn; using rad::kFelFill; using rad::kFelArmed;
    CHECK_EQ(rad::fel_mode(0, 0), 0);
    CHECK_EQ(rad::fel_mode(0, 59), 0);                                    /* the stack + FPIE: no FEL */
    CHECK_EQ(rad::fel_mode(0, 64), kFelOn);
    CHECK_EQ(rad::fel_mode(0, 91), kFelOn);                               /* 27 + 64 */
    CHECK_EQ(rad::fel_mode(0, 128), 0);                                   /* the fill alone is nothing */
    CHECK_EQ(rad::fel_mode(0, 256), 0);                                   /* armed alone is nothing */
    CHECK_EQ(rad::fel_mode(0, 192), kFelOn | kFelFill);
    CHECK_EQ(rad::fel_mode(0, 251), kFelOn | kFelFill);                   /* 27 + 32 + 64 + 128 */
    CHECK_EQ(rad::fel_mode(0, 320), kFelOn | kFelArmed);                  /* 64 + 256 */
    CHECK_EQ(rad::fel_mode(0, 507), kFelOn | kFelFill | kFelArmed);       /* 27 + 32 + 64 + 128 + 256 */
    CHECK_EQ(rad::fel_mode(0, -1), 0);
    CHECK_EQ(rad::fel_mode(1, 0), kFelOn);                                /* the start's env */
    CHECK_EQ(rad::fel_mode(2, 0), kFelOn | kFelFill);
    CHECK_EQ(rad::fel_mode(3, 0), kFelOn | kFelFill | kFelArmed);
    CHECK_EQ(rad::fel_mode(1, 507), kFelOn);                              /* the env wins */
    CHECK_EQ(rad::kPrbXFel, 64);
    CHECK_EQ(rad::kPrbXFelFill, 128);
    CHECK_EQ(rad::kPrbXFelArmed, 256);
    const int on = kFelOn, all = kFelOn | kFelFill | kFelArmed;
    /* flags, prb_on, last, lone, split, armed, declared, h0, L, t */
    CHECK(rad::fel_splits(on, true, true, true, false, false, true, 10, 20, 31));      /* START 57's 16k last pass */
    CHECK(rad::fel_splits(kFelOn | kFelFill, true, true, true, false, false, true, 10, 20, 32));   /* at 10,32, with the fill */
    CHECK(!rad::fel_splits(0, true, true, true, false, false, true, 10, 20, 31));      /* off */
    CHECK(!rad::fel_splits(on, false, true, true, false, false, true, 10, 20, 31));    /* the body not in (no PRB entry) */
    CHECK(!rad::fel_splits(on, true, false, true, false, false, true, 10, 20, 31));    /* a body pass: more chunks follow */
    CHECK(!rad::fel_splits(on, true, true, false, false, false, true, 10, 20, 31));    /* decode rows beside (MIXED) */
    CHECK(!rad::fel_splits(all, true, true, true, true, false, true, 10, 20, 31));     /* already in segments (M4 / BG) */
    CHECK(!rad::fel_splits(on, true, true, true, false, true, true, 10, 20, 31));      /* the stager armed (64k / 130k's last pass) */
    CHECK(!rad::fel_splits(kFelOn | kFelFill, true, true, true, false, true, true, 10, 20, 31));
    CHECK(rad::fel_splits(kFelOn | kFelArmed, true, true, true, false, true, true, 10, 20, 31));   /* 256: taken, runs unarmed */
    CHECK(rad::fel_splits(all, true, true, true, false, true, true, 10, 20, 31));
    CHECK(!rad::fel_splits(all, true, true, true, false, false, false, 10, 20, 31));   /* 20 not a declared boundary */
    CHECK(!rad::fel_splits(all, true, true, true, false, false, true, 20, 20, 31));    /* nothing below L in this pass */
    CHECK(!rad::fel_splits(all, true, true, true, false, false, true, 10, 31, 31));    /* nothing from L on */
}

/* Lever FLH (tp8 loop R115, PREFILL round 115): pp_prb_x + 4096 -- a FEL / FRL last pass's segments that the stager does not arm hold
 * the link around their collectives (the Ctx side: runtime_test flh_*). The engine asks only on a FEL pass; the bit changes no FEL
 * mode, no part and nothing else of the flag set (FEL's flags with and without it are equal); 4096 alone, or on a pass that is not
 * FEL's, holds nothing; an armed segment is the Ctx's to hold (flh_hold with armed = true is false). */
TEST(lever_flh_holds_only_a_fel_pass_s_unarmed_segments_and_changes_no_fel_flag) {
    CHECK_EQ(rad::kPrbXFlh, 4096);
    for (int v : { 64, 1088, 1147, 1403, 1915, 3451, 3963 }) {
        CHECK_EQ(rad::fel_mode(0, v + 4096), rad::fel_mode(0, v));       /* FLH is no FEL flag */
        CHECK(rad::flh_hold(v + 4096, true, false));
        CHECK(!rad::flh_hold(v, true, false));                          /* today */
        CHECK(!rad::flh_hold(v + 4096, false, false));                  /* not a FEL pass */
        CHECK(!rad::flh_hold(v + 4096, true, true));                    /* armed: the Ctx holds anyway */
        const std::vector<int32_t> segs = { 12, 14, 16, 18, 20 };
        CHECK(rad::fel_parts(rad::fel_mode(0, v + 4096), 10, 20, 31, segs) == rad::fel_parts(rad::fel_mode(0, v), 10, 20, 31, segs));
    }
    CHECK(!rad::flh_hold(0, true, false));
    CHECK(rad::flh_hold(4096, true, false));    /* the engine asks only where FEL split the pass (FEL needs 64) */
    CHECK_EQ(rad::fel_mode(0, 4096), 0);
    CHECK(!rad::flh_hold(-1, true, false));
}

/* Lever FRL (tp8 loop R114, PREFILL round 114): FEL's leave rolled over the last pass's body. The flag (pp_prb_x 1024, with 64), the
 * parts (the body cut at the declared boundaries inside it, then the cone), and on a PRB rig with a two-layer body the rolling leave
 * itself: the entry, then behind each body layer's 'segment' (compute work in flight) that layer's body units leave by address and
 * the victims come back into their slots lowest layer first, as many of each class as were freed; the final leave takes the rest.
 * Every step keeps each unit's bytes, no two units share bytes, every victim placed is resident, and the end state is the
 * residency before the entry (x10). */
TEST(lever_frl_parts_and_the_rolled_leave_restore_the_residency_by_address) {
    using rad::kFelOn; using rad::kFelArmed; using rad::kFelRoll;
    CHECK_EQ(rad::kPrbXFrl, 1024);
    CHECK_EQ(rad::fel_mode(0, 1024), 0);                                 /* FRL alone is nothing */
    CHECK_EQ(rad::fel_mode(0, 1088), kFelOn | kFelRoll);                 /* 64 + 1024 */
    CHECK_EQ(rad::fel_mode(0, 1147), kFelOn | kFelRoll);                 /* 59 + 64 + 1024 */
    CHECK_EQ(rad::fel_mode(0, 1403), kFelOn | kFelArmed | kFelRoll);     /* + 256 */
    CHECK_EQ(rad::fel_mode(0, 1915), kFelOn | kFelArmed | kFelRoll);     /* + 512 (IFL: not FEL's) */
    CHECK_EQ(rad::fel_mode(1, 1147), kFelOn);                            /* the start's env wins */
    using rad::kFelConeArm;
    CHECK_EQ(rad::kPrbXFrlArm, 2048);
    CHECK_EQ(rad::fel_mode(0, 3451), kFelOn | kFelArmed | kFelRoll | kFelConeArm);   /* 1403 + 2048 */
    CHECK_EQ(rad::fel_mode(0, 3963), kFelOn | kFelArmed | kFelRoll | kFelConeArm);   /* + IFL */
    CHECK_EQ(rad::fel_mode(0, 59 + 64 + 1024 + 2048), kFelOn | kFelRoll);           /* no 256: no armed pass, nothing to keep */
    CHECK_EQ(rad::fel_mode(0, 59 + 64 + 256 + 2048), kFelOn | kFelArmed);           /* no roll: FEL's unarmed cone */
    CHECK_EQ(rad::fel_mode(0, 2048), 0);
    using PP = std::vector<std::pair<int, int>>;
    const std::vector<int32_t> segs = { 22, 12, 20, 14, 16, 18, 24 };    /* RADIANCE_PP_SEG_LAYERS=2 at 10,31, any order */
    CHECK(rad::fel_parts(kFelOn, 10, 20, 31, segs) == (PP{ { 10, 20 }, { 20, 31 } }));   /* FEL: two parts */
    CHECK(rad::fel_parts(kFelOn | kFelRoll, 10, 20, 31, segs) ==
          (PP{ { 10, 12 }, { 12, 14 }, { 14, 16 }, { 16, 18 }, { 18, 20 }, { 20, 31 } }));
    CHECK(rad::fel_parts(kFelOn | kFelRoll, 10, 20, 31, {}) == (PP{ { 10, 20 }, { 20, 31 } }));   /* no boundary inside */
    CHECK(rad::fel_parts(kFelOn | kFelRoll, 13, 20, 31, segs) ==
          (PP{ { 13, 14 }, { 14, 16 }, { 16, 18 }, { 18, 20 }, { 20, 31 } }));   /* a reverse band's h0 */

    for (int rep = 0; rep < 10; ++rep) {
        PrbRig r;
        REQUIRE(r.plan.dynamic);
        CHECK_OK(r.build());
        REQUIRE(r.m.prb_keep());
        const std::vector<uint8_t> before = r.resident();
        constexpr int kBody = 2;   /* layers 0, 1 = the body here; 2, 3 the cone */
        std::vector<int32_t> byl[kBody], in, out;
        for (int32_t u : r.units) {
            const MoveUnit& mu = r.plan.units[(size_t)u];
            if (mu.layer < kBody && r.m.prb_pooled(u)) byl[mu.layer].push_back(u);
            if (mu.layer >= kBody && r.m.prb_resident(u)) out.push_back(u);
        }
        /* the entry's in-list, both body layers in it (alternating), as long as the victims it can take */
        for (size_t i = 0; in.size() < out.size() && (i < byl[0].size() || i < byl[1].size()); ++i)
            for (int l = 0; l < kBody; ++l)
                if (i < byl[l].size() && in.size() < out.size()) in.push_back(byl[l][i]);
        out.resize(in.size());
        REQUIRE(in.size() >= 2);
        REQUIRE(!byl[0].empty() && !byl[1].empty());
        int64_t placed = 0, bytes = 0;
        CHECK_OK(r.m.prompt_swap(in, out, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)in.size());
        std::vector<int32_t> prb_in, prb_out;
        for (int32_t u : in) if (r.m.prb_resident(u)) prb_in.push_back(u);
        for (int32_t u : out) if (r.m.prb_pooled(u)) prb_out.push_back(u);
        r.m.prb_settle();
        /* the rolled leave: behind body layer l's segment, its body units out and the victims into their slots (prb_leave_part) */
        for (int l = 0; l < kBody; ++l) {
            r.work.run(r.compute);   /* the segment's kernels in flight */
            std::vector<int32_t> drop, keep;
            for (int32_t u : prb_in) (r.plan.units[(size_t)u].layer == l ? drop : keep).push_back(u);
            std::vector<int32_t> back;
            for (int32_t u : prb_out) if (r.m.prb_pooled(u)) back.push_back(u);
            std::stable_sort(back.begin(), back.end(), [&](int32_t a, int32_t c) {
                return r.plan.units[(size_t)a].layer < r.plan.units[(size_t)c].layer;
            });
            CHECK_OK(r.m.prompt_swap(back, drop, &r.h, &placed, &bytes));
            CHECK_EQ(placed, std::min<int64_t>((int64_t)drop.size(), (int64_t)back.size()));   /* one class here */
            for (int32_t u : drop) CHECK(r.m.prb_pooled(u));
            for (int32_t u : keep) CHECK(r.m.prb_resident(u));             /* the later body layers stay on the card */
            int64_t now_res = 0;
            for (int32_t u : back) if (r.m.prb_resident(u)) ++now_res;
            CHECK_EQ(now_res, placed);
            if (placed > 0 && placed < (int64_t)back.size())                  /* lowest layer first */
                for (size_t i = 1; i < back.size(); ++i)
                    if (r.m.prb_resident(back[i])) CHECK(r.m.prb_resident(back[i - 1]));
            prb_in.swap(keep);
            std::vector<int32_t> left;
            for (int32_t u : prb_out) if (r.m.prb_pooled(u)) left.push_back(u);
            prb_out.swap(left);
            CHECK(r.bytes_ok());
            CHECK(r.disjoint());
            r.m.prb_settle();
        }
        CHECK(prb_in.empty());
        CHECK(prb_out.empty());
        CHECK(r.resident() == before);   /* the residency the entry found */
    }
}

/* Lever TFL (tp8 loop P134, PREFILL round 112): the fill's choice. Per class as many tail units as the class has body units to
 * give: the tail's lowest layers first, the body's coldest first; a class with no body unit to give fills nothing. */
/* Lever IFL (tp8 loop R114, PREFILL round 114): the follower's idle fill. The switch bit (pp_prb_x 512) and the loan step
 * (prb_pie.h ifl_act); then on a PRB rig with an arena lender, three orders of one cold prompt's start:
 *   0 today: the entry at the first frame with the loan at 0, the loan regrown to the body pass's level behind that pass (the
 *     follower's arena_tick after a run frame) -- the dispatch behind the next pass fills the lent slots (copies a body pass
 *     shares the link with);
 *   1 IFL from a loan of 0: grown to the cap, the entry, the fill (idle_tick) -- the dispatch behind the pass fills nothing;
 *   2 IFL from a loan above the cap with every lent slot filled: recalled to the cap before the entry, the entry, the fill.
 * Each keeps every unit's bytes (placement only), no two units share bytes, the body is on the card, nothing is held past the
 * cap after IFL, and the leave restores the victims. */
TEST(lever_ifl_the_idle_entry_settles_the_arena_loan_and_fills_so_the_cold_passes_fill_nothing) {
    using rad::IflAct;
    CHECK(!rad::ifl_on(0));
    CHECK(!rad::ifl_on(-1));
    CHECK(!rad::ifl_on(27));
    CHECK(!rad::ifl_on(59));     /* the stack + FPIE */
    CHECK(!rad::ifl_on(511));
    CHECK(rad::ifl_on(512));
    CHECK(rad::ifl_on(571));     /* 59 + IFL */
    CHECK(rad::ifl_on(1019));
    CHECK(rad::ifl_act(0, 0, 100) == IflAct::kGrow);
    CHECK(rad::ifl_act(40, 40, 100) == IflAct::kGrow);
    CHECK(rad::ifl_act(100, 100, 100) == IflAct::kNone);
    CHECK(rad::ifl_act(100, 30, 100) == IflAct::kNone);
    CHECK(rad::ifl_act(200, 150, 100) == IflAct::kShrink);
    CHECK(rad::ifl_act(100, 150, 100) == IflAct::kShrink);   /* units still held past the cap */
    CHECK(rad::ifl_act(0, 0, 0) == IflAct::kNone);
    CHECK(rad::ifl_act(50, 0, 0) == IflAct::kShrink);
    CHECK(rad::ifl_act(0, 0, -5) == IflAct::kNone);

    for (int mode = 0; mode < 3; ++mode) {
        PrbRig r;
        REQUIRE(r.plan.dynamic);
        CHECK_OK(r.build(true, true));
        REQUIRE(r.m.prb_keep());
        REQUIRE(r.m.flex_capacity() > 0);
        const int64_t cap = Loan::kAll / 2;
        const uint64_t fills0 = r.m.lent_stats().fills[Mover::kLendArena];
        int d = 0;
        if (mode == 2) {   /* the decode-level loan the follower's last frames left: every lent slot filled */
            CHECK_OK(r.m.set_loan(Mover::kLendArena, Loan::kAll));
            for (Deadline dl; (r.m.loan_held(Mover::kLendArena) == 0 || any_busy(r.h, r.plan)) && !dl.passed();)
                CHECK_OK(r.m.idle_tick(&r.h));
            CHECK(r.m.loan_held(Mover::kLendArena) > cap);
        }
        /* IFL's loan step, before the entry picks its victims */
        if (mode >= 1) {
            const IflAct a = rad::ifl_act(r.m.loan(Mover::kLendArena), r.m.loan_held(Mover::kLendArena), cap);
            CHECK(a == (mode == 1 ? IflAct::kGrow : IflAct::kShrink));
            if (a == IflAct::kShrink) CHECK_OK(r.m.reclaim(Mover::kLendArena, cap, &r.h));
            else CHECK_OK(r.m.set_loan(Mover::kLendArena, cap));
            CHECK_EQ(r.m.loan(Mover::kLendArena), cap);
            CHECK(r.m.loan_held(Mover::kLendArena) <= cap);
        }
        /* the entry: the body's pooled units in, as many of the coldest non-body residents out (by hand, as prb_enter picks) */
        std::vector<int32_t> in, out;
        for (int32_t u : r.units) {
            const MoveUnit& mu = r.plan.units[(size_t)u];
            if (r.h.busy(u)) continue;
            if (mu.layer < PrbRig::kB && r.m.prb_pooled(u)) in.push_back(u);
        }
        for (int32_t u : r.units) {
            const MoveUnit& mu = r.plan.units[(size_t)u];
            if (r.h.busy(u) || mu.layer < PrbRig::kB || !r.m.prb_resident(u)) continue;
            if (out.size() < in.size()) out.push_back(u);
        }
        REQUIRE(!in.empty());
        REQUIRE(out.size() == in.size());
        int64_t placed = 0, bytes = 0;
        CHECK_OK(r.m.prompt_swap(in, out, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)in.size());
        std::vector<int32_t> prb_in, prb_out;
        for (int32_t u : in) if (r.m.prb_resident(u)) prb_in.push_back(u);
        for (int32_t u : out) if (r.m.prb_pooled(u)) prb_out.push_back(u);
        CHECK_EQ(prb_in.size(), in.size());
        /* IFL's fill behind the entry's copies */
        uint64_t idle_fills = 0;
        if (mode >= 1) {
            const uint64_t f0 = r.m.lent_stats().fills[Mover::kLendArena];
            r.m.hold_turnover(true);
            CHECK_OK(r.m.idle_tick(&r.h));
            idle_fills = r.m.lent_stats().fills[Mover::kLendArena] - f0;
            if (mode == 1) CHECK(idle_fills > 0);   /* the grown slots (mode 2's below the cap were filled before) */
        }
        /* the cold's first pass, then (today) the loan regrown behind it, then the dispatch behind the next pass */
        r.work.run(r.compute);
        if (mode == 0) CHECK_OK(r.m.set_loan(Mover::kLendArena, cap));
        const uint64_t f1 = r.m.lent_stats().fills[Mover::kLendArena];
        CHECK_OK(r.m.begin_dispatch(d++, &r.h));
        r.work.run(r.compute);
        CHECK_OK(r.m.balance(&r.h, false));
        const uint64_t behind = r.m.lent_stats().fills[Mover::kLendArena] - f1;
        if (mode == 0) CHECK(behind > 0);          /* today: the regrow's fills behind a body pass */
        else CHECK_EQ(behind, (uint64_t)0);        /* IFL: none */
        for (Deadline dl; any_busy(r.h, r.plan) && !dl.passed();) CHECK_OK(r.m.idle_tick(&r.h));
        CHECK(!any_busy(r.h, r.plan));
        for (int32_t u : r.units)
            if (r.plan.units[(size_t)u].layer < PrbRig::kB) CHECK(r.h.tier(u) == Tier::VRAM);   /* the body on the card */
        CHECK(r.m.loan_held(Mover::kLendArena) <= cap);
        CHECK(r.m.lent_stats().fills[Mover::kLendArena] > fills0);   /* the lent slots hold units in every order */
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
        /* the leave: the victims still pooled back (lowest layer first), the body out */
        r.work.run(r.compute);
        std::vector<int32_t> back;
        for (int32_t u : prb_out) if (r.m.prb_pooled(u)) back.push_back(u);
        std::stable_sort(back.begin(), back.end(), [&](int32_t a, int32_t c) {
            return r.plan.units[(size_t)a].layer < r.plan.units[(size_t)c].layer;
        });
        CHECK_OK(r.m.prompt_swap(back, prb_in, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)back.size());
        for (int32_t u : back) CHECK(r.m.prb_resident(u));   /* the victims on the card again */
        for (int32_t u : prb_in) CHECK(r.m.prb_pooled(u));   /* the body on its host copies */
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
    }
}

/* Lever LIR (tp8 loop P153, PREFILL round 120): the LEADER's idle recall. The switch bit (pp_prb_x 262144, the leader's) and the
 * recall rule (prb_pie.h lir_on / lir_recalls); then on a PRB rig with an arena lender, the leader's PIE idle entry after decode (the
 * loan at the decode level, every lent slot filled from the hottest pooled units -- body units among them) in two orders:
 *   0 today: the entry with the loan still lent (the body's pooled units in, as many coldest non-body residents out), then the cold's
 *     first head's arena_step at the full plan recalls the loan to 0 -- body units that sat in lent slots go back to their host
 *     copies (the units PIE's adopt then tops up on that head: DRIFT mxD1 16k 772 units / 3.38 GiB);
 *   1 LIR: the loan recalled to 0 first, then the entry, then the same first head -- it recalls nothing and no body unit is pooled.
 * Both keep every unit's bytes (placement only), no two units share bytes; under LIR the whole body is on the card after the head's
 * recall, and the leave restores the victims. */
TEST(lever_lir_the_leaders_idle_entry_recalls_the_loan_first_so_the_first_head_pools_no_body_unit) {
    CHECK(!rad::lir_on(true, 0));
    CHECK(!rad::lir_on(true, -1));
    CHECK(!rad::lir_on(true, 6011));     /* the kept FLH form */
    CHECK(!rad::lir_on(true, 202619));   /* + HLE + RGH */
    CHECK(!rad::lir_on(true, 262143));
    CHECK(rad::lir_on(true, 262144));
    CHECK(rad::lir_on(true, 399227));    /* 6011 + RGH + LIR */
    CHECK(rad::lir_on(true, 524287));
    CHECK(!rad::lir_on(false, 399227));  /* a follower: its IFL (bit 512) settles its own loan */
    CHECK(!rad::lir_recalls(0, 0));
    CHECK(rad::lir_recalls(1, 0));
    CHECK(rad::lir_recalls(0, 1));       /* units still held in lent slots */
    CHECK(rad::lir_recalls(8 * MiB, 8 * MiB));

    for (int mode = 0; mode < 2; ++mode) {
        PrbRig r;
        REQUIRE(r.plan.dynamic);
        CHECK_OK(r.build(true, true));
        REQUIRE(r.m.prb_keep());
        REQUIRE(r.m.flex_capacity() > 0);
        /* the decode before the idle gap: the loan at the decode level, every lent slot filled (the leader ticks only after steps) */
        CHECK_OK(r.m.set_loan(Mover::kLendArena, Loan::kAll));
        for (Deadline dl; (r.m.loan_held(Mover::kLendArena) == 0 || any_busy(r.h, r.plan)) && !dl.passed();)
            CHECK_OK(r.m.idle_tick(&r.h));
        REQUIRE(r.m.loan_held(Mover::kLendArena) > 0);
        /* a unit in a lent slot is neither PRB-resident nor PRB-pooled (Mover::prb_resident skips flex slots): the entry neither
         * enters it nor counts it, and the first head's recall drops it */
        auto body_lent = [&]() {
            int n = 0;
            for (int32_t u : r.units)
                if (r.plan.units[(size_t)u].layer < PrbRig::kB && !r.m.prb_resident(u) && !r.m.prb_pooled(u)) ++n;
            return n;
        };
        const int body_lent_before = body_lent();
        /* LIR's recall, before the entry picks its victims */
        if (mode == 1) {
            REQUIRE(rad::lir_recalls(r.m.loan(Mover::kLendArena), r.m.loan_held(Mover::kLendArena)));
            CHECK_OK(r.m.reclaim(Mover::kLendArena, 0, &r.h));
            CHECK_EQ(r.m.loan(Mover::kLendArena), (int64_t)0);
            CHECK_EQ(r.m.loan_held(Mover::kLendArena), (int64_t)0);
            CHECK(!rad::lir_recalls(r.m.loan(Mover::kLendArena), r.m.loan_held(Mover::kLendArena)));
            CHECK(r.bytes_ok());
            CHECK(r.disjoint());
        }
        /* PIE's idle entry: the body's pooled units in, as many of the coldest-listed non-body residents out (as prb_enter picks) */
        std::vector<int32_t> in, out;
        for (int32_t u : r.units) {
            const MoveUnit& mu = r.plan.units[(size_t)u];
            if (r.h.busy(u)) continue;
            if (mu.layer < PrbRig::kB && r.m.prb_pooled(u)) in.push_back(u);
        }
        for (int32_t u : r.units) {
            const MoveUnit& mu = r.plan.units[(size_t)u];
            if (r.h.busy(u) || mu.layer < PrbRig::kB || !r.m.prb_resident(u)) continue;
            if (out.size() < in.size()) out.push_back(u);
        }
        REQUIRE(!in.empty());
        REQUIRE(out.size() == in.size());
        int64_t placed = 0, bytes = 0;
        CHECK_OK(r.m.prompt_swap(in, out, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)in.size());
        std::vector<int32_t> prb_in, prb_out;
        for (int32_t u : in) if (r.m.prb_resident(u)) prb_in.push_back(u);
        for (int32_t u : out) if (r.m.prb_pooled(u)) prb_out.push_back(u);
        CHECK_EQ(prb_in.size(), in.size());
        const int body_lent_entry = body_lent();
        if (mode == 1)
            for (int32_t u : r.units)
                if (r.plan.units[(size_t)u].layer < PrbRig::kB) CHECK(r.m.prb_resident(u));   /* LIR: the whole body in slab slots */
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
        /* the cold's first head at the full plan: Engine::arena_step's recall of the loan to 0 */
        r.work.run(r.compute);
        const bool head_recalls = r.m.loan(Mover::kLendArena) > 0 || r.m.loan_held(Mover::kLendArena) > 0;
        CHECK(head_recalls == (mode == 0));
        if (head_recalls) CHECK_OK(r.m.reclaim(Mover::kLendArena, 0, &r.h));
        for (Deadline dl; any_busy(r.h, r.plan) && !dl.passed();) CHECK_OK(r.m.idle_tick(&r.h));
        int body_pooled = 0;
        for (int32_t u : r.units)
            if (r.plan.units[(size_t)u].layer < PrbRig::kB && r.m.prb_pooled(u)) ++body_pooled;
        fprintf(stderr, "    LIR order %d: body units in lent slots before the entry %d, after it %d; pooled by the first head's recall %d\n",
                mode, body_lent_before, body_lent_entry, body_pooled);
        CHECK(body_lent_before > 0);          /* the decode-level fill had placed body units in lent slots */
        if (mode == 0) {
            CHECK_EQ(body_lent_entry, body_lent_before);   /* today: the entry cannot see them ... */
            CHECK_EQ(body_pooled, body_lent_entry);        /* ... and the first head's recall pools them for PIE's adopt to top up */
        } else {
            CHECK_EQ(body_lent_entry, 0);     /* LIR: recalled before the entry, which then brought them in to slab slots */
            CHECK_EQ(body_pooled, 0);         /* nothing for the first head to recall, nothing to top up */
        }
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        /* the leave: the victims still pooled back (lowest layer first), the entry's body out */
        r.work.run(r.compute);
        std::vector<int32_t> back;
        for (int32_t u : prb_out) if (r.m.prb_pooled(u)) back.push_back(u);
        std::stable_sort(back.begin(), back.end(), [&](int32_t a, int32_t c) {
            return r.plan.units[(size_t)a].layer < r.plan.units[(size_t)c].layer;
        });
        std::vector<int32_t> drop;
        for (int32_t u : prb_in) if (r.m.prb_resident(u)) drop.push_back(u);
        if (back.size() > drop.size()) back.resize(drop.size());
        if (drop.size() > back.size()) drop.resize(back.size());
        CHECK_OK(r.m.prompt_swap(back, drop, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)back.size());
        for (int32_t u : back) CHECK(r.m.prb_resident(u));
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
    }
}

TEST(lever_tfl_pick_takes_the_tail_by_layer_against_the_coldest_body_of_each_class) {
    using rad::TflCand;
    std::vector<TflCand> tail = {
        { 40, 0, 34, 0.0f }, { 41, 0, 32, 0.0f }, { 42, 1, 33, 0.0f }, { 43, 0, 32, 0.0f }, { 44, 2, 32, 0.0f }, { 45, 1, 39, 0.0f },
    };
    std::vector<TflCand> body = {
        { 1, 0, 3, 0.50f }, { 2, 0, 5, 0.10f }, { 3, 1, 0, 0.90f }, { 4, 0, 9, 0.20f }, { 5, 1, 2, 0.05f }, { 6, 1, 7, 0.30f },
    };
    std::vector<int32_t> in, out;
    rad::tfl_pick(tail, body, &in, &out);
    /* class 0: 3 tail (32: 41, 43; 34: 40) against 3 body (coldest 2, 4, 1); class 1: 2 tail (33: 42, 39: 45) against the two
     * coldest of 3 (5, 6); class 2: no body unit of its class -> 44 stays pooled */
    CHECK((in == std::vector<int32_t>{ 41, 43, 42, 40, 45 }));
    CHECK((out == std::vector<int32_t>{ 5, 2, 4, 6, 1 }));
    /* more tail than body: the lowest layers win */
    std::vector<int32_t> in2, out2;
    rad::tfl_pick(tail, { { 7, 0, 1, 0.4f } }, &in2, &out2);
    CHECK((in2 == std::vector<int32_t>{ 41 }));
    CHECK((out2 == std::vector<int32_t>{ 7 }));
    /* nothing pooled in the tail: no fill */
    std::vector<int32_t> in3, out3;
    rad::tfl_pick({}, body, &in3, &out3);
    CHECK(in3.empty());
    CHECK(out3.empty());
    /* the back: only the tail of the step PEL left at, never a draft pass, nothing without a fill out */
    CHECK(rad::tfl_back_at_tail(4042, 0, 4042));
    CHECK(!rad::tfl_back_at_tail(4042, 1, 4042));
    CHECK(!rad::tfl_back_at_tail(4042, 0, 4041));   /* another lane's tail first */
    CHECK(!rad::tfl_back_at_tail(-1, 0, 4042));
}

/* Lever TFL at the Mover level, as Engine::prb_leave (fill) and Engine::tfl_back drive it: the entry; PEL's leave with the fill
 * (one swap: the victims and the fill in by layer, the entry's body and the fill's body units out); every unit of the non-body
 * layers on the card if the body has the room; then the back restores the residency the prompt found -- ten times over with
 * the compute stream busy across every swap, bytes and disjointness checked at each step. */
static void tfl_fill_then_back(bool pss) {
    PrbRig r;
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build());
    REQUIRE(r.m.prb_keep());
    r.m.prb_own_stream(pss);   /* lever PSS (R116): the same swaps on PRB's own transfer stream */
    const std::vector<uint8_t> before = r.resident();
    int64_t res_before = 0;
    for (uint8_t v : before) res_before += v;
    for (int k = 0; k < 10; ++k) {
        /* 1. the entry: the body's pooled units in, the coldest-listed non-body residents out */
        std::vector<int32_t> body_pooled, other_res;
        for (int32_t u : r.units) {
            const MoveUnit& mu = r.plan.units[(size_t)u];
            if (mu.layer < PrbRig::kB && r.m.prb_pooled(u)) body_pooled.push_back(u);
            if (mu.layer >= PrbRig::kB && r.m.prb_resident(u)) other_res.push_back(u);
        }
        REQUIRE(!body_pooled.empty());
        REQUIRE(other_res.size() >= body_pooled.size());
        std::vector<int32_t> out1(other_res.begin(), other_res.begin() + (ptrdiff_t)body_pooled.size());
        int64_t placed = 0, bytes = 0;
        r.work.run(r.compute);
        CHECK_OK(r.m.prompt_swap(body_pooled, out1, &r.h, &placed, &bytes));
        std::vector<int32_t> prb_in, prb_out;
        for (int32_t u : body_pooled) if (r.m.prb_resident(u)) prb_in.push_back(u);
        for (int32_t u : out1) if (r.m.prb_pooled(u)) prb_out.push_back(u);
        CHECK_EQ(prb_in.size(), body_pooled.size());
        CHECK(r.bytes_ok());
        r.m.prb_settle();
        /* 2. PEL's leave with the fill (Engine::prb_leave's lists) */
        std::vector<char> mark(r.plan.units.size(), 0);
        for (int32_t u : prb_in) mark[(size_t)u] = 1;
        for (int32_t u : prb_out) mark[(size_t)u] = 1;
        std::vector<rad::TflCand> tail, body;
        for (int32_t u : r.units) {
            const MoveUnit& mu = r.plan.units[(size_t)u];
            if (mark[(size_t)u]) continue;
            if (mu.layer >= PrbRig::kB) {
                if (r.m.prb_pooled(u)) tail.push_back(rad::TflCand{ u, mu.slab_class, mu.layer, 0.0f });
            } else if (r.m.prb_resident(u)) {
                body.push_back(rad::TflCand{ u, mu.slab_class, mu.layer, r.h.heat(u) });
            }
        }
        REQUIRE(!tail.empty());
        REQUIRE(!body.empty());
        const size_t n_tail = tail.size(), n_body = body.size();
        std::vector<int32_t> fin, fout;
        rad::tfl_pick(tail, body, &fin, &fout);
        CHECK_EQ(fin.size(), std::min(n_tail, n_body));
        CHECK_EQ(fout.size(), fin.size());
        std::vector<int32_t> back = prb_out, drop = prb_in;
        back.insert(back.end(), fin.begin(), fin.end());
        drop.insert(drop.end(), fout.begin(), fout.end());
        std::stable_sort(back.begin(), back.end(), [&](int32_t a, int32_t c) {
            return r.plan.units[(size_t)a].layer < r.plan.units[(size_t)c].layer;
        });
        r.work.run(r.compute);   /* the last head's kernels in flight */
        CHECK_OK(r.m.prompt_swap(back, drop, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)back.size());
        CHECK_EQ(bytes, (int64_t)back.size() * (int64_t)MiB);
        std::vector<int32_t> tfl_in, tfl_out;
        for (int32_t u : fin) if (r.m.prb_resident(u)) tfl_in.push_back(u);
        for (int32_t u : fout) if (r.m.prb_pooled(u)) tfl_out.push_back(u);
        CHECK_EQ(tfl_in.size(), fin.size());
        CHECK_EQ(tfl_out.size(), fout.size());
        for (int32_t u : prb_out) CHECK(r.m.prb_resident(u));   /* the victims are back */
        for (int32_t u : prb_in) CHECK(r.m.prb_pooled(u));      /* the entry's body is out */
        int64_t res_now = 0, tail_pooled = 0;
        for (int32_t u : r.units) {
            res_now += r.h.tier(u) == Tier::VRAM ? 1 : 0;
            if (r.plan.units[(size_t)u].layer >= PrbRig::kB && r.h.tier(u) != Tier::VRAM) ++tail_pooled;
        }
        CHECK_EQ(res_now, res_before);   /* a swap: the slab holds as many units as before */
        if (n_body >= n_tail) CHECK_EQ(tail_pooled, (int64_t)0);   /* the room covered the whole tail */
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
        /* 3. the back behind the last tail: the fill's body units in (by layer), the fill out */
        r.work.run(r.compute);   /* the last tail's kernels in flight */
        std::vector<int32_t> in3 = tfl_out;
        std::stable_sort(in3.begin(), in3.end(), [&](int32_t a, int32_t c) {
            return r.plan.units[(size_t)a].layer < r.plan.units[(size_t)c].layer;
        });
        CHECK_OK(r.m.prompt_swap(in3, tfl_in, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)in3.size());
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
        CHECK(r.resident() == before);   /* the residency the prompt found */
    }
    if (pss) CHECK(r.m.prb_swap_stream() != nullptr);
}
TEST(lever_tfl_fill_at_the_leave_then_back_behind_the_tail_restores_the_residency) { tfl_fill_then_back(false); }
/* Lever PSS (R116): the same ten rounds with every swap on PRB's own transfer stream */
TEST(lever_pss_tfl_fill_at_the_leave_then_back_restores_the_residency_on_its_own_stream) { tfl_fill_then_back(true); }

/* Lever PWD (PREFILL TEAM 1126 build round 2): every weight of a unit prompt_swap moved names its layer's ONE
 * event, which the residency calls pass-stable (stable_serial nonzero); a second swap records again and the serial moves (so the
 * run phase's wait memo empties); an ordinary weight's event and a settled slot are not stable; prb_settle settles them. */
TEST(lever_pwd_prompt_swap_events_are_pass_stable_and_the_serial_moves) {
    PrbRig r;
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build());
    REQUIRE(r.m.prb_keep());
    std::vector<int32_t> body_pooled, other_res;
    for (int32_t u : r.units) {
        const MoveUnit& mu = r.plan.units[(size_t)u];
        if (mu.layer < PrbRig::kB && r.m.prb_pooled(u)) body_pooled.push_back(u);
        if (mu.layer >= PrbRig::kB && r.m.prb_resident(u)) other_res.push_back(u);
    }
    REQUIRE(!body_pooled.empty());
    REQUIRE(other_res.size() >= body_pooled.size());
    rad::ResidencyTable* res = r.m.residency();
    REQUIRE(res != nullptr);
    std::vector<int32_t> out(other_res.begin(), other_res.begin() + (ptrdiff_t)body_pooled.size());
    int64_t placed = 0, bytes = 0;
    r.work.run(r.compute);
    CHECK_OK(r.m.prompt_swap(body_pooled, out, &r.h, &placed, &bytes));
    uint64_t s1 = 0;
    std::map<int32_t, RadEvent> layer_ev;   /* one event a layer */
    for (int32_t u : body_pooled) {
        const MoveUnit& mu = r.plan.units[(size_t)u];
        for (rad_weight w : mu.weights) {
            const rad::WeightSlot* sl = res->lookup(w);
            REQUIRE(sl != nullptr);
            CHECK(sl->ready != nullptr);
            const uint64_t ss = res->stable_serial(sl->ready);
            CHECK(ss != 0);
            if (!s1) s1 = ss;
            CHECK_EQ(ss, s1);
            auto it = layer_ev.find(mu.layer);
            if (it == layer_ev.end()) layer_ev[mu.layer] = sl->ready;
            else CHECK(it->second == sl->ready);
        }
    }
    for (int32_t u : out)   /* dropped to their host copies: no event */
        for (rad_weight w : r.plan.units[(size_t)u].weights) CHECK(res->lookup(w)->ready == nullptr);
    CHECK(res->stable_serial(nullptr) == 0);
    /* landed and settled: prb_settle settles a layer once its event passed (the copies run on the mover's stream; poll) */
    auto all_settled = [&]() {
        for (int32_t u : body_pooled)
            for (rad_weight w : r.plan.units[(size_t)u].weights)
                if (res->lookup(w)->ready != nullptr) return false;
        return true;
    };
    for (int t = 0; t < 2000 && !all_settled(); ++t) {
        r.m.prb_settle();
        if (!all_settled()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(all_settled());
    /* the swap back records again: the serial moves past every value the first swap's events had */
    r.work.run(r.compute);
    CHECK_OK(r.m.prompt_swap(out, body_pooled, &r.h, &placed, &bytes));
    uint64_t s2 = 0;
    for (int32_t u : out)
        for (rad_weight w : r.plan.units[(size_t)u].weights) {
            const rad::WeightSlot* sl = res->lookup(w);
            CHECK(sl->ready != nullptr);
            s2 = std::max<uint64_t>(s2, res->stable_serial(sl->ready));
        }
    CHECK(s2 > s1);
    r.m.prb_settle();
    CHECK(r.bytes_ok());
    CHECK(r.disjoint());
}
/* prefill15 T2 (RADIANCE_PP_PRB_WINDOW, core/place/prb_window.h): with Mover::prb_window_on(true) a swap that copies hands over ONE window
 * -- the compute-stream mark at its gate, the transfer-stream marks after the gate / each layer list / the last list, the layers in
 * the swap's order with the residency's own layer events -- and the same swap with it off (a second rig, the same plan) places the
 * same units on the card (tiers, residency, the swap's counts and bytes; each rig's units read their own bytes) and hands over none; the marks land in order on the card clock (gate <= c0 <= each layer's done <= c1); the line's
 * text from given ms; the switch's values. */
TEST(prefill15_t2_window_marks_each_copied_layer_and_changes_no_placement) {
    PrbRig a, c;   /* a: window off, c: on -- the same plan */
    REQUIRE(a.plan.dynamic);
    CHECK_OK(a.build());
    CHECK_OK(c.build());
    REQUIRE(a.m.prb_keep() && c.m.prb_keep());
    c.m.prb_window_on(true);
    auto lists = [](PrbRig& r, std::vector<int32_t>* in, std::vector<int32_t>* out) {
        std::vector<int32_t> other;
        for (int32_t u : r.units) {
            const MoveUnit& mu = r.plan.units[(size_t)u];
            if (mu.layer < PrbRig::kB && r.m.prb_pooled(u)) in->push_back(u);
            if (mu.layer >= PrbRig::kB && r.m.prb_resident(u)) other.push_back(u);
        }
        out->assign(other.begin(), other.begin() + (ptrdiff_t)std::min(other.size(), in->size()));
    };
    std::vector<int32_t> ia, oa, ic, oc;
    lists(a, &ia, &oa);
    lists(c, &ic, &oc);
    REQUIRE(!ia.empty());
    CHECK(ia == ic);
    CHECK(oa == oc);
    for (int k = 0; k < 3; ++k) {
        int64_t pa = 0, ba = 0, pc = 0, bc = 0;
        a.work.run(a.compute);
        c.work.run(c.compute);
        CHECK_OK(a.m.prompt_swap(k % 2 ? oa : ia, k % 2 ? ia : oa, &a.h, &pa, &ba));
        CHECK_OK(c.m.prompt_swap(k % 2 ? oc : ic, k % 2 ? ic : oc, &c.h, &pc, &bc));
        CHECK_EQ(pa, pc);
        CHECK_EQ(ba, bc);
        PrbWin wa, wc;
        CHECK(!a.m.prb_window_take(&wa));   /* off: none */
        REQUIRE(c.m.prb_window_take(&wc));
        PrbWin again;
        CHECK(!c.m.prb_window_take(&again));   /* once */
        CHECK(a.bytes_ok());   /* every unit reads its own bytes where it is published */
        CHECK(c.bytes_ok());
        CHECK(a.disjoint());
        CHECK(c.disjoint());
        for (int32_t u : a.units) CHECK(a.h.tier(u) == c.h.tier(u));
        for (int32_t u : a.units) CHECK(a.m.prb_resident(u) == c.m.prb_resident(u));
        CHECK(a.resident() == c.resident());
        /* the window: the swap's bytes, one layer entry a copied layer in order, each the residency's event of that layer */
        CHECK_EQ(wc.units, pc);
        CHECK_EQ(wc.bytes, bc);
        REQUIRE(wc.g && wc.c0 && wc.c1);
        std::set<int32_t> layers;
        for (int32_t u : (k % 2 ? oc : ic)) layers.insert(c.plan.units[(size_t)u].layer);
        CHECK_EQ(wc.layers.size(), layers.size());
        int32_t prev = INT32_MIN;
        rad::ResidencyTable* res = c.m.residency();
        for (const PrbWinLayer& l : wc.layers) {
            CHECK(l.layer > prev);
            prev = l.layer;
            CHECK(l.done != nullptr);
            bool named = false;
            for (int32_t u : (k % 2 ? oc : ic))
                if (c.plan.units[(size_t)u].layer == l.layer) {
                    const rad::WeightSlot* sl = res->lookup(c.plan.units[(size_t)u].weights.front());
                    named = named || (sl && sl->ready == l.res_ev);
                }
            CHECK(named);
        }
        /* landed: in order on the card clock */
        rad_stream_sync(c.compute);
        rad_stream_sync(c.m.transfer_stream());
        float t0 = -1, t1 = -1;
        CHECK_EQ(rad_event_query(wc.c1), 1);
        CHECK_EQ(rad_event_elapsed_ms(wc.g, wc.c0, &t0), 0);
        CHECK_EQ(rad_event_elapsed_ms(wc.g, wc.c1, &t1), 0);
        CHECK(t1 >= t0);
        float last = t0;
        for (const PrbWinLayer& l : wc.layers) {
            float t = -1;
            CHECK_EQ(rad_event_elapsed_ms(wc.g, l.done, &t), 0);
            CHECK(t >= last - 0.001f);
            CHECK(t <= t1 + 0.001f);
            last = t;
        }
        for (RadEvent e : { wc.g, wc.c0, wc.c1 }) rad_event_destroy(e);
        for (const PrbWinLayer& l : wc.layers) rad_event_destroy(l.done);
        a.m.prb_settle();
        c.m.prb_settle();
    }
    /* the line from given ms */
    PrbWin w;
    w.what = "enter";
    w.step = 7;
    w.units = 3;
    w.bytes = 3ll << 30;
    w.layers = { PrbWinLayer{ 0, nullptr, nullptr }, PrbWinLayer{ 1, nullptr, nullptr } };
    PrbWinPass p;
    p.step = 7;
    p.n_tok = 2048;
    p.pos0 = 0;
    PrbWinPass p2;
    p2.step = 8;
    p2.n_tok = 2048;
    p2.pos0 = 2048;
    w.passes = { p, p2 };
    PrbWinMs m;
    m.c0 = 0.5f;
    m.c1 = 100.5f;
    m.done = { 50.0f, 100.0f };
    PrbWinMs::Pass q;
    q.b = 0.0f;
    q.e = 130.0f;
    q.waits = { { 0, { 10.0f, 40.0f } }, { 1, { 60.0f, 40.0f } } };
    PrbWinMs::Pass q2;
    q2.b = 130.0f;
    q2.e = 160.0f;
    m.passes = { q, q2 };
    const std::string t = prb_win_text(2, w, m);
    CHECK(t.find("PRB window (RADIANCE_PP_PRB_WINDOW, prefill15 T2): rank 2 enter at step 7: 3.000 GiB, 3 units, 2 layers; card ms from the "
                 "swap's compute mark: copies +0.5 .. +100.5 (100.0 ms, 32.2 GB/s); layer copies done: 0 +50.0, 1 +100.0; passes: "
                 "[step 7, 2048 rows @0 +0.0 .. +130.0 (130.0 ms); waited 80.0 ms on 2 layer copies: 0 +10.0 40.0, 1 +60.0 40.0], "
                 "[step 8, 2048 rows @2048 +130.0 .. +160.0 (30.0 ms); waited 0.0 ms on 0 layer copies]") != std::string::npos);
    bool bad = false;
    CHECK_EQ(prb_window_passes(nullptr, &bad), 0);
    CHECK_EQ(prb_window_passes("0", &bad), 0);
    CHECK(!bad);
    CHECK_EQ(prb_window_passes("1", &bad), 24);
    CHECK_EQ(prb_window_passes("on", &bad), 24);
    CHECK_EQ(prb_window_passes("40", &bad), 40);
    CHECK(!bad);
    CHECK_EQ(prb_window_passes("257", &bad), 0);
    CHECK(bad);
    CHECK_EQ(prb_window_passes("x", &bad), 0);
    CHECK(bad);
}

TEST(lever_prb_without_trunk_keep_refuses_and_moves_nothing) {
    PrbRig r;
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build(false));
    CHECK(!r.m.prb_keep());
    const std::vector<uint8_t> before = r.resident();
    int64_t placed = -1, bytes = -1;
    CHECK(r.m.prompt_swap({0}, {1}, &r.h, &placed, &bytes) == RAD_E_STATE);
    CHECK_EQ(placed, (int64_t)0);
    CHECK(r.resident() == before);
    CHECK(r.bytes_ok());
}

TEST(the_drafters_slab_is_lent_to_the_trunk_and_taken_back_by_address) {
    DraftLendRig r;
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build());
    REQUIRE(r.m.draft_lend_ready());
    CHECK_EQ(r.m.draft_units(), (int64_t)DraftLendRig::kD);
    CHECK_EQ(r.m.draft_resident(), (int64_t)DraftLendRig::kD);
    CHECK(r.m.draft_keep_bytes() >= (int64_t)DraftLendRig::kD * 2 * MiB);
    CHECK(r.m.draft_slab_bytes() >= (int64_t)DraftLendRig::kD * 2 * MiB);
    for (int32_t u : r.drafter) CHECK(r.in_slab(u));
    CHECK(r.bytes_ok());
    const int32_t planned = resident_count(r.h, r.plan);

    /* Not asked: nothing moves, nothing of the trunk enters the drafter's slab. */
    for (int t = 0; t < 6; ++t) CHECK_OK(r.dispatch());
    CHECK_EQ(r.m.draft_lend_state(), (int)Mover::kDlResident);
    CHECK_EQ(r.m.draft_lend_changes(), (uint64_t)0);
    CHECK_EQ(r.m.loan(Mover::kLendDraft), (int64_t)0);
    for (int32_t u : r.trunk) CHECK(!r.in_slab(u));
    CHECK_EQ(r.m.stats().promotions, (uint64_t)0);

    for (int cycle = 0; cycle < 2; ++cycle) {
        /* Lend: the drafter at its host copies, the trunk's pooled units in its slab. */
        r.m.set_draft_lend(true);
        CHECK_OK(r.drive(Mover::kDlLent));
        CHECK_EQ(r.m.draft_lend_state(), (int)Mover::kDlLent);
        CHECK_EQ(r.m.draft_lends(), (uint64_t)(cycle + 1));
        CHECK_EQ(r.m.draft_resident(), (int64_t)0);
        for (int32_t u : r.drafter) {
            CHECK(!r.in_slab(u));
            CHECK(r.h.tier(u) == Tier::HostPinned);
            CHECK(r.h.busy(u));                       /* parked: heat leaves it alone */
        }
        int32_t lent = 0;
        for (int32_t u : r.trunk) lent += r.in_slab(u);
        CHECK(lent > 0);
        CHECK_EQ((int64_t)lent, r.m.draft_lent_units());
        CHECK(resident_count(r.h, r.plan) - planned == lent - DraftLendRig::kD);
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        CHECK(r.m.loan_held(Mover::kLendDraft) > 0);

        /* Recall: the trunk out, the drafter back in its slab, every byte the same. */
        r.m.set_draft_lend(false);
        CHECK_OK(r.drive(Mover::kDlResident));
        CHECK_EQ(r.m.draft_reclaims(), (uint64_t)(cycle + 1));
        CHECK_EQ(r.m.draft_resident(), (int64_t)DraftLendRig::kD);
        CHECK_EQ(r.m.draft_lent_units(), (int64_t)0);
        CHECK_EQ(r.m.loan_held(Mover::kLendDraft), (int64_t)0);
        for (int32_t u : r.drafter) {
            CHECK(r.in_slab(u));
            CHECK(r.h.tier(u) == Tier::VRAM);
        }
        for (int32_t u : r.trunk) CHECK(!r.in_slab(u));
        CHECK_EQ(resident_count(r.h, r.plan), planned);
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
    }
    /* Neither transition copied a drafter unit out: leaving is a change of address. */
    CHECK_EQ(r.m.stats().d2h_bytes, (uint64_t)0);
}

/* Lever Z0-W: the drafter's query-pass weights (here its block's q_b and attn_output_b, and the walk's markov_w1)
 * are lent to the trunk and recalled with their own bytes back; the context pass's (the block's attn_kv,
 * dspark.fc) and the trunk's static weights are never touched; a lend turned around twice ends where it began. */
TEST(the_drafters_query_pass_weights_are_lent_and_come_back_byte_for_byte) {
    DraftLendRig r(DraftLendRig::kL, 34, true);
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build());
    REQUIRE(r.statics.size() >= 3);
    CHECK(r.statics_ok());
    const int32_t first = r.m.draft_first_layer();
    CHECK_EQ(first, (int32_t)DraftLendRig::kL);
    std::vector<std::string> asked;
    CHECK_OK(r.m.draft_w_setup([&](const std::string& n, int32_t layer) {
        asked.push_back(n);
        const bool drafter = n.rfind("dspark.", 0) == 0 || (first >= 0 && layer >= first);
        return drafter && n != "dspark.fc.weight" && n.find(".attn_kv.") == std::string::npos;
    }));
    REQUIRE(r.m.draft_w_ready());
    CHECK(std::find(asked.begin(), asked.end(), "blk.0.attn_q_b.weight") != asked.end());   /* asked, not lent */
    CHECK(r.m.draft_w_bytes() >= 4 * MiB);     /* q_b + attn_output_b or markov_w1, each a stretch at least */
    CHECK(r.m.draft_w_kept_bytes() >= 3 * MiB);  /* blk.0's q_b, attn_kv, dspark.fc */
    CHECK_EQ(r.m.draft_w_setup([](const std::string&, int32_t) { return true; }), RAD_E_STATE);   /* carved once */
    CHECK(!r.m.draft_w_lent());
    CHECK_OK(r.m.draft_w_reclaim(&r.h));        /* nothing lent: nothing to do */
    CHECK_EQ(r.m.draft_w_reclaims(), (uint64_t)0);
    const int32_t planned = resident_count(r.h, r.plan);
    for (int cycle = 0; cycle < 2; ++cycle) {
        CHECK_OK(r.m.draft_w_lend());
        CHECK(r.m.draft_w_lent());
        CHECK(r.m.loan(Mover::kLendDraftW) > 0);
        for (Deadline dl; (r.m.draft_w_lent_units() == 0 || any_busy(r.h, r.plan)) && !dl.passed();) CHECK_OK(r.dispatch());
        CHECK(r.m.draft_w_lent_units() > 0);
        CHECK(r.trunk_in_statics());
        CHECK(resident_count(r.h, r.plan) > planned);
        CHECK(r.bytes_ok());                   /* every routed unit reads its own bytes where it is published */
        CHECK(r.disjoint());
        CHECK_OK(r.m.draft_w_reclaim(&r.h));
        CHECK(!r.m.draft_w_lent());
        CHECK_EQ(r.m.draft_w_reclaims(), (uint64_t)(cycle + 1));
        CHECK_EQ(r.m.draft_w_lent_units(), (int64_t)0);
        CHECK_EQ(r.m.loan_held(Mover::kLendDraftW), (int64_t)0);
        CHECK(!r.trunk_in_statics());
        CHECK(r.statics_ok());                 /* the lent weights' own bytes back, the kept ones never touched */
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
    }
    CHECK_EQ(r.m.draft_w_lends(), (uint64_t)2);
}

/* Lever CBL (tp8 loop P172, PREFILL round 128): the band layers' static weights on their OWN lender (kLendBandW) -- here layer kL's
 * q_b / attn_kv / attn_output_b stand for the leader's band layer: lent to the trunk, recalled with their own bytes back (the
 * recall's copies issued, then waited for), the others never touched; beside it Z0-W's lender over dspark.* keeps its own state
 * (lend / recall of one leaves the other's loan and units as they are); the setup is once; nothing lent = nothing to do. */
TEST(lever_cbl_the_band_layers_static_weights_are_lent_on_their_own_lender_and_come_back_byte_for_byte) {
    CHECK_EQ((int)Mover::kLendBandW, 5);
    CHECK_EQ((int)Mover::kLenders, 6);
    CHECK_EQ(LentStats::kN, 6);
    DraftLendRig r(DraftLendRig::kL, 34, true);
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build());
    REQUIRE(r.statics.size() >= 3);
    CHECK(r.statics_ok());
    const int32_t band = DraftLendRig::kL;
    CHECK(!r.m.band_w_ready());
    CHECK_OK(r.m.band_w_lend());                 /* not set up: nothing */
    CHECK(!r.m.band_w_lent());
    CHECK_EQ(r.m.loan_ceiling(Mover::kLendBandW), (int64_t)0);
    CHECK_OK(r.m.band_w_setup([&](const std::string& n, int32_t layer) {
        return layer == band && n.rfind("blk.", 0) == 0 && n.find("_exps") == std::string::npos;
    }));
    REQUIRE(r.m.band_w_ready());
    CHECK(r.m.band_w_bytes() >= 6 * MiB);        /* q_b 3 + attn_kv 1 + attn_output_b 2, one stretch or more */
    CHECK(r.m.band_w_slots() > 0);
    CHECK_EQ(r.m.band_w_setup([](const std::string&, int32_t) { return true; }), RAD_E_STATE);   /* carved once */
    CHECK_OK(r.m.band_w_reclaim(&r.h));          /* nothing lent: nothing to do */
    CHECK_EQ(r.m.band_w_reclaims(), (uint64_t)0);
    /* Z0-W beside it, over the model-level drafter weights only */
    CHECK_OK(r.m.draft_w_setup([](const std::string& n, int32_t) { return n == "dspark.markov_w1.weight"; }));
    const bool dw = r.m.draft_w_ready();
    const int32_t planned = resident_count(r.h, r.plan);
    for (int cycle = 0; cycle < 2; ++cycle) {
        CHECK_OK(r.m.band_w_lend());
        CHECK(r.m.band_w_lent());
        CHECK(r.m.loan(Mover::kLendBandW) > 0);
        CHECK_EQ(r.m.loan(Mover::kLendDraftW), (int64_t)0);   /* the other lender untouched */
        for (Deadline dl; (r.m.band_w_lent_units() == 0 || any_busy(r.h, r.plan)) && !dl.passed();) CHECK_OK(r.dispatch());
        CHECK(r.m.band_w_lent_units() > 0);
        CHECK_EQ(r.m.draft_w_lent_units(), (int64_t)0);
        CHECK(r.trunk_in_statics());
        CHECK(resident_count(r.h, r.plan) > planned);
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        if (dw) {   /* Z0-W lent and recalled while the band's lend stands: the band's units stay */
            const int64_t held = r.m.band_w_lent_units();
            CHECK_OK(r.m.draft_w_lend());
            for (Deadline dl; any_busy(r.h, r.plan) && !dl.passed();) CHECK_OK(r.dispatch());
            CHECK_OK(r.m.draft_w_reclaim(&r.h));
            CHECK_EQ(r.m.band_w_lent_units(), held);
            CHECK(r.m.band_w_lent());
            CHECK(r.bytes_ok());
            CHECK(r.disjoint());
        }
        CHECK_OK(r.m.band_w_reclaim_issue(&r.h));
        CHECK(!r.m.band_w_lent());
        CHECK_OK(r.m.band_w_lend());             /* while the copies back may still run: refused (no lend) */
        CHECK(!r.m.band_w_lent());
        CHECK_OK(r.m.band_w_reclaim_wait());
        CHECK_EQ(r.m.band_w_reclaims(), (uint64_t)(cycle + 1));
        CHECK_EQ(r.m.band_w_lent_units(), (int64_t)0);
        CHECK_EQ(r.m.loan_held(Mover::kLendBandW), (int64_t)0);
        CHECK(!r.trunk_in_statics());
        CHECK(r.statics_ok());                   /* the lent weights' own bytes back, the kept ones never touched */
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
    }
    CHECK_EQ(r.m.band_w_lends(), (uint64_t)2);
}

/* Without the setup the fourth lender is not there: draft_w_lend / draft_w_reclaim do nothing. */
TEST(an_undeclared_weight_lend_is_todays_mover) {
    DraftLendRig r(DraftLendRig::kL, 34, true);
    CHECK_OK(r.build());
    CHECK(!r.m.draft_w_ready());
    CHECK_OK(r.m.draft_w_lend());
    CHECK(!r.m.draft_w_lent());
    CHECK_EQ(r.m.loan_ceiling(Mover::kLendDraftW), (int64_t)0);
    for (int t = 0; t < 6; ++t) CHECK_OK(r.dispatch());
    CHECK(!r.trunk_in_statics());
    CHECK(r.statics_ok());
}

/* A recall that comes while the drafter is still parking (drops in quarantine, nothing lent yet), and a
 * lend that comes while it is still loading back: each turns around from where it is, and nothing of the
 * trunk ever lands in a slot the drafter's quarantine still holds. */
TEST(a_lend_turned_around_half_way_leaves_no_slot_shared) {
    DraftLendRig r;
    REQUIRE(r.plan.dynamic);
    CHECK_OK(r.build());
    REQUIRE(r.m.draft_lend_ready());
    r.m.set_draft_lend(true);
    CHECK_OK(r.dispatch());
    CHECK_EQ(r.m.draft_lend_state(), (int)Mover::kDlParking);
    CHECK_EQ(r.m.loan(Mover::kLendDraft), (int64_t)0);   /* the drops are in quarantine */
    r.m.set_draft_lend(false);
    CHECK_OK(r.drive(Mover::kDlResident));
    for (int32_t u : r.drafter) CHECK(r.in_slab(u));
    for (int32_t u : r.trunk) CHECK(!r.in_slab(u));
    CHECK(r.bytes_ok());
    CHECK(r.disjoint());

    /* Lent, recalled, and lent again before the drafter is home. */
    r.m.set_draft_lend(true);
    CHECK_OK(r.drive(Mover::kDlLent));
    r.m.set_draft_lend(false);
    for (Deadline dl; r.m.draft_lend_state() != Mover::kDlLoading && !dl.passed();) CHECK_OK(r.dispatch());
    REQUIRE(r.m.draft_lend_state() == Mover::kDlLoading);
    r.m.set_draft_lend(true);
    for (int t = 0; t < 3; ++t) {
        CHECK_OK(r.dispatch());
        CHECK(r.disjoint());
    }
    CHECK_OK(r.drive(Mover::kDlLent));
    CHECK(r.bytes_ok());
    CHECK(r.disjoint());
    /* Recalled and wanted again while the trunk's drops are still in quarantine: the drafter's slots were
     * never covered, so the slab is lent again at once. */
    r.m.set_draft_lend(false);
    CHECK_OK(r.dispatch());
    CHECK_EQ(r.m.draft_lend_state(), (int)Mover::kDlUnlending);
    CHECK_EQ(r.m.loan(Mover::kLendDraft), (int64_t)0);
    r.m.set_draft_lend(true);
    CHECK_OK(r.dispatch());
    CHECK_EQ(r.m.draft_lend_state(), (int)Mover::kDlLent);
    CHECK(r.disjoint());
    for (int32_t u : r.drafter) CHECK(!r.in_slab(u));
    CHECK_OK(r.drive(Mover::kDlLent));
    CHECK(r.bytes_ok());
    CHECK(r.disjoint());
    r.m.set_draft_lend(false);
    CHECK_OK(r.drive(Mover::kDlResident));
    CHECK(r.bytes_ok());
    CHECK(r.disjoint());
    CHECK_EQ(r.m.draft_resident(), (int64_t)DraftLendRig::kD);
}

/* Undeclared (draft_keep_from -1, RADIANCE_DRAFT_LEND unset), the mover is today's: no host copies, nothing
 * set up, nothing moved however often the lend is asked for. Declared and never asked, the placement is
 * the undeclared one's. */
TEST(an_undeclared_drafter_lend_is_todays_mover) {
    DraftLendRig u(-1);
    CHECK_OK(u.build());
    CHECK(!u.m.draft_lend_ready());
    CHECK_EQ(u.m.draft_units(), (int64_t)0);
    CHECK_EQ(u.m.draft_keep_bytes(), (int64_t)0);
    std::vector<char*> home;
    for (int32_t x = 0; x < (int32_t)u.plan.units.size(); ++x) home.push_back(u.addr(x));
    u.m.set_draft_lend(true);
    for (int t = 0; t < 8; ++t) CHECK_OK(u.dispatch());
    CHECK_EQ(u.m.draft_lend_state(), (int)Mover::kDlResident);
    CHECK_EQ(u.m.stats().promotions, (uint64_t)0);
    CHECK_EQ(u.m.stats().demotions, (uint64_t)0);
    for (int32_t x = 0; x < (int32_t)u.plan.units.size(); ++x) CHECK(u.addr(x) == home[(size_t)x]);

    DraftLendRig k;
    CHECK_OK(k.build());
    REQUIRE(k.m.draft_lend_ready());
    for (int t = 0; t < 8; ++t) CHECK_OK(k.dispatch());
    for (int32_t x = 0; x < (int32_t)k.plan.units.size(); ++x)
        CHECK(k.h.tier(x) == u.h.tier(x));
    CHECK_EQ(k.m.stats().promotions, (uint64_t)0);
    CHECK_EQ(k.m.stats().demotions, (uint64_t)0);
    CHECK_EQ(k.m.flex_offered_bytes(), (int64_t)0);
    CHECK(k.bytes_ok());
}

/* An idle server still fills what it is lent, via its own tick, so a loan made while idle is not
 * left empty until the next request pays for filling it. */
TEST(an_idle_mover_fills_what_it_is_lent) {
    LoanRig r;
    CHECK_OK(r.build());
    CHECK_OK(r.m.set_loan(Mover::kLendKV, Loan::kAll));
    for (Deadline dl; (r.m.flex_used_bytes() == 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        CHECK_OK(r.m.idle_tick(&r.h));
    CHECK(resident_count(r.h, r.hf.plan) > r.planned);
    CHECK(!any_busy(r.h, r.hf.plan));
}

/* Two lenders move independently. The arena reclaims its memory for every prefill while the KV
 * cache keeps lending, so recalling one must leave the other's slots exactly as they were. */
TEST(a_second_lender_is_recalled_without_touching_the_first) {
    LoanRig r;
    CHECK_OK(r.build());
    Loan arena;
    /* The arena lends in bytes: one unit is one byte. */
    for (LoanStrip& st : arena.strips) { st.unit_bytes = 1; st.unit_tokens = 1; }
    CHECK_OK(r.m.lend_from(Mover::kLendArena, arena.strips));
    CHECK_EQ(r.m.lend_from(Mover::kLendArena, arena.strips), RAD_E_STATE);
    CHECK_EQ(r.m.loan_ceiling(Mover::kLendArena) > 0, true);

    /* Only part of the cache is lent, so the pooled units overflow its slots and the fill (lowest
     * slot first, the cache's segment before the arena's) reaches both. */
    const int64_t kv_part = Loan::kAll / 3;
    CHECK_OK(r.m.set_loan(Mover::kLendKV, kv_part));
    CHECK_OK(r.m.set_loan(Mover::kLendArena, r.m.loan_ceiling(Mover::kLendArena)));
    for (Deadline dl; (r.m.flex_used_bytes() == 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        CHECK_OK(r.dispatch());
    int32_t in_kv = 0, in_arena = 0;
    for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u) {
        in_kv += r.loan.inside(r.addr(u));
        in_arena += arena.inside(r.addr(u));
    }
    CHECK(in_kv > 0);
    CHECK(in_arena > 0);
    const int64_t kv_held = r.m.loan_held(Mover::kLendKV);

    CHECK_OK(r.m.reclaim(Mover::kLendArena, 0, &r.h));
    CHECK_EQ(r.m.loan_held(Mover::kLendArena), (int64_t)0);
    CHECK_EQ(r.m.loan_held(Mover::kLendKV), kv_held);
    int32_t kv_after = 0;
    for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u) {
        CHECK(!arena.inside(r.addr(u)));
        kv_after += r.loan.inside(r.addr(u));
    }
    CHECK_EQ(kv_after, in_kv);
    CHECK_EQ(r.m.loan(Mover::kLendKV), kv_part);

    /* Re-lent: the arena's slots fill again while the cache's stay put. */
    CHECK_OK(r.m.set_loan(Mover::kLendArena, r.m.loan_ceiling(Mover::kLendArena)));
    for (Deadline dl; !dl.passed();) {
        CHECK_OK(r.dispatch());
        int32_t n = 0;
        for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u) n += arena.inside(r.addr(u));
        if (n > 0 && !any_busy(r.h, r.hf.plan)) break;
    }
    int32_t again = 0;
    for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u) again += arena.inside(r.addr(u));
    CHECK(again > 0);
}

TEST(slot_pool_segments_have_their_own_targets) {
    SlotPool s;
    s.init(2, 1);
    s.add_free(0);
    s.add_free(1);
    const int a = s.add_segment(3);
    const int b = s.add_segment(3);
    CHECK_EQ(s.seg_lo(a), 2);
    CHECK_EQ(s.seg_lo(b), 5);
    CHECK_EQ(s.n_free(), 2);                       /* nothing lent yet */
    s.set_target(b, s.seg_lo(b) + 3);
    CHECK_EQ(s.n_free(), 5);
    CHECK(!s.covered(2));
    CHECK(s.covered(5));
    /* Lowest covered slot first, skipping the segment that covers nothing. */
    CHECK_EQ(s.take(), 0);
    CHECK_EQ(s.take(), 1);
    CHECK_EQ(s.take(), 5);
    s.set_target(a, s.seg_lo(a) + 2);
    CHECK_EQ(s.take(), 2);
    /* Shrinking one segment leaves the other alone; the mark stops at what is held. */
    s.set_target(b, s.seg_lo(b));
    CHECK_EQ(s.top_held(b), 5);
    CHECK(s.covered(3));
    CHECK(!s.covered(6));
    s.add_free(5);
    CHECK_EQ(s.top_held(b), -1);
    CHECK_EQ(s.take(), 3);
    CHECK_EQ(s.take(), -1);
}

TEST(mover_prefetches_staged_units_against_the_declared_order) {
    Fixture f;
    build_dense(f, 8, 1 * MiB, /*host_kernel=*/false);
    Config c = base_config();
    c.placement = "layer_offload";
    c.vram_weights_mib = 5;
    c.host_pool_mib = 64;
    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    CHECK_EQ((int)p.prefetch.size(), 7);

    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, p, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));

    /* Each staged unit's pool address before staging. Staging republishes it into a slab slot,
     * so a changed pointer shows a unit landed without exposing the mover's slot table. */
    std::vector<void*> pooled;
    for (const Plan::Prefetch& pf : p.prefetch)
        pooled.push_back(
            m.residency()->lookup(p.units[(size_t)pf.unit].weights.front())->ptr);

    CHECK_OK(m.begin_dispatch(0, nullptr));
    /* At op 0 nothing is due, but the mover starts transfers until it runs out of slots. The ring
     * is two deep, so it gets exactly two ahead and stops; it does not skip the unit it cannot
     * serve, since the schedule is in deadline order. This is pure slot bookkeeping, identical on
     * every backend. */
    CHECK_OK(m.prefetch_to_op(0));
    CHECK_EQ(m.stats().prefetched, (uint64_t)RAD_PLACE_STAGE_RING);
    CHECK(m.stats().starved_slab >= 1);
    for (int i = 0; i < RAD_PLACE_STAGE_RING; ++i) {
        const rad_weight w = p.units[(size_t)p.prefetch[(size_t)i].unit].weights.front();
        CHECK(m.residency()->lookup(w)->ptr != nullptr);
        /* The residency table carries the mover's event, so rad_issue waits on the compute stream,
         * not the host. */
        CHECK(m.residency()->lookup(w)->ready != nullptr);
    }

    /* Walk the ops as a step does and check exact prefetch: each op's bytes land through a
     * two-slot ring. How many dispatches a copy takes depends on the link, so no dispatch index is
     * asserted. */
    ComputeWork work;
    int dispatch = 1;
    for (size_t i = 0; i < p.prefetch.size(); ++i) {
        const rad_weight w = p.units[(size_t)p.prefetch[i].unit].weights.front();
        bool landed = false;
        for (Deadline dl; !landed && !dl.passed();) {
            CHECK_OK(m.begin_dispatch(dispatch++, nullptr));
            work.run(compute);
            CHECK_OK(m.prefetch_to_op(p.prefetch[i].at_op));
            const WeightSlot* s = m.residency()->lookup(w);
            /* In a slab slot (pointer moved off the pool) and settled (copy landed). */
            landed = s->ptr != pooled[i] && s->ready == nullptr;
        }
        CHECK(landed);
    }

    /* Every scheduled unit was staged exactly once: the cursor never rewinds within a step or
     * skips a unit, so ring turnover never re-fetches. */
    CHECK_EQ(m.stats().prefetched, (uint64_t)p.prefetch.size());
    /* Through a two-slot ring it must have starved and recycled; otherwise a mover allocating a
     * slot per unit would also pass. */
    CHECK(m.stats().starved_slab >= 1);
    CHECK((int64_t)p.prefetch.size() > RAD_PLACE_STAGE_RING);

    rad_stream_destroy(compute);
}

/* A routed layer's pooled units staged for one pass (Mover::stage_units). Each copied unit's
 * weights are published at the copy, settled (the caller orders readers with one wait), holding the
 * pool slot's bytes. A unit that does not fit keeps its pool address and is counted; adjacent pool
 * slots share a copy; resident units are never copied; unstaging republishes the pool addresses. */
TEST(a_staged_layer_is_published_at_its_copies_and_unstaged_at_its_pool_slots) {
    HeatFixture hf;
    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(hf.f.prog, hf.plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));

    std::vector<int32_t> units, pooled;
    for (int32_t u = 0; u < (int32_t)hf.plan.units.size(); ++u) {
        if (hf.plan.units[(size_t)u].expert < 0) continue;
        units.push_back(u);
        if (hf.plan.units[(size_t)u].tier == Tier::HostPinned) pooled.push_back(u);
    }
    REQUIRE(pooled.size() >= 2);
    REQUIRE(pooled.size() < units.size());           /* some are resident */

    std::vector<void*> before(hf.f.prog.weights.size(), nullptr);
    for (rad_weight w = 1; (size_t)w < hf.f.prog.weights.size(); ++w)
        before[w] = m.residency()->lookup(w)->ptr;

    /* Room for every pooled unit but one. */
    const int64_t each = align_up(hf.plan.units[(size_t)pooled[0]].bytes, RAD_ALIGN_UNIT);
    const int64_t cap = each * (int64_t)(pooled.size() - 1);
    std::vector<char> buf((size_t)cap);
    RadEvent done = nullptr;
    CHECK_OK(rad_event_create_local(&done));

    std::vector<int32_t> staged;
    CHECK_OK(m.stage_units(units, buf.data(), cap, nullptr, done, &staged));
    CHECK_EQ(staged.size(), pooled.size() - 1);
    CHECK_EQ(m.stats().stage_overflow, (uint64_t)1);
    CHECK_EQ(m.stats().staged_units, (uint64_t)staged.size());
    CHECK_EQ(m.stats().stage_layers, (uint64_t)1);

    /* Adjacent pool slots go as one copy, so copies equal the runs of staged pool addresses,
     * fewer than the units since a fresh pool hands out slots in order. */
    uint64_t runs = 0;
    const char* run_end = nullptr;
    for (int32_t u : staged) {
        const MoveUnit& mu = hf.plan.units[(size_t)u];
        const char* slot = (const char*)before[mu.weights[0]] - mu.offset[0];
        if (slot != run_end) ++runs;
        run_end = slot + each;
    }
    CHECK_EQ(m.stats().stage_copies, runs);
    CHECK(runs < (uint64_t)staged.size());

    /* The copies run on the mover's stream (a worker thread on the host backend). */
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    std::vector<uint8_t> is_staged(hf.plan.units.size(), 0);
    for (size_t k = 0; k < staged.size(); ++k) {
        const int32_t u = staged[k];
        is_staged[(size_t)u] = 1;
        CHECK(hf.plan.units[(size_t)u].tier == Tier::HostPinned);
        const MoveUnit& mu = hf.plan.units[(size_t)u];
        for (size_t i = 0; i < mu.weights.size(); ++i) {
            const WeightSlot* sl = m.residency()->lookup(mu.weights[i]);
            CHECK(sl->ptr == buf.data() + (int64_t)k * each + mu.offset[i]);
            CHECK(sl->ready == nullptr);
            CHECK(std::memcmp(sl->ptr, before[mu.weights[i]],
                              (size_t)hf.f.prog.weights[mu.weights[i]].logical_bytes) == 0);
        }
    }
    for (int32_t u : units) {
        if (is_staged[(size_t)u]) continue;
        for (rad_weight w : hf.plan.units[(size_t)u].weights)
            CHECK(m.residency()->lookup(w)->ptr == before[w]);
    }

    m.unstage_units(staged);
    for (int32_t u : units)
        for (rad_weight w : hf.plan.units[(size_t)u].weights)
            CHECK(m.residency()->lookup(w)->ptr == before[w]);
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    rad_event_destroy(done);
    rad_stream_destroy(compute);
}

/* The prefill stager's order over a pass of two routed layers: at the pass's first op the first
 * layer goes out, and the second too if the ring has room; each layer returns to its pool slots
 * when the next layer starts; nothing is staged in a pass that was not armed.
 *
 * A layer is released when the next starts, not at its own last op: a step longer than the MoE
 * block's row pass issues a layer's ops once per pass, so the last op runs again and would read
 * copies the mover is already overwriting. */
/* prefill15 lever PXS (RADIANCE_STAGE_FIRST_NOW=1): a pass whose first routed layers have nothing pooled stages its first layer with
 * pooled units at the pass's first op, ungated (today it waits until the run reaches the MoE of the layer kLead before it); with the
 * switch unset the same pass stages it only later. Layers 0-2 hot (resident), layer 3 cold (pooled) by the profile. */
TEST(prefill15_pxs_stages_the_first_pooled_layer_at_the_pass_start) {
    for (int on = 0; on < 2; ++on) {
        Fixture f;
        const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
        f.op("embed", {emb}, false);
        std::vector<std::vector<rad_weight>> L(4);
        for (int l = 0; l < 4; ++l)
            for (int e = 0; e < (l < 3 ? 1 : 8); ++e)
                L[l].push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." + std::to_string(e) + ".weight", 1 * MiB,
                                        RAD_ACCESS_CONDITIONAL, l, e));
        for (int l = 0; l < 4; ++l) {
            f.op("attn" + std::to_string(l), {}, false);
            f.op("moe" + std::to_string(l), L[l], false);
        }
        Config cfg = base_config();
        cfg.placement = "expert_tiered";
        cfg.vram_weights_mib = 6;
        cfg.host_pool_mib = 64;
        std::vector<RadFileProfile> prof;
        for (int l = 0; l < 4; ++l)
            for (int e = 0; e < (l < 3 ? 1 : 8); ++e) prof.push_back(RadFileProfile{ l, e, l < 3 ? 0.9f : 0.01f, 0.0f });
        Plan plan;
        PlannerInput in{&f.prog, &cfg, 0, 1, prof.data(), (int64_t)prof.size()};
        CHECK_OK(Planner(in).plan(&plan));
        REQUIRE(plan.dynamic);
        auto pooled_of = [&](const std::vector<rad_weight>& ws) {
            std::vector<rad_weight> p;
            for (rad_weight w : ws) if (plan.weight[w].tier == Tier::HostPinned) p.push_back(w);
            return p;
        };
        REQUIRE(pooled_of(L[0]).empty() && pooled_of(L[1]).empty() && pooled_of(L[2]).empty());
        const std::vector<rad_weight> p3 = pooled_of(L[3]);
        REQUIRE(!p3.empty());
        Mover m;
        MoverConfig mc;
        CHECK_OK(m.init(f.prog, plan, mc));
        RadStream compute = nullptr;
        CHECK_OK(rad_stream_create(&compute, 0));
        CHECK_OK(m.bind_compute_stream(compute));
        std::vector<void*> home(f.prog.weights.size(), nullptr);
        for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w) home[w] = m.residency()->lookup(w)->ptr;
        const int64_t ring = align_up(16 * MiB, RAD_ALIGN_UNIT);
        std::vector<char> region((size_t)ring);
        auto in_ring = [&](const std::vector<rad_weight>& ws) {
            for (rad_weight w : ws) {
                const char* q = (const char*)m.residency()->lookup(w)->ptr;
                if (q < region.data() || q >= region.data() + ring) return false;
            }
            return true;
        };
        if (on) setenv("RADIANCE_STAGE_FIRST_NOW", "1", 1);
        else unsetenv("RADIANCE_STAGE_FIRST_NOW");
        PrefillStager st;
        CHECK_OK(st.init(f.prog, plan, &m, region.data(), nullptr, ring, 64));
        unsetenv("RADIANCE_STAGE_FIRST_NOW");
        REQUIRE(st.enabled());
        RadBatch b{};
        b.n_tok = 128;
        st.set_ring(st.ring_full());
        CHECK(st.begin_pass(&b));
        bool resync = false;
        CHECK_OK(st.before_op(0, compute, &resync));   /* embed: the pass's first op */
        CHECK_EQ(in_ring(p3), on == 1);                 /* PXS: layer 3 is out at once; today it waits for its pace layer */
        CHECK_EQ(resync, on == 1);
        /* the rest of the pass: every layer's ops in order; layer 3 is in the ring at its MoE either way */
        for (rad_op op = 1; op < 9; ++op) {
            CHECK_OK(st.before_op(op, compute, &resync));
            if (op == 8) CHECK(in_ring(p3));
            CHECK_OK(st.after_op(op, compute));
        }
        CHECK_OK(st.end_pass(compute));
        for (rad_weight w : p3) CHECK(m.residency()->lookup(w)->ptr == home[w]);
        CHECK_OK(rad_stream_sync(m.transfer_stream()));
        CHECK_OK(rad_stream_sync(compute));
        rad_stream_destroy(compute);
    }
}

/* prefill15 lever PBS (Engine::prb_enter's pick): the budget spread round-robin over the body layers, the coldest unit of each layer
 * first, a unit taken only while the total stays within the budget; 0 / no candidates: nothing left */
TEST(prefill15_pbs_pick_spreads_the_budget_over_the_layers_coldest_first) {
    std::vector<PbsCand> c;
    for (int l = 10; l < 13; ++l)
        for (int k = 0; k < 4; ++k) c.push_back(PbsCand{ l * 10 + k, l, 100, (float)(4 - k) });   /* unit l*10+3 the coldest */
    std::vector<int32_t> left;
    CHECK_EQ(pbs_pick(c, 0, &left), (int64_t)0);
    CHECK(left.empty());
    CHECK_EQ(pbs_pick(c, 450, &left), (int64_t)400);   /* 4 units: one from each layer, then the next coldest of layer 10 */
    REQUIRE(left.size() == (size_t)4);
    CHECK_EQ(left[0], 103);
    CHECK_EQ(left[1], 113);
    CHECK_EQ(left[2], 123);
    CHECK_EQ(left[3], 102);
    CHECK_EQ(pbs_pick(c, 100000, &left), (int64_t)1200);   /* all of them */
    CHECK_EQ(left.size(), (size_t)12);
    std::vector<PbsCand> d = { PbsCand{ 1, 10, 300, 0.0f }, PbsCand{ 2, 11, 100, 0.0f } };
    CHECK_EQ(pbs_pick(d, 250, &left), (int64_t)100);   /* a unit over the rest of the budget is skipped, a smaller one still taken */
    CHECK(left.size() == (size_t)1 && left[0] == 2);
    CHECK_EQ(pbs_pick({}, 1000, &left), (int64_t)0);
}

TEST(the_stager_stages_ahead_and_releases_each_layer_when_the_next_starts) {
    Fixture f;
    const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {emb}, false);
    std::vector<rad_weight> l0, l1;
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 8; ++e) {
            const rad_weight w = f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." +
                                          std::to_string(e) + ".weight", 1 * MiB,
                                          RAD_ACCESS_CONDITIONAL, l, e);
            (l ? l1 : l0).push_back(w);
        }
    f.op("attn0", {}, false);
    f.op("moe0", l0, false);
    f.op("attn1", {}, false);
    f.op("moe1", l1, false);
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = 12;
    cfg.host_pool_mib = 64;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    REQUIRE(plan.dynamic);

    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));

    auto pooled_of = [&](const std::vector<rad_weight>& ws) {
        std::vector<rad_weight> p;
        for (rad_weight w : ws)
            if (plan.weight[w].tier == Tier::HostPinned) p.push_back(w);
        return p;
    };
    const std::vector<rad_weight> p0 = pooled_of(l0), p1 = pooled_of(l1);
    REQUIRE(!p0.empty() && !p1.empty());
    std::vector<void*> home(f.prog.weights.size(), nullptr);
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w)
        home[w] = m.residency()->lookup(w)->ptr;

    const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT);
    const int64_t half = each * 8;
    /* The ring's region and, above it, its other place (the span's shared level). */
    std::vector<char> region((size_t)(4 * half));
    char* const low = region.data() + 2 * half;
    auto in_ring = [&](const std::vector<rad_weight>& ws) {
        for (rad_weight w : ws) {
            const char* p = (const char*)m.residency()->lookup(w)->ptr;
            if (p < region.data() || p >= region.data() + 2 * half) return false;
        }
        return true;
    };
    auto in_low = [&](const std::vector<rad_weight>& ws) {
        for (rad_weight w : ws) {
            const char* p = (const char*)m.residency()->lookup(w)->ptr;
            if (p < low || p >= low + 2 * half) return false;
        }
        return true;
    };
    auto at_home = [&](const std::vector<rad_weight>& ws) {
        for (rad_weight w : ws) if (m.residency()->lookup(w)->ptr != home[w]) return false;
        return true;
    };

    PrefillStager st;
    CHECK_OK(st.init(f.prog, plan, &m, region.data(), low, 2 * half, 64));
    REQUIRE(st.enabled());
    CHECK_EQ(st.n_layers(), (size_t)2);
    CHECK_EQ(st.ring_bytes(), 2 * half);

    RadBatch b{};
    b.n_tok = 8;
    st.set_ring(st.ring_full());
    CHECK(!st.begin_pass(&b));                        /* too few rows */
    b.n_tok = 128;
    st.set_ring(nullptr);
    CHECK(!st.begin_pass(&b));                        /* the level lends the ring's places */
    st.set_ring(st.ring_full());
    CHECK(st.begin_pass(&b));

    bool resync = false;
    CHECK_OK(st.before_op(0, compute, &resync));      /* embed: both layers go out */
    CHECK(resync);
    CHECK(in_ring(p0));
    CHECK(in_ring(p1));
    CHECK_OK(st.after_op(0, compute));
    CHECK_OK(st.before_op(1, compute, &resync));      /* attn0: nothing */
    CHECK(!resync);
    CHECK_OK(st.before_op(2, compute, &resync));      /* moe0: nothing left to stage */
    CHECK(!resync);
    CHECK(in_ring(p0));
    CHECK(in_ring(p1));
    CHECK_OK(st.after_op(2, compute));                /* moe0 is layer 0's last op... */
    CHECK(in_ring(p0));
    CHECK_OK(st.before_op(2, compute, &resync));      /* ...and runs again for the next rows */
    CHECK(in_ring(p0));
    CHECK_OK(st.after_op(2, compute));
    CHECK(in_ring(p0));
    CHECK(in_ring(p1));
    CHECK_OK(st.before_op(3, compute, &resync));      /* attn1 */
    CHECK(in_ring(p0));
    CHECK_OK(st.before_op(4, compute, &resync));      /* moe1: layer 0 is past every pass */
    CHECK(at_home(p0));
    CHECK(in_ring(p1));
    CHECK_OK(st.after_op(4, compute));
    CHECK_OK(st.end_pass(compute));
    CHECK(at_home(p1));
    CHECK_EQ(m.stats().stage_layers, (uint64_t)2);
    CHECK_EQ(m.stats().stage_overflow, (uint64_t)0);

    /* A pass that ends after its first op leaves nothing published at a copy. */
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    CHECK(in_ring(p0));
    CHECK_OK(st.end_pass(compute));
    CHECK(at_home(p0));
    CHECK(at_home(p1));

    /* At the span's shared level the ring is in its other place: the pass moves it there, and the
     * next pass at the full plan moves it back. */
    st.set_ring(st.ring_low());
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    CHECK(resync);
    CHECK(in_low(p0));
    CHECK(in_low(p1));
    CHECK_OK(st.end_pass(compute));
    CHECK(at_home(p0));
    CHECK(at_home(p1));
    st.set_ring(st.ring_full());
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    CHECK(in_ring(p0));
    CHECK(in_ring(p1));
    CHECK_OK(st.end_pass(compute));
    CHECK(at_home(p0));
    CHECK(at_home(p1));

    /* Lever PSK design 2: a pass that issues no op from layer 1 on (set_layer_end, Engine::psk_release) stages layer 0
     * only; layer 1 stays at its pool slots. INT32_MAX (the default) stages both again. */
    const uint64_t sl = m.stats().stage_layers;
    st.set_layer_end(1);
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    CHECK(in_ring(p0));
    CHECK(at_home(p1));
    CHECK_OK(st.after_op(0, compute));
    CHECK_OK(st.before_op(1, compute, &resync));
    CHECK_OK(st.before_op(2, compute, &resync));
    CHECK(in_ring(p0));
    CHECK(at_home(p1));
    CHECK_OK(st.after_op(2, compute));
    CHECK_OK(st.end_pass(compute));
    CHECK(at_home(p0));
    CHECK(at_home(p1));
    CHECK_EQ(m.stats().stage_layers, sl + 1);
    st.set_layer_end(INT32_MAX);
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    CHECK(in_ring(p0));
    CHECK(in_ring(p1));
    CHECK_OK(st.end_pass(compute));
    CHECK(at_home(p0));
    CHECK(at_home(p1));
    CHECK_EQ(m.stats().stage_layers, sl + 3);
    /* The copies are the mover stream's, and the region is this test's. */
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    rad_stream_destroy(compute);
}

/* tp8 loop P150 (lever HLE, PREFILL round 119): a two-node leader's HEAD part issues layers [0, h) and its tail part the rest in a
 * later pass. Four routed layers, h = 2: the head pass issues ops 0-4 (embed, attn0, moe0, attn1, moe1), the tail pass ops 5-8. V =
 * the head under PSK's end none (INT32_MAX: a cone chunk) -- its walk stages layer 2 (and 3 where the ring has room) while layers
 * 0-1 run, end_pass retires them unread, the tail pass stages 2 and 3 again: >= 3 + 2 layers staged; H = the head under hle_head_layer_end(..) = 2 -- it stages layers 0 and 1
 * only, layer 2 stays at its pool slots through the head, the tail pass stages 2 and 3 as under V: 2 + 2. In both arms every op of
 * both passes finds its pooled units at a ring copy holding the home bytes (each unit's home filled with its own byte), and every
 * unit is at home after each end_pass: the lever changes how far the head's walk copies, never which bytes an op reads. */
TEST(hle_the_leaders_head_stages_only_its_own_layers_and_the_tail_reads_the_same_bytes) {
    /* the decision: the cap at a plain head, PSK's end otherwise */
    CHECK_EQ(rad::hle_head_layer_end(true, INT32_MAX, 10, 0, 0), 10);    /* a cone chunk's head at cut 10,31 */
    CHECK_EQ(rad::hle_head_layer_end(true, 21, 10, 0, 0), 10);           /* a body chunk: PSK's 21, the same walk (no routed 10-20) */
    CHECK_EQ(rad::hle_head_layer_end(true, 6, 10, 0, 0), 6);             /* a pass PSK ends inside the head keeps its end */
    CHECK_EQ(rad::hle_head_layer_end(false, INT32_MAX, 10, 0, 0), INT32_MAX);   /* off: today's */
    CHECK_EQ(rad::hle_head_layer_end(true, INT32_MAX, 10, 2, 0), INT32_MAX);    /* a head band runs [0, h + k): today's */
    CHECK_EQ(rad::hle_head_layer_end(true, INT32_MAX, 10, 0, 1), INT32_MAX);    /* a reverse pass: today's */
    CHECK_EQ(rad::hle_head_layer_end(true, INT32_MAX, -1, 0, 0), INT32_MAX);    /* no cut */
    CHECK_EQ(rad::hle_head_layer_end(true, INT32_MAX, 0, 0, 0), 0);             /* W(0, t): the head holds no layer */

    struct Out { uint64_t head_layers = 0, all_layers = 0; bool l2_home_in_head = false, bytes_ok = true, home_after = true; };
    auto run = [&](bool hle) {
        Out o;
        Fixture f;
        const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
        f.op("embed", {emb}, false);
        std::vector<std::vector<rad_weight>> L(4);
        for (int l = 0; l < 4; ++l)
            for (int e = 0; e < 8; ++e)
                L[(size_t)l].push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." + std::to_string(e) + ".weight", 1 * MiB,
                                                RAD_ACCESS_CONDITIONAL, l, e));
        for (int l = 0; l < 4; ++l) {
            f.op("attn" + std::to_string(l), {}, false);
            f.op("moe" + std::to_string(l), L[(size_t)l], false);
        }
        Config cfg = base_config();
        cfg.placement = "expert_tiered";
        cfg.vram_weights_mib = 12;
        cfg.host_pool_mib = 64;
        Plan plan;
        PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
        if (Planner(in).plan(&plan) != RAD_OK || !plan.dynamic) { o.bytes_ok = false; return o; }
        Mover m;
        MoverConfig mc;
        CHECK_OK(m.init(f.prog, plan, mc));
        RadStream compute = nullptr;
        CHECK_OK(rad_stream_create(&compute, 0));
        CHECK_OK(m.bind_compute_stream(compute));
        std::vector<std::vector<rad_weight>> pooled(4);
        for (int l = 0; l < 4; ++l)
            for (rad_weight w : L[(size_t)l])
                if (plan.weight[w].tier == Tier::HostPinned) pooled[(size_t)l].push_back(w);
        for (const auto& p : pooled) CHECK(!p.empty());
        for (const auto& p : pooled)
            if (p.empty()) { o.bytes_ok = false; rad_stream_destroy(compute); return o; }
        std::vector<void*> home(f.prog.weights.size(), nullptr);
        for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w) home[w] = m.residency()->lookup(w)->ptr;
        for (const auto& p : pooled)
            for (rad_weight w : p) std::memset(home[w], (int)(w & 0x7f) + 1, (size_t)(1 * MiB));   /* each unit's own byte */
        const int64_t half = align_up(1 * MiB, RAD_ALIGN_UNIT) * 8;
        std::vector<char> region((size_t)(4 * half));
        char* const low = region.data() + 2 * half;
        auto at_home = [&](const std::vector<rad_weight>& ws) {
            for (rad_weight w : ws) if (m.residency()->lookup(w)->ptr != home[w]) return false;
            return true;
        };
        /* an op's units: each at a ring copy (never at home: the layer is staged when its op runs) holding its home bytes */
        auto reads_copies = [&](const std::vector<rad_weight>& ws) {
            CHECK_OK(rad_stream_sync(m.transfer_stream()));
            for (rad_weight w : ws) {
                const unsigned char* q = (const unsigned char*)m.residency()->lookup(w)->ptr;
                if ((const char*)q < region.data() || (const char*)q >= region.data() + 2 * half) return false;
                if (q[0] != (unsigned char)((w & 0x7f) + 1) || q[MiB - 1] != (unsigned char)((w & 0x7f) + 1)) return false;
            }
            return true;
        };
        PrefillStager st;
        CHECK_OK(st.init(f.prog, plan, &m, region.data(), low, 2 * half, 64));
        CHECK(st.enabled());
        CHECK_EQ(st.n_layers(), (size_t)4);
        if (!st.enabled()) { o.bytes_ok = false; rad_stream_destroy(compute); return o; }
        RadBatch b{};
        b.n_tok = 128;
        st.set_ring(st.ring_full());
        bool resync = false;
        /* the head part: ops 0-4 */
        st.set_layer_end(rad::hle_head_layer_end(hle, INT32_MAX, 2, 0, 0));
        CHECK(st.begin_pass(&b));
        for (int op = 0; op <= 4; ++op) {
            CHECK_OK(st.before_op(op, compute, &resync));
            if (op == 2) o.bytes_ok = o.bytes_ok && reads_copies(pooled[0]);
            if (op == 4) {
                o.bytes_ok = o.bytes_ok && reads_copies(pooled[1]);
                o.l2_home_in_head = at_home(pooled[2]);
            }
            CHECK_OK(st.after_op(op, compute));
        }
        CHECK_OK(st.end_pass(compute));
        o.head_layers = m.stats().stage_layers;
        for (const auto& p : pooled) o.home_after = o.home_after && at_home(p);
        /* the tail part: ops 5-8, PSK's end again (lane_head sets it back once the ranks issued the head) */
        st.set_layer_end(INT32_MAX);
        CHECK(st.begin_pass(&b));
        for (int op = 5; op <= 8; ++op) {
            CHECK_OK(st.before_op(op, compute, &resync));
            if (op == 6) o.bytes_ok = o.bytes_ok && reads_copies(pooled[2]);
            if (op == 8) o.bytes_ok = o.bytes_ok && reads_copies(pooled[3]);
            CHECK_OK(st.after_op(op, compute));
        }
        CHECK_OK(st.end_pass(compute));
        o.all_layers = m.stats().stage_layers;
        for (const auto& p : pooled) o.home_after = o.home_after && at_home(p);
        CHECK_OK(rad_stream_sync(m.transfer_stream()));
        rad_stream_destroy(compute);
        return o;
    };
    const Out v = run(false), h = run(true);
    fprintf(stderr, "    HLE: V head %llu layers staged (all %llu), layer 2 at home through the head %s; H head %llu (all %llu), layer 2 at "
                    "home %s; bytes at every op V %s / H %s; every unit home after each pass V %s / H %s\n",
            (unsigned long long)v.head_layers, (unsigned long long)v.all_layers, v.l2_home_in_head ? "yes" : "no",
            (unsigned long long)h.head_layers, (unsigned long long)h.all_layers, h.l2_home_in_head ? "yes" : "no",
            v.bytes_ok ? "ok" : "WRONG", h.bytes_ok ? "ok" : "WRONG", v.home_after ? "yes" : "NO", h.home_after ? "yes" : "NO");
    CHECK(v.bytes_ok);
    CHECK(h.bytes_ok);
    CHECK(v.home_after);
    CHECK(h.home_after);
    CHECK(v.head_layers >= (uint64_t)3);    /* layers 0, 1 and at least the tail's 2, retired unread */
    CHECK(!v.l2_home_in_head);
    CHECK_EQ(v.all_layers, v.head_layers + 2);   /* the tail stages 2 again, and 3 */
    CHECK_EQ(h.head_layers, (uint64_t)2);   /* layers 0 and 1 only */
    CHECK(h.l2_home_in_head);
    CHECK_EQ(h.all_layers, (uint64_t)4);    /* the tail stages 2 and 3, as under V */
}

/* tp8 loop D173 (lever BRL, DECODE round 134): the leader's rung above the span's level arms the stager at a THIRD place (its own,
 * right above the rung's buffers: Engine::arena_step sets the ring to arena base + arena_brl_off) -- the same set_ring + ring move
 * as ring_full <-> ring_low. A pass at the third place publishes its layers' pooled units at copies inside that place only, every
 * unit is home again at its end, and the next pass at the full plan / the span's place moves the ring back; the pool's bytes are
 * what a unit at a copy holds (the host backend's copies land in their dispatch). Same fixture as the test above. */
TEST(lever_brl_the_stager_arms_at_a_third_place_and_moves_back) {
    Fixture f;
    const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {emb}, false);
    std::vector<rad_weight> l0, l1;
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 8; ++e) {
            const rad_weight w = f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." +
                                          std::to_string(e) + ".weight", 1 * MiB,
                                          RAD_ACCESS_CONDITIONAL, l, e);
            (l ? l1 : l0).push_back(w);
        }
    f.op("attn0", {}, false);
    f.op("moe0", l0, false);
    f.op("attn1", {}, false);
    f.op("moe1", l1, false);
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = 12;
    cfg.host_pool_mib = 64;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    REQUIRE(plan.dynamic);

    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));

    auto pooled_of = [&](const std::vector<rad_weight>& ws) {
        std::vector<rad_weight> p;
        for (rad_weight w : ws)
            if (plan.weight[w].tier == Tier::HostPinned) p.push_back(w);
        return p;
    };
    const std::vector<rad_weight> p0 = pooled_of(l0), p1 = pooled_of(l1);
    REQUIRE(!p0.empty() && !p1.empty());
    std::vector<void*> home(f.prog.weights.size(), nullptr);
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w)
        home[w] = m.residency()->lookup(w)->ptr;
    std::vector<std::vector<char>> bytes(f.prog.weights.size());
    for (rad_weight w : p0) bytes[w].assign((const char*)home[w], (const char*)home[w] + 1 * MiB);
    for (rad_weight w : p1) bytes[w].assign((const char*)home[w], (const char*)home[w] + 1 * MiB);

    const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT);
    const int64_t half = each * 8;
    /* the full plan's ring, the span's place above it, and the rung's third place above that */
    std::vector<char> region((size_t)(6 * half));
    char* const low = region.data() + 2 * half;
    char* const third = region.data() + 4 * half;
    auto in_place = [&](const std::vector<rad_weight>& ws, const char* at) {
        for (rad_weight w : ws) {
            const char* p = (const char*)m.residency()->lookup(w)->ptr;
            if (p < at || p >= at + 2 * half) return false;
        }
        return true;
    };
    auto same_bytes = [&](const std::vector<rad_weight>& ws) {
        for (rad_weight w : ws) {
            const char* p = (const char*)m.residency()->lookup(w)->ptr;
            if (std::memcmp(p, bytes[w].data(), (size_t)(1 * MiB)) != 0) return false;
        }
        return true;
    };
    auto at_home = [&](const std::vector<rad_weight>& ws) {
        for (rad_weight w : ws) if (m.residency()->lookup(w)->ptr != home[w]) return false;
        return true;
    };

    PrefillStager st;
    CHECK_OK(st.init(f.prog, plan, &m, region.data(), low, 2 * half, 64));
    REQUIRE(st.enabled());
    RadBatch b{};
    b.n_tok = 128;
    bool resync = false;
    const uint64_t sl0 = m.stats().stage_layers;
    /* full plan -> third place -> span's place -> third place -> full plan: every pass publishes inside its own place only */
    char* const order[] = { st.ring_full(), third, st.ring_low(), third, st.ring_full() };
    int n = 0;
    for (char* at : order) {
        st.set_ring(at);
        CHECK_EQ(st.want(), at);
        CHECK(st.begin_pass(&b));
        CHECK_OK(st.before_op(0, compute, &resync));
        CHECK(resync);
        CHECK_OK(rad_stream_sync(m.transfer_stream()));
        CHECK(in_place(p0, at));
        CHECK(in_place(p1, at));
        CHECK(same_bytes(p0));
        CHECK(same_bytes(p1));
        CHECK_OK(st.after_op(0, compute));
        CHECK_OK(st.before_op(2, compute, &resync));
        CHECK_OK(st.after_op(2, compute));
        CHECK_OK(st.before_op(4, compute, &resync));
        CHECK(at_home(p0));
        CHECK(in_place(p1, at));
        CHECK_OK(st.after_op(4, compute));
        CHECK_OK(st.end_pass(compute));
        CHECK(at_home(p0));
        CHECK(at_home(p1));
        ++n;
    }
    CHECK_EQ(n, 5);
    CHECK_EQ(m.stats().stage_layers, sl0 + 10);
    CHECK_EQ(m.stats().stage_overflow, (uint64_t)0);
    /* an unarmed pass between (no ring) leaves every unit home, then the third place again */
    st.set_ring(nullptr);
    CHECK(!st.begin_pass(&b));
    CHECK(at_home(p0));
    CHECK(at_home(p1));
    st.set_ring(third);
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    CHECK(in_place(p0, third));
    CHECK(same_bytes(p0));
    CHECK_OK(st.end_pass(compute));
    CHECK(at_home(p0));
    CHECK(at_home(p1));
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    rad_stream_destroy(compute);
}

/* tp8 loop R106 (RADIANCE_STAGE_LINE): the stager line adds card events only. The same passes with the line off and on
 * publish every pooled unit at the same address at every op and leave the mover's counters moving alike; with it on, one
 * line a completed armed pass (polled, never waited on), naming the pass's rows, the layers and bytes it staged, its copy
 * lists, and one timed wait a layer start with copies (moe0 twice: its rows run in two passes of the MoE block). An
 * unarmed pass and a draft pass add no line; off, nothing is recorded. */
TEST(the_stager_line_times_a_pass_and_changes_nothing_it_stages) {
    Fixture f;
    const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {emb}, false);
    std::vector<rad_weight> l0, l1;
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 8; ++e) {
            const rad_weight w = f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." +
                                          std::to_string(e) + ".weight", 1 * MiB,
                                          RAD_ACCESS_CONDITIONAL, l, e);
            (l ? l1 : l0).push_back(w);
        }
    f.op("attn0", {}, false);
    f.op("moe0", l0, false);
    f.op("attn1", {}, false);
    f.op("moe1", l1, false);
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = 12;
    cfg.host_pool_mib = 64;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    REQUIRE(plan.dynamic);

    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));
    std::vector<rad_weight> all;
    int64_t pooled_bytes = 0;
    for (const std::vector<rad_weight>* ws : { &l0, &l1 })
        for (rad_weight w : *ws) {
            all.push_back(w);
            if (plan.weight[w].tier == Tier::HostPinned) pooled_bytes += 1 * MiB;
        }
    REQUIRE(pooled_bytes > 0);

    const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT);
    const int64_t half = each * 8;
    std::vector<char> region((size_t)(4 * half));
    char* const low = region.data() + 2 * half;

    /* The addresses of every expert weight at each op of one armed pass (the first test's order), the mover's counter
     * deltas, and the line's record. */
    struct Run {
        std::vector<std::vector<void*>> at;
        uint64_t layers = 0, units = 0, bytes = 0, copies = 0, overflow = 0;
        int64_t lines = 0, dropped = 0;
        PrefillStager::LineRec rec;
    };
    auto run = [&](bool line) -> Run {
        Run out;
        PrefillStager st;
        CHECK_OK(st.init(f.prog, plan, &m, region.data(), low, 2 * half, 64));
        CHECK(st.enabled());
        if (line) st.set_line(0);
        CHECK_EQ(st.line_on(), line);
        auto snap = [&]() {
            std::vector<void*> v;
            for (rad_weight w : all) v.push_back(m.residency()->lookup(w)->ptr);
            out.at.push_back(v);
        };
        const MoverStats s0 = m.stats();
        RadBatch b{};
        b.n_tok = 8;
        st.set_ring(st.ring_full());
        CHECK(!st.begin_pass(&b));                    /* unarmed: too few rows */
        RadBatch d{};
        d.n_tok = 128;
        d.draft_pass = 1;
        CHECK(!st.begin_pass(&d));                    /* a draft pass is never armed */
        b.n_tok = 128;
        CHECK(st.begin_pass(&b));
        bool resync = false;
        CHECK_OK(st.before_op(0, compute, &resync));  snap();
        CHECK_OK(st.after_op(0, compute));            snap();
        CHECK_OK(st.before_op(1, compute, &resync));  snap();
        CHECK_OK(st.before_op(2, compute, &resync));  snap();
        CHECK_OK(st.after_op(2, compute));            snap();
        CHECK_OK(st.before_op(2, compute, &resync));  snap();   /* moe0's second pass of rows */
        CHECK_OK(st.after_op(2, compute));            snap();
        CHECK_OK(st.before_op(3, compute, &resync));  snap();
        CHECK_OK(st.before_op(4, compute, &resync));  snap();
        CHECK_OK(st.after_op(4, compute));            snap();
        CHECK_OK(st.end_pass(compute));               snap();
        CHECK_OK(rad_stream_sync(m.transfer_stream()));
        CHECK_OK(rad_stream_sync(compute));
        st.line_flush();
        const MoverStats s1 = m.stats();
        out.layers = s1.stage_layers - s0.stage_layers;
        out.units = s1.staged_units - s0.staged_units;
        out.bytes = s1.staged_bytes - s0.staged_bytes;
        out.copies = s1.stage_copies - s0.stage_copies;
        out.overflow = s1.stage_overflow - s0.stage_overflow;
        /* an unarmed pass after it adds no line */
        b.n_tok = 8;
        CHECK(!st.begin_pass(&b));
        st.line_flush();
        out.lines = st.line_lines();
        out.dropped = st.line_dropped();
        out.rec = st.line_last();
        return out;
    };
    const Run off = run(false), on = run(true);
    CHECK_EQ(off.at.size(), on.at.size());
    for (size_t i = 0; i < off.at.size() && i < on.at.size(); ++i) CHECK(off.at[i] == on.at[i]);
    CHECK_EQ(off.layers, on.layers);
    CHECK_EQ(off.units, on.units);
    CHECK_EQ(off.bytes, on.bytes);
    CHECK_EQ(off.copies, on.copies);
    CHECK_EQ(off.overflow, on.overflow);
    CHECK_EQ(on.layers, (uint64_t)2);
    CHECK_EQ(on.bytes, (uint64_t)pooled_bytes);
    CHECK_EQ(off.lines, (int64_t)0);
    CHECK_EQ(on.lines, (int64_t)1);
    CHECK_EQ(on.dropped, (int64_t)0);
    const PrefillStager::LineRec& r = on.rec;
    CHECK_EQ(r.pass, (int64_t)1);
    CHECK_EQ(r.rows, (int64_t)128);
    CHECK_EQ(r.layers, (int64_t)2);
    CHECK_EQ(r.past_end, (int64_t)0);
    CHECK_EQ(r.bytes, pooled_bytes);
    CHECK_EQ(r.copies, (int64_t)on.copies);
    CHECK_EQ(r.overflow, (int64_t)0);
    CHECK_EQ(r.lists, 2);                             /* one copy list a staged layer */
    CHECK_EQ(r.waits, 3);                             /* moe0 twice, moe1 once */
    CHECK(r.timed);
    CHECK(r.pass_ms >= 0.0f && r.copy_ms >= 0.0f && r.wait_ms >= 0.0f && r.wait_max_ms <= r.wait_ms + 1e-3f);
    CHECK(r.wait_max_layer == -1 || r.wait_max_layer == 0 || r.wait_max_layer == 1);
    const std::string t = PrefillStager::line_text(0, r);
    CHECK(t.find("rank 0 pass 1, 128 rows: 2 routed layers staged (0 past the layer end)") != std::string::npos);
    CHECK(t.find(" in " + std::to_string(r.copies) + " copies (2 lists), 0 units read in place") != std::string::npos);
    PrefillStager::LineRec u = r;
    u.timed = false;
    CHECK(PrefillStager::line_text(3, u).find("rank 3 pass 1, 128 rows") != std::string::npos);
    CHECK(PrefillStager::line_text(3, u).find("card: pass untimed, copy lists untimed; the compute stream waited untimed") !=
          std::string::npos);
    u.timed = true;
    u.bytes = 2000000000;
    u.copy_ms = 100.0f;
    u.pass_ms = 400.0f;
    CHECK(PrefillStager::line_text(1, u).find("copy lists 100.0 ms = 20.0 GB/s, 25 % of the pass") != std::string::npos);
    std::printf("    R106 line: %s\n", t.c_str());
    rad_stream_destroy(compute);
}

/* tp8 loop R107 (lever SNY, fn4 stage_noyield): the stager counts an armed pass's collectives by link hold (the issue path's
 * note_link_hold), cumulative and into the open line record; the line names them only when the pass issued any, so a pass
 * without collectives prints R106's line unchanged. */
TEST(the_stager_counts_its_passes_collectives_by_link_hold) {
    PrefillStager st;
    CHECK_EQ(st.link_holds(), (int64_t)0);
    CHECK_EQ(st.link_holds_free(), (int64_t)0);
    for (int k = 0; k < 3; ++k) st.note_link_hold(true);
    for (int k = 0; k < 2; ++k) st.note_link_hold(false);
    CHECK_EQ(st.link_holds(), (int64_t)3);
    CHECK_EQ(st.link_holds_free(), (int64_t)2);
    PrefillStager::LineRec r;
    r.pass = 4;
    r.rows = 4096;
    const std::string plain = PrefillStager::line_text(0, r);
    CHECK(plain.find("collectives") == std::string::npos);
    CHECK(plain.find("rank 0 pass 4, 4096 rows") != std::string::npos);
    r.holds = 30;
    r.holds_free = 0;
    CHECK(PrefillStager::line_text(0, r).find("; collectives 30 holding the link, 0 without (fn4 stage_noyield") != std::string::npos);
    r.holds = 0;
    r.holds_free = 31;
    const std::string t = PrefillStager::line_text(2, r);
    CHECK(t.find("; collectives 0 holding the link, 31 without (fn4 stage_noyield, tp8 loop R107)") != std::string::npos);
    CHECK_EQ(t.find(plain.substr(plain.find(" pass 4,"))), plain.find(" pass 4,"));   /* R106's text, then the clause */
    std::printf("    R107 line: %s\n", t.c_str());
}

/* The ring over many layers and passes: room for 3.5 layers, six layers per pass, three passes,
 * so placements lap the region and wrap. At every op, layers published at copies do not overlap;
 * at a layer's first op all its pooled units are at copies holding the pool bytes and earlier
 * layers are home; copies run more than one layer ahead when room allows; nothing falls back to a
 * read in place. */
TEST(the_stager_ring_laps_without_overwriting_a_published_layer) {
    Fixture f;
    const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {emb}, false);
    constexpr int kL = 6, kE = 8;
    std::vector<std::vector<rad_weight>> lw(kL);
    for (int l = 0; l < kL; ++l)
        for (int e = 0; e < kE; ++e)
            lw[(size_t)l].push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." +
                                             std::to_string(e) + ".weight", 1 * MiB,
                                             RAD_ACCESS_CONDITIONAL, l, e));
    for (int l = 0; l < kL; ++l) {
        f.op("attn" + std::to_string(l), {}, false);
        f.op("moe" + std::to_string(l), lw[(size_t)l], false);
    }
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = 16;
    cfg.host_pool_mib = 128;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    REQUIRE(plan.dynamic);

    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));

    std::vector<std::vector<rad_weight>> pw(kL);
    int64_t most = 0;
    const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT);
    for (int l = 0; l < kL; ++l) {
        for (rad_weight w : lw[(size_t)l])
            if (plan.weight[w].tier == Tier::HostPinned) pw[(size_t)l].push_back(w);
        most = std::max(most, each * (int64_t)pw[(size_t)l].size());
    }
    REQUIRE(most > 0);
    std::vector<void*> home(f.prog.weights.size(), nullptr);
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w)
        home[w] = m.residency()->lookup(w)->ptr;

    /* 3.5 times the heaviest layer: three go out at the pass's first op and the fourth wraps past
     * the region's end. */
    const int64_t ring = most * 7 / 2 / (2 * RAD_ALIGN_UNIT) * (2 * RAD_ALIGN_UNIT);
    std::vector<char> region((size_t)ring);
    PrefillStager st;
    CHECK_OK(st.init(f.prog, plan, &m, region.data(), nullptr, ring, 64));
    REQUIRE(st.enabled());
    CHECK_EQ(st.n_layers(), (size_t)kL);
    REQUIRE(st.ring_bytes() == ring);

    auto in_ring = [&](rad_weight w) {
        const char* p = (const char*)m.residency()->lookup(w)->ptr;
        return p >= region.data() && p < region.data() + ring;
    };
    /* The layers published at copies; false if any two of their units share a byte. */
    auto published = [&](std::vector<int>* ls) {
        std::vector<std::pair<const char*, const char*>> spans;
        ls->clear();
        for (int l = 0; l < kL; ++l) {
            bool any = false;
            for (rad_weight w : pw[(size_t)l])
                if (in_ring(w)) {
                    const char* p = (const char*)m.residency()->lookup(w)->ptr;
                    spans.emplace_back(p, p + f.prog.weights[w].logical_bytes);
                    any = true;
                }
            if (any) ls->push_back(l);
        }
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            if (spans[i].first < spans[i - 1].second) return false;
        return true;
    };

    RadBatch b{};
    b.n_tok = 128;
    st.set_ring(st.ring_full());
    bool ran_ahead = false;
    std::vector<int> ls;
    for (int pass = 0; pass < 3; ++pass) {
        CHECK(st.begin_pass(&b));
        const int n_ops = 1 + 2 * kL;
        for (int h = 0; h < n_ops; ++h) {
            bool resync = false;
            CHECK_OK(st.before_op(h, compute, &resync));
            CHECK(published(&ls));
            if (h >= 2 && h % 2 == 0) {
                const int l = (h - 2) / 2;            /* moe_l: the layer's first and last op */
                for (int k = 0; k < l; ++k)
                    for (rad_weight w : pw[(size_t)k]) CHECK(!in_ring(w));
                /* The stager's wait orders the op; the test drains the mover's stream to read
                 * the copies. */
                CHECK_OK(rad_stream_sync(m.transfer_stream()));
                for (rad_weight w : pw[(size_t)l]) {
                    CHECK(in_ring(w));
                    CHECK(std::memcmp(m.residency()->lookup(w)->ptr, home[w],
                                      (size_t)f.prog.weights[w].logical_bytes) == 0);
                }
                if (ls.size() > 2) ran_ahead = true;
            }
            CHECK_OK(st.after_op(h, compute));
        }
        CHECK_OK(st.end_pass(compute));
        for (int l = 0; l < kL; ++l)
            for (rad_weight w : pw[(size_t)l]) CHECK(m.residency()->lookup(w)->ptr == home[w]);
    }
    CHECK(ran_ahead);
    CHECK_EQ(m.stats().stage_overflow, (uint64_t)0);
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    rad_stream_destroy(compute);
}

/* tp8 loop D154 (lever FSA, fn4 stage_noyield + 8, DECODE round 124): a split pass's segments share one walk. Six layers, a ring of
 * 3.5 of the heaviest, the pass in three segments of two layers (ops [0, 5), [5, 9), [9, 13): embed + layers 0-1, 2-3, 4-5), each
 * its own begin_pass / end_pass under set_cont(7, more), an UNARMED pass (no ring) between them. Claims: (1) at every op the
 * layers published at copies do not overlap, and at a layer's first op every pooled unit of it is at a copy holding the pool's
 * bytes, every earlier layer home; (2) a segment's end leaves every pooled unit home (the layers it read retired, the ones staged
 * ahead HELD: hidden, has_held), so the unarmed pass between sees only pool addresses, and it neither withdraws nor copies;
 * (3) the next segment publishes the held layers at their copies again (before its first op) and the split pass copies each
 * layer ONCE (mover stage_layers 6), where today's per-segment rule (set_cont(0): every armed segment retires all at its end)
 * copies the layers it staged ahead again in the next segment; (4) the last segment (more false) leaves nothing held; (5)
 * another armed pass (id 8), a ring move, drop_held (with the compute stream's wait) each withdraw held places, every unit home;
 * (6) id 0 = today's rule exactly (no hold); (7) a split pass's segment arms below min_rows, no other pass does. Placement only: the
 * same bytes from a copy or in place. */
TEST(fsa_the_stager_holds_a_split_passes_ahead_layers_across_the_passes_between_its_segments) {
    Fixture f;
    const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {emb}, false);
    constexpr int kL = 6, kE = 8;
    std::vector<std::vector<rad_weight>> lw(kL);
    for (int l = 0; l < kL; ++l)
        for (int e = 0; e < kE; ++e)
            lw[(size_t)l].push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." +
                                             std::to_string(e) + ".weight", 1 * MiB,
                                             RAD_ACCESS_CONDITIONAL, l, e));
    for (int l = 0; l < kL; ++l) {
        f.op("attn" + std::to_string(l), {}, false);
        f.op("moe" + std::to_string(l), lw[(size_t)l], false);
    }
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = 16;
    cfg.host_pool_mib = 128;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    REQUIRE(plan.dynamic);

    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));

    std::vector<std::vector<rad_weight>> pw(kL);
    int64_t most = 0;
    const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT);
    for (int l = 0; l < kL; ++l) {
        for (rad_weight w : lw[(size_t)l])
            if (plan.weight[w].tier == Tier::HostPinned) pw[(size_t)l].push_back(w);
        REQUIRE(!pw[(size_t)l].empty());
        most = std::max(most, each * (int64_t)pw[(size_t)l].size());
    }
    std::vector<void*> home(f.prog.weights.size(), nullptr);
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w)
        home[w] = m.residency()->lookup(w)->ptr;

    const int64_t ring = most * 7 / 2 / (2 * RAD_ALIGN_UNIT) * (2 * RAD_ALIGN_UNIT);
    std::vector<char> region((size_t)(2 * ring));
    char* const low = region.data() + ring;   /* the ring's other place (lever SA's, at the span's shared level) */
    PrefillStager st;
    CHECK_OK(st.init(f.prog, plan, &m, region.data(), low, ring, 64));
    REQUIRE(st.enabled());
    REQUIRE(st.ring_bytes() == ring);

    auto in_place = [&](rad_weight w, const char* base) {
        const char* p = (const char*)m.residency()->lookup(w)->ptr;
        return p >= base && p < base + ring;
    };
    auto all_home = [&]() {
        for (int l = 0; l < kL; ++l)
            for (rad_weight w : pw[(size_t)l])
                if (m.residency()->lookup(w)->ptr != home[w]) return false;
        return true;
    };
    auto published = [&](const char* base, std::vector<int>* ls) {
        std::vector<std::pair<const char*, const char*>> spans;
        ls->clear();
        for (int l = 0; l < kL; ++l) {
            bool any = false;
            for (rad_weight w : pw[(size_t)l])
                if (in_place(w, base)) {
                    const char* p = (const char*)m.residency()->lookup(w)->ptr;
                    spans.emplace_back(p, p + f.prog.weights[w].logical_bytes);
                    any = true;
                }
            if (any) ls->push_back(l);
        }
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            if (spans[i].first < spans[i - 1].second) return false;
        return true;
    };
    const int seg_ops[4] = { 0, 5, 9, 13 };
    RadBatch b{};
    b.n_tok = 128;
    RadBatch d{};   /* a decode pass between the segments */
    d.n_tok = 8;
    bool held_seen = false;
    std::vector<int> ls;
    /* one segment's ops, the claims of (1) at each */
    auto run_seg = [&](int s, const char* base) {
        for (int h = seg_ops[s]; h < seg_ops[s + 1]; ++h) {
            bool resync = false;
            CHECK_OK(st.before_op(h, compute, &resync));
            CHECK(published(base, &ls));
            if (h >= 2 && h % 2 == 0) {
                const int l = (h - 2) / 2;
                for (int k = 0; k < l; ++k)
                    for (rad_weight w : pw[(size_t)k]) CHECK(!in_place(w, base));
                CHECK_OK(rad_stream_sync(m.transfer_stream()));
                for (rad_weight w : pw[(size_t)l]) {
                    CHECK(in_place(w, base));
                    CHECK(std::memcmp(m.residency()->lookup(w)->ptr, home[w], (size_t)f.prog.weights[w].logical_bytes) == 0);
                }
            }
            CHECK_OK(st.after_op(h, compute));
        }
    };
    /* the split pass under FSA (id 7), at the ring's place `base`, an unarmed pass after every segment but the last */
    auto split_pass = [&](char* ringp, int64_t id) {
        for (int s = 0; s < 3; ++s) {
            st.set_ring(ringp);
            st.set_cont(id, s < 2);
            CHECK(st.begin_pass(&b));
            run_seg(s, ringp);
            CHECK_OK(st.end_pass(compute));
            CHECK(all_home());                      /* (2): nothing published at a copy past a segment's end */
            if (s < 2 && id > 0) {
                held_seen = held_seen || st.has_held();
                st.set_ring(nullptr);
                st.set_cont(0, false);
                const int64_t ub = st.fsa_stats().unarmed_between;
                const uint64_t sl = m.stats().stage_layers;
                CHECK(!st.begin_pass(&d));          /* the pass between: unarmed, the held places untouched */
                CHECK(all_home());
                CHECK_EQ(st.fsa_stats().unarmed_between, ub + (st.has_held() ? 1 : 0));
                CHECK_EQ(m.stats().stage_layers, sl);
            }
        }
        CHECK(!st.has_held());                      /* (4) */
    };

    /* (3) FSA: each layer copied once over the three segments */
    const uint64_t s0 = m.stats().stage_layers;
    split_pass(low, 7);
    CHECK(held_seen);
    CHECK_EQ(m.stats().stage_layers, s0 + (uint64_t)kL);
    CHECK(st.fsa_stats().segs == 3);
    CHECK(st.fsa_stats().holds >= 1);
    CHECK_EQ(st.fsa_stats().resumed, st.fsa_stats().holds);
    CHECK(st.fsa_stats().resumed_units > 0);
    CHECK_EQ(st.fsa_stats().drop_other + st.fsa_stats().drop_rebase + st.fsa_stats().drop_level + st.fsa_stats().drop_loan,
             (int64_t)0);
    const uint64_t fsa_copies = m.stats().stage_layers - s0;

    /* (6) id 0, today's per-segment rule on the same segments: the layers staged ahead go home at each end and are copied again */
    const uint64_t s1 = m.stats().stage_layers;
    held_seen = false;
    const PrefillStager::FsaStats before = st.fsa_stats();
    split_pass(low, 0);
    CHECK(!held_seen);
    CHECK_EQ(st.fsa_stats().holds, before.holds);
    CHECK(m.stats().stage_layers - s1 > fsa_copies);
    std::printf("    FSA: a 6-layer split pass in 3 segments copies %llu layers held across the passes between, %llu without\n",
                (unsigned long long)fsa_copies, (unsigned long long)(m.stats().stage_layers - s1));

    /* (5) withdrawals: another armed pass (id 8) after a hold, a ring move, drop_held */
    auto hold_first = [&](char* ringp) {
        st.set_ring(ringp);
        st.set_cont(7, true);
        CHECK(st.begin_pass(&b));
        run_seg(0, ringp);
        CHECK_OK(st.end_pass(compute));
        CHECK(st.has_held());
        CHECK(all_home());
    };
    hold_first(low);
    {
        const int64_t dro = st.fsa_stats().drop_other;
        st.set_ring(low);
        st.set_cont(8, false);                       /* not the held pass's continuation */
        CHECK(st.begin_pass(&b));
        CHECK(!st.has_held());
        CHECK_EQ(st.fsa_stats().drop_other, dro + 1);
        CHECK(all_home());
        run_seg(0, low);                             /* starts over at layer 0 */
        CHECK_OK(st.end_pass(compute));
        CHECK(all_home());
    }
    hold_first(low);
    {
        const int64_t drr = st.fsa_stats().drop_rebase;
        st.set_ring(st.ring_full());                 /* the same id at the other place: a ring move */
        st.set_cont(7, false);
        CHECK(st.begin_pass(&b));
        CHECK(!st.has_held());
        CHECK_EQ(st.fsa_stats().drop_rebase, drr + 1);
        run_seg(0, st.ring_full());
        CHECK_OK(st.end_pass(compute));
        CHECK(all_home());
    }
    hold_first(low);
    {
        const int64_t drl = st.fsa_stats().drop_level, drn = st.fsa_stats().drop_loan;
        st.drop_held(compute, false);
        CHECK(!st.has_held());
        CHECK_EQ(st.fsa_stats().drop_level, drl + 1);
        st.drop_held(compute, true);                 /* nothing held: nothing counted */
        CHECK_EQ(st.fsa_stats().drop_loan, drn);
        CHECK(all_home());
        /* the next armed pass of the old id starts over: nothing held to resume */
        const int64_t rs = st.fsa_stats().resumed;
        st.set_ring(low);
        st.set_cont(7, false);
        CHECK(st.begin_pass(&b));
        CHECK_EQ(st.fsa_stats().resumed, rs);
        run_seg(0, low);
        CHECK_OK(st.end_pass(compute));
        CHECK(all_home());
    }
    hold_first(low);
    {
        const int64_t drn = st.fsa_stats().drop_loan;
        st.drop_held(nullptr, true);                 /* a loan of the region (Engine::arena_tick) */
        CHECK(!st.has_held());
        CHECK_EQ(st.fsa_stats().drop_loan, drn + 1);
    }
    /* a split pass's segment arms below the stager's size rule (the engine put its ring where no level lends it); any other pass
     * of those rows does not */
    {
        RadBatch sm{};
        sm.n_tok = 32;                               /* < min_rows 64 */
        st.set_ring(low);
        st.set_cont(0, false);
        CHECK(!st.begin_pass(&sm));
        st.set_ring(low);
        st.set_cont(9, false);
        CHECK(st.begin_pass(&sm));
        run_seg(0, low);
        CHECK_OK(st.end_pass(compute));
        CHECK(all_home());
        CHECK(!st.has_held());
    }
    CHECK_EQ(m.stats().stage_overflow, (uint64_t)0);
    const std::string t = st.fsa_text(0);
    CHECK(t.find("lever FSA, tp8 loop D154") != std::string::npos);
    std::printf("    %s\n", t.c_str());
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    rad_stream_destroy(compute);
}

/* tp8 loop D154 (lever FSA): the same claims over 400 random split passes -- 8 layers, a ring of 2.2 .. 4 heaviest layers, the
 * pass cut into random contiguous segments of 1 .. 3 layers, 0 .. 2 unarmed passes between segments, and now and then (each 1 in 8)
 * another armed pass at the same ring (a foreign id), a drop_held with the compute stream's wait, or a drop_held for a loan between
 * them. At every op of a segment the published copies are disjoint and every unit of a layer at its first op is at a copy holding the
 * pool's bytes, earlier layers home; after every segment's end and in every pass between, every unit is home; a split pass that saw
 * no withdrawal copies each layer once; nothing stays held after its last segment. */
TEST(fsa_random_segments_and_passes_between_keep_every_read_on_the_pools_bytes) {
    Fixture f;
    const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {emb}, false);
    constexpr int kL = 8, kE = 8;
    std::vector<std::vector<rad_weight>> lw(kL);
    for (int l = 0; l < kL; ++l)
        for (int e = 0; e < kE; ++e)
            lw[(size_t)l].push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." + std::to_string(e) + ".weight",
                                             1 * MiB, RAD_ACCESS_CONDITIONAL, l, e));
    for (int l = 0; l < kL; ++l) {
        f.op("attn" + std::to_string(l), {}, false);
        f.op("moe" + std::to_string(l), lw[(size_t)l], false);
    }
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = 20;
    cfg.host_pool_mib = 160;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    REQUIRE(plan.dynamic);
    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));
    std::vector<std::vector<rad_weight>> pw(kL);
    int64_t most = 0;
    const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT);
    for (int l = 0; l < kL; ++l) {
        for (rad_weight w : lw[(size_t)l])
            if (plan.weight[w].tier == Tier::HostPinned) pw[(size_t)l].push_back(w);
        REQUIRE(!pw[(size_t)l].empty());
        most = std::max(most, each * (int64_t)pw[(size_t)l].size());
    }
    std::vector<void*> home(f.prog.weights.size(), nullptr);
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w) home[w] = m.residency()->lookup(w)->ptr;
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    auto rnd = [&](int n) { rng = rng * 6364136223846793005ull + 1442695040888963407ull; return (int)((rng >> 33) % (uint64_t)n); };
    int64_t fails = 0, segs_run = 0, between_run = 0, withdrawals = 0, once_passes = 0, op_checks = 0;
    for (int ringq : { 22, 27, 33, 40 }) {   /* tenths of the heaviest layer */
        const int64_t ring = most * ringq / 10 / (2 * RAD_ALIGN_UNIT) * (2 * RAD_ALIGN_UNIT);
        std::vector<char> region((size_t)(2 * ring));
        char* const low = region.data() + ring;
        PrefillStager st;
        CHECK_OK(st.init(f.prog, plan, &m, region.data(), low, ring, 64));
        REQUIRE(st.enabled());
        auto in_low = [&](rad_weight w) {
            const char* p = (const char*)m.residency()->lookup(w)->ptr;
            return p >= low && p < low + ring;
        };
        auto all_home = [&]() {
            for (int l = 0; l < kL; ++l)
                for (rad_weight w : pw[(size_t)l])
                    if (m.residency()->lookup(w)->ptr != home[w]) return false;
            return true;
        };
        RadBatch b{};
        b.n_tok = 128;
        RadBatch d{};
        d.n_tok = 8;
        for (int pass = 0; pass < 100; ++pass) {
            const int64_t id = 1 + pass;
            std::vector<std::pair<int, int>> sg;   /* layer ranges */
            for (int a = 0; a < kL;) {
                const int n = std::min(kL - a, 1 + rnd(3));
                sg.emplace_back(a, a + n);
                a += n;
            }
            const uint64_t sl0 = m.stats().stage_layers;
            bool withdrawn = false;
            for (size_t k = 0; k < sg.size(); ++k) {
                st.set_ring(low);
                st.set_cont(id, k + 1 < sg.size());
                if (!st.begin_pass(&b)) ++fails;
                ++segs_run;
                const int h0 = k == 0 ? 0 : 1 + 2 * sg[k].first, h1 = 1 + 2 * sg[k].second;
                for (int h = h0; h < h1; ++h) {
                    bool resync = false;
                    CHECK_OK(st.before_op(h, compute, &resync));
                    std::vector<std::pair<const char*, const char*>> spans;
                    for (int l = 0; l < kL; ++l)
                        for (rad_weight w : pw[(size_t)l])
                            if (in_low(w)) {
                                const char* p = (const char*)m.residency()->lookup(w)->ptr;
                                spans.emplace_back(p, p + f.prog.weights[w].logical_bytes);
                            }
                    std::sort(spans.begin(), spans.end());
                    for (size_t i = 1; i < spans.size(); ++i)
                        if (spans[i].first < spans[i - 1].second) ++fails;
                    if (h >= 2 && h % 2 == 0) {
                        const int l = (h - 2) / 2;
                        for (int q = 0; q < l; ++q)
                            for (rad_weight w : pw[(size_t)q])
                                if (in_low(w)) ++fails;
                        CHECK_OK(rad_stream_sync(m.transfer_stream()));
                        for (rad_weight w : pw[(size_t)l]) {
                            ++op_checks;
                            if (!in_low(w) ||
                                std::memcmp(m.residency()->lookup(w)->ptr, home[w], (size_t)f.prog.weights[w].logical_bytes) != 0)
                                ++fails;
                        }
                    }
                    CHECK_OK(st.after_op(h, compute));
                }
                CHECK_OK(st.end_pass(compute));
                if (!all_home()) ++fails;
                if (k + 1 == sg.size()) break;
                /* between the segments */
                const int nb = rnd(3);
                for (int j = 0; j < nb; ++j) {
                    st.set_ring(nullptr);
                    st.set_cont(0, false);
                    if (st.begin_pass(&d)) ++fails;
                    ++between_run;
                    if (!all_home()) ++fails;
                }
                const int ev = rnd(8);
                if (ev == 0 && st.has_held()) {        /* another armed pass at the same ring: it withdraws the held places */
                    st.set_ring(low);
                    st.set_cont(100000 + id, false);
                    if (!st.begin_pass(&b)) ++fails;
                    if (st.has_held()) ++fails;
                    bool resync = false;
                    CHECK_OK(st.before_op(0, compute, &resync));
                    CHECK_OK(st.after_op(0, compute));
                    CHECK_OK(st.end_pass(compute));
                    if (!all_home()) ++fails;
                    withdrawn = true;
                    ++withdrawals;
                } else if (ev == 1 && st.has_held()) {
                    st.drop_held(compute, false);
                    withdrawn = true;
                    ++withdrawals;
                } else if (ev == 2 && st.has_held()) {
                    st.drop_held(nullptr, true);
                    withdrawn = true;
                    ++withdrawals;
                }
                if (!all_home()) ++fails;
            }
            if (st.has_held()) ++fails;
            if (!withdrawn) {
                ++once_passes;
                if (m.stats().stage_layers - sl0 != (uint64_t)kL) ++fails;
            }
            CHECK_OK(rad_stream_sync(m.transfer_stream()));
        }
    }
    CHECK_EQ(fails, (int64_t)0);
    CHECK(withdrawals > 0);
    CHECK(between_run > 0);
    CHECK_EQ(m.stats().stage_overflow, (uint64_t)0);
    std::printf("    FSA random: %lld segments, %lld passes between, %lld withdrawals, %lld split passes copied each layer once, %lld unit "
                "reads checked against the pool's bytes, %lld failures\n", (long long)segs_run, (long long)between_run,
                (long long)withdrawals, (long long)once_passes, (long long)op_checks, (long long)fails);
    rad_stream_destroy(compute);
}

/* tp8 loop D157 (lever FSA's fixes, DECODE round 126) -- the rig of the FSA tests: kL routed layers (attn_l, moe_l), the program's
 * LAST op `late` declared after them (no weights). START 65's follower stager lines: an armed split pass staged ONE layer in its
 * first segment (the pass's second routed layer, 'layer 11') and 0 in each later one. Its segments issue an op past their layers'
 * first, so the walk's first op found no layer (first_li_ -1): at moe0 the walk staged moe1 at once, and every later layer waited
 * on a pace gate of this pass that no walk start ever set. */
namespace {
struct D157Rig {
    static constexpr int kL = 6, kE = 8;
    Fixture f;
    std::vector<std::vector<rad_weight>> lw, pw;
    Plan plan;
    Mover m;
    RadStream compute = nullptr;
    std::vector<void*> home;
    int64_t most = 0;
    int late = 0;   /* the late op's handle */
    D157Rig() : lw(kL), pw(kL) {
        const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
        f.op("embed", {emb}, false);
        for (int l = 0; l < kL; ++l)
            for (int e = 0; e < kE; ++e)
                lw[(size_t)l].push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." + std::to_string(e) + ".weight",
                                                 1 * MiB, RAD_ACCESS_CONDITIONAL, l, e));
        for (int l = 0; l < kL; ++l) {
            f.op("attn" + std::to_string(l), {}, false);
            f.op("moe" + std::to_string(l), lw[(size_t)l], false);
        }
        f.op("late", {}, false);
        late = 1 + 2 * kL;
    }
    ~D157Rig() { if (compute) { rad_stream_sync(compute); rad_stream_destroy(compute); } }
    int build() {
        Config cfg = base_config();
        cfg.placement = "expert_tiered";
        cfg.vram_weights_mib = 16;
        cfg.host_pool_mib = 128;
        PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
        RAD_TRY(Planner(in).plan(&plan));
        if (!plan.dynamic) return RAD_E_STATE;
        MoverConfig mc;
        RAD_TRY(m.init(f.prog, plan, mc));
        RAD_TRY(rad_stream_create(&compute, 0));
        RAD_TRY(m.bind_compute_stream(compute));
        const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT);
        for (int l = 0; l < kL; ++l) {
            for (rad_weight w : lw[(size_t)l])
                if (plan.weight[w].tier == Tier::HostPinned) pw[(size_t)l].push_back(w);
            if (pw[(size_t)l].empty()) return RAD_E_STATE;
            most = std::max(most, each * (int64_t)pw[(size_t)l].size());
        }
        home.assign(f.prog.weights.size(), nullptr);
        for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w) home[w] = m.residency()->lookup(w)->ptr;
        return RAD_OK;
    }
    bool at(rad_weight w, const char* base, int64_t ring) {
        const char* p = (const char*)m.residency()->lookup(w)->ptr;
        return p >= base && p < base + ring;
    }
    bool layer_at_copies(int l, const char* base, int64_t ring) {
        for (rad_weight w : pw[(size_t)l])
            if (!at(w, base, ring) ||
                std::memcmp(m.residency()->lookup(w)->ptr, home[w], (size_t)f.prog.weights[w].logical_bytes) != 0)
                return false;
        return true;
    }
    bool all_home() {
        for (int l = 0; l < kL; ++l)
            for (rad_weight w : pw[(size_t)l])
                if (m.residency()->lookup(w)->ptr != home[w]) return false;
        return true;
    }
};
}  /* namespace */

/* (1) The walk of a split pass whose segments issue the late op first: set_seg_first(INT32_MIN) = today's walk (START 65's
 * pattern: segment 0 stages layer 1 only, later segments nothing; every unit home after each segment); set_seg_first(the
 * segment's first layer) = every layer at copies holding the pool's bytes at its first op, each layer copied once over the split
 * pass (the held places carry the next segment's layers across the unarmed pass between), and the segments whose walk start moved
 * counted; every unit home after each segment; nothing held after the last. A pass without set_cont ignores set_seg_first. */
TEST(d157_a_split_segment_walk_starts_at_its_first_layer_whatever_op_comes_first) {
    D157Rig r;
    CHECK_OK(r.build());
    REQUIRE(r.most > 0);
    constexpr int kL = D157Rig::kL;
    const int64_t ring = r.most * 7 / 2 / (2 * RAD_ALIGN_UNIT) * (2 * RAD_ALIGN_UNIT);
    std::vector<char> region((size_t)(2 * ring));
    char* const low = region.data() + ring;
    RadBatch b{};
    b.n_tok = 128;
    RadBatch d{};
    d.n_tok = 8;
    for (int fix = 0; fix < 2; ++fix) {
        PrefillStager st;
        CHECK_OK(st.init(r.f.prog, r.plan, &r.m, region.data(), low, ring, 64));
        REQUIRE(st.enabled());
        const uint64_t sl0 = r.m.stats().stage_layers;
        std::vector<int> staged_at_first(kL, 0);
        const std::pair<int, int> sg[3] = { {0, 2}, {2, 4}, {4, 6} };
        for (int k = 0; k < 3; ++k) {
            st.set_ring(low);
            st.set_cont(7, k < 2);
            st.set_seg_first(fix ? sg[k].first : INT32_MIN);
            CHECK(st.begin_pass(&b));
            std::vector<int> ops{ r.late };   /* the segment's first op: past its layers' (the follower's form) */
            if (k == 0) ops.push_back(0);
            for (int l = sg[k].first; l < sg[k].second; ++l) { ops.push_back(1 + 2 * l); ops.push_back(2 + 2 * l); }
            for (int h : ops) {
                bool resync = false;
                CHECK_OK(st.before_op(h, r.compute, &resync));
                if (h >= 2 && h < r.late && h % 2 == 0) {
                    const int l = (h - 2) / 2;
                    CHECK_OK(rad_stream_sync(r.m.transfer_stream()));
                    staged_at_first[(size_t)l] = r.layer_at_copies(l, low, ring) ? 1 : 0;
                }
                CHECK_OK(st.after_op(h, r.compute));
            }
            CHECK_OK(st.end_pass(r.compute));
            CHECK(r.all_home());
            if (k < 2) {   /* a decode pass between the segments: unarmed, every unit home */
                st.set_ring(nullptr);
                st.set_cont(0, false);
                st.set_seg_first(INT32_MIN);
                CHECK(!st.begin_pass(&d));
                CHECK(r.all_home());
            }
        }
        CHECK(!st.has_held());
        const uint64_t copied = r.m.stats().stage_layers - sl0;
        int n_at = 0;
        for (int l = 0; l < kL; ++l) n_at += staged_at_first[(size_t)l];
        if (!fix) {
            /* today's walk, START 65's lines: layer 1 alone (segment 0), none after */
            CHECK_EQ(copied, (uint64_t)1);
            CHECK_EQ(n_at, 1);
            CHECK_EQ(staged_at_first[1], 1);
            CHECK_EQ(st.fsa_stats().seg_starts, (int64_t)0);
        } else {
            CHECK_EQ(n_at, kL);                 /* every layer read from copies holding the pool's bytes */
            CHECK_EQ(copied, (uint64_t)kL);     /* each copied once over the split pass */
            CHECK_EQ(st.fsa_stats().seg_starts, (int64_t)3);
            CHECK(st.fsa_stats().holds > 0);    /* the next segment's layers held across the pass between */
            CHECK_EQ(st.fsa_stats().resumed, st.fsa_stats().holds);
        }
        std::printf("    D157 walk %s: %llu layers copied, %d of %d read from copies; %s\n", fix ? "with set_seg_first" : "today",
                    (unsigned long long)copied, n_at, kL, st.fsa_text(0).c_str());
        /* a whole pass (no set_cont) ignores set_seg_first: its walk starts at its first op's layer */
        st.set_ring(low);
        st.set_cont(0, false);
        st.set_seg_first(3);
        CHECK(st.begin_pass(&b));
        const int64_t s0 = st.fsa_stats().seg_starts;
        for (int h = 0; h < r.late; ++h) {
            bool resync = false;
            CHECK_OK(st.before_op(h, r.compute, &resync));
            if (h == 2) {
                CHECK_OK(rad_stream_sync(r.m.transfer_stream()));
                CHECK(r.layer_at_copies(0, low, ring));
            }
            CHECK_OK(st.after_op(h, r.compute));
        }
        CHECK_OK(st.end_pass(r.compute));
        CHECK_EQ(st.fsa_stats().seg_starts, s0);
        CHECK(r.all_home());
        CHECK_OK(rad_stream_sync(r.m.transfer_stream()));
    }
}

/* (2) The ring's place written by an unarmed pass: the follower's MIXED (or FEL) full-plan pass is not armed, and its buffers reach
 * lever SA's place, where the last armed split segment left the ring. Today the next armed segment there issues its first layer's
 * copies behind nothing but the places they lap, so they can land while that pass still computes there. The compute stream here
 * runs a long op and then that pass's write (a memset of the place) right before the armed segment; the segment's first copies
 * go out after both are queued. With note_written(low) (Engine::fol_arena_step under the switch) the segment moves the ring in
 * place (a counted stale move): its copies wait for the compute stream (the write's event has passed when they are done) and the
 * layer is read from copies holding the pool's bytes. Without it (today), the run says whether the copies landed before the write
 * (the race; timing, so printed, not checked). A note for a place the ring is not at changes nothing; a pass armed elsewhere
 * clears the mark. */
TEST(d157_an_unarmed_pass_that_wrote_the_low_place_orders_the_next_armed_segments_copies) {
    D157Rig r;
    CHECK_OK(r.build());
    REQUIRE(r.most > 0);
    const int64_t ring = r.most * 7 / 2 / (2 * RAD_ALIGN_UNIT) * (2 * RAD_ALIGN_UNIT);
    char* const region = (char*)rad_dev_alloc(2 * ring, RAD_MEM_DEVICE);
    REQUIRE(region != nullptr);
    char* const low = region + ring;
    constexpr int64_t kBig = 256 * MiB;   /* the long op ahead of the write: tens of ms on the host backend */
    void* big_a = rad_dev_alloc(kBig, RAD_MEM_DEVICE);
    void* big_b = rad_dev_alloc(kBig, RAD_MEM_DEVICE);
    REQUIRE(big_a && big_b);
    RadEvent wrote = nullptr, copies = nullptr;
    CHECK_OK(rad_event_create(&wrote));
    CHECK_OK(rad_event_create(&copies));
    RadBatch b{};
    b.n_tok = 128;
    RadBatch d{};
    d.n_tok = 8;
    int raced_today = 0;
    for (int fix = 0; fix < 2; ++fix) {
        PrefillStager st;
        CHECK_OK(st.init(r.f.prog, r.plan, &r.m, region, low, ring, 64));
        REQUIRE(st.enabled());
        /* split pass 1: one armed segment at low over every layer (its first op the layer's own), the ring left at low */
        st.set_ring(low);
        st.set_cont(1, false);
        st.set_seg_first(0);
        CHECK(st.begin_pass(&b));
        for (int h = 0; h < r.late; ++h) {
            bool resync = false;
            CHECK_OK(st.before_op(h, r.compute, &resync));
            CHECK_OK(st.after_op(h, r.compute));
        }
        CHECK_OK(st.end_pass(r.compute));
        CHECK_OK(rad_stream_sync(r.compute));
        CHECK_OK(rad_stream_sync(r.m.transfer_stream()));
        /* a note for the other place changes nothing */
        st.note_written(region);
        CHECK(!st.place_stale());
        /* the unarmed full-plan pass: begin_pass (no ring), a long op, then its write over the place */
        st.set_ring(nullptr);
        st.set_cont(0, false);
        st.set_seg_first(INT32_MIN);
        CHECK(!st.begin_pass(&d));
        if (fix) st.note_written(low);
        CHECK_EQ(st.place_stale(), fix == 1);
        CHECK_OK(rad_memcpy_async(big_a, big_b, kBig, r.compute));
        CHECK_OK(rad_memset_async(low, 0xEE, ring, r.compute));
        CHECK_OK(rad_event_record(wrote, r.compute));
        /* split pass 2's first segment at low */
        const int64_t mv0 = st.fsa_stats().stale_moves;
        st.set_ring(low);
        st.set_cont(2, false);
        st.set_seg_first(0);
        CHECK(st.begin_pass(&b));
        bool resync = false;
        CHECK_OK(st.before_op(0, r.compute, &resync));   /* the walk's start: layer 0's copies go out */
        CHECK_OK(rad_event_record(copies, r.m.transfer_stream()));
        CHECK_OK(rad_event_sync(copies));
        const int wrote_first = rad_event_query(wrote);
        CHECK_OK(st.after_op(0, r.compute));
        CHECK_OK(st.before_op(1, r.compute, &resync));
        CHECK_OK(st.after_op(1, r.compute));
        CHECK_OK(st.before_op(2, r.compute, &resync));   /* moe0: its first op waits on its copies */
        CHECK_OK(rad_stream_sync(r.compute));
        CHECK_OK(rad_stream_sync(r.m.transfer_stream()));
        const bool ok = r.layer_at_copies(0, low, ring);
        if (fix) {
            CHECK_EQ(wrote_first, 1);   /* the copies were behind the write */
            CHECK(ok);
            CHECK_EQ(st.fsa_stats().stale_moves, mv0 + 1);
            CHECK(!st.place_stale());
        } else {
            raced_today = ok ? 0 : 1;
            CHECK_EQ(st.fsa_stats().stale_moves, mv0);
        }
        std::printf("    D157 stale place %s: the write %s when the copies were done; layer 0 at copies holding the pool's bytes: %s\n",
                    fix ? "noted" : "today", wrote_first == 1 ? "had passed" : "had NOT passed", ok ? "yes" : "NO (overwritten)");
        CHECK_OK(st.after_op(2, r.compute));
        for (int h = 3; h < r.late; ++h) {
            CHECK_OK(st.before_op(h, r.compute, &resync));
            CHECK_OK(st.after_op(h, r.compute));
        }
        CHECK_OK(st.end_pass(r.compute));
        CHECK(r.all_home());
        /* a mark is cleared by a pass armed at the other place (its ring move orders everything) */
        st.set_ring(nullptr);
        CHECK(!st.begin_pass(&d));
        st.note_written(low);
        CHECK(st.place_stale());
        st.set_ring(region);
        st.set_cont(0, false);
        CHECK(st.begin_pass(&b));
        CHECK_OK(st.before_op(0, r.compute, &resync));
        CHECK(!st.place_stale());
        for (int h = 0; h < r.late; ++h) {
            if (h > 0) CHECK_OK(st.before_op(h, r.compute, &resync));
            CHECK_OK(st.after_op(h, r.compute));
        }
        CHECK_OK(st.end_pass(r.compute));
        CHECK_OK(rad_stream_sync(r.compute));
        CHECK_OK(rad_stream_sync(r.m.transfer_stream()));
        CHECK(r.all_home());
    }
    std::printf("    D157 stale place: today's copies landed before the write (the race seen) %d of 1\n", raced_today);
    rad_event_destroy(wrote);
    rad_event_destroy(copies);
    rad_dev_free(big_a, RAD_MEM_DEVICE);
    rad_dev_free(big_b, RAD_MEM_DEVICE);
    rad_dev_free(region, RAD_MEM_DEVICE);
}

/* (3) COORDINATOR 01:13 (2), the shared lend path under a HOSTILE arena (KSL's form, tp8 loop D138), lever FSA off and on: one
 * device allocation laid out as the follower's activation arena at --pp-cut 10,31 (RADIANCE_STAGE_SPAN=0): levels dec / span /
 * full with buffers [0, e), lever SA's place `low` right above the span level's buffers, the full plan's buffers reaching into it,
 * the full plan's ring `region` above them; the arena's loan (Mover::kLendArena) lends from the top down: dec / span everything above
 * their buffers (the span level lends SA's place too), SA's allowance what is above `low`'s ring, the full plan nothing. The
 * follower's rules as Engine::fol_arena_step / arena_tick run them (the loan cut first, the ring, set_cont / set_seg_first, the
 * note; the tick's regrow with FSA's hold) over rounds of: decode passes with regrows and the dispatch's fills of the lent slots;
 * a lone full-plan pass armed at `region`; a BG newcomer's split pass at the span level (FSA on: every segment armed at `low`,
 * decode passes between); a MIXED full-plan pass in segments (unarmed); the tick. After EVERY pass the pass's buffers [0, e) are
 * overwritten (0xA5) and every arena byte that neither the loan covers nor a published unit holds is overwritten (0x5A); then
 * every unit's bytes at the address its weights are published at must be the pool's, and no two units may share a byte. A unit
 * left published in a reclaimed slot, a staged copy in a lent slot or in a pass's buffers fails it. */
TEST(d157_fal_and_fsa_lend_reclaim_under_a_hostile_arena_keep_every_published_unit_on_its_bytes) {
    constexpr int kL = 8, kE = 8;   /* more pooled units than lent slots: the rest are staged */
    /* arm 2: FSA with its segments' loan NOT cut to SA's allowance (the rule broken on purpose): the test must see it */
    for (int arm = 0; arm < 3; ++arm) {
        const int fsa_on = arm >= 1 ? 1 : 0;
        const bool broken = arm == 2;
        Fixture f;
        const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
        f.op("embed", {emb}, false);
        std::vector<std::vector<rad_weight>> lw(kL);
        for (int l = 0; l < kL; ++l)
            for (int e = 0; e < kE; ++e)
                lw[(size_t)l].push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." + std::to_string(e) + ".weight",
                                                 1 * MiB, RAD_ACCESS_CONDITIONAL, l, e));
        for (int l = 0; l < kL; ++l) {
            f.op("attn" + std::to_string(l), {}, false);
            f.op("moe" + std::to_string(l), lw[(size_t)l], false);
        }
        f.op("late", {}, false);
        const int late = 1 + 2 * kL;
        Config cfg = base_config();
        cfg.placement = "expert_tiered";
        cfg.vram_weights_mib = 20;
        cfg.host_pool_mib = 64;
        std::vector<RadFileProfile> prof;
        for (int l = 0; l < kL; ++l)
            for (int e = 0; e < kE; ++e) prof.push_back(RadFileProfile{l, e, 0.1f - 0.01f * (float)e, 0.0f});
        Plan plan;
        PlannerInput in{&f.prog, &cfg, 0, 1, prof.data(), (int64_t)prof.size()};
        CHECK_OK(Planner(in).plan(&plan));
        REQUIRE(plan.dynamic);
        HeatEngine h;
        HeatParams hp;
        CHECK_OK(h.init(plan, hp));
        Mover m;
        MoverConfig mc;
        mc.turnover_slots = 0;
        CHECK_OK(m.init(f.prog, plan, mc));
        RadStream compute = nullptr;
        CHECK_OK(rad_stream_create(&compute, 0));
        CHECK_OK(m.bind_compute_stream(compute));
        ComputeWork work;
        /* every unit's own bytes, written at its address now */
        std::vector<int32_t> units;
        std::vector<std::vector<uint8_t>> want(plan.units.size());
        auto addr = [&](int32_t u) {
            const MoveUnit& mu = plan.units[(size_t)u];
            return (char*)m.residency()->lookup(mu.weights.front())->ptr - mu.offset.front();
        };
        for (int32_t u = 0; u < (int32_t)plan.units.size(); ++u) {
            const MoveUnit& mu = plan.units[(size_t)u];
            if (mu.expert < 0) continue;
            units.push_back(u);
            want[(size_t)u].resize((size_t)mu.bytes);
            for (size_t i = 0; i < want[(size_t)u].size(); ++i) want[(size_t)u][i] = (uint8_t)(u * 37 + i * 11 + (i >> 13));
            CHECK_OK(rad_memcpy_async(addr(u), want[(size_t)u].data(), mu.bytes, compute));
        }
        CHECK_OK(rad_stream_sync(compute));
        /* the layers' pooled bytes size the ring */
        int64_t most = 0;
        for (int l = 0; l < kL; ++l) {
            int64_t b = 0;
            for (int32_t u : units)
                if (plan.units[(size_t)u].layer == l && h.tier(u) != Tier::VRAM) b += align_up(plan.units[(size_t)u].bytes, RAD_ALIGN_UNIT);
            most = std::max(most, b);
        }
        REQUIRE(most > 0);
        const int64_t U = (int64_t)MiB;
        const int64_t R = (most * 5 / 2 + 2 * RAD_ALIGN_UNIT - 1) / (2 * RAD_ALIGN_UNIT) * (2 * RAD_ALIGN_UNIT);
        const int64_t e_dec = 2 * U, e_span = 6 * U, sa_off = e_span;
        const int64_t e_full = (sa_off + R / 2 + U - 1) / U * U;   /* the full plan's buffers reach into SA's place */
        const int64_t stage_off = e_full;
        const int64_t A = stage_off + R;
        char* const arena = (char*)rad_dev_alloc(A, RAD_MEM_DEVICE);
        REQUIRE(arena != nullptr);
        char* const low = arena + sa_off;
        char* const region = arena + stage_off;
        enum { kDec = 0, kSpan = 1, kFull = 2 };
        const int64_t ends[3] = { e_dec, e_span, e_full };
        const int64_t lent[3] = { A - e_dec, A - e_span, 0 };
        const int64_t lent_sa = A - (sa_off + R);
        LoanStrip strip;
        strip.top = arena + A;
        strip.bytes = lent[kDec];
        strip.unit_bytes = 1;
        strip.unit_tokens = 1;
        CHECK_OK(m.lend_from(Mover::kLendArena, { strip }));
        REQUIRE(m.flex_capacity() > 0);
        PrefillStager st;
        CHECK_OK(st.init(f.prog, plan, &m, region, low, R, 64));
        REQUIRE(st.enabled());

        int64_t fails = 0, passes = 0, units_checked = 0, armed_low = 0, reclaims = 0, fills0 = 0, notes = 0;
        const uint64_t f00 = m.lent_stats().fills[Mover::kLendArena];
        int d = 0;
        uint64_t fsa_last = 0, clock = 0;   /* FSA's hold: within 3 ticks of the last armed segment */
        int floor_level = kDec;
        /* Engine::fol_arena_step's rule for one pass (or segment) */
        auto step = [&](int level, int64_t fsa_id, bool more, int32_t seg_first, bool lone_whole) {
            const bool fsa = fsa_id > 0 && level == kSpan;
            const int64_t allow = fsa && !broken ? std::min(lent[level], lent_sa) : lent[level];
            if (m.loan(Mover::kLendArena) > allow || m.loan_held(Mover::kLendArena) > allow) {
                if (level > kSpan && st.has_held()) st.drop_held(compute, false);
                CHECK_OK(m.reclaim(Mover::kLendArena, allow, &h));
                ++reclaims;
            } else if (level > kSpan && st.has_held()) {
                st.drop_held(compute, false);
            }
            char* const ring = fsa ? low : lone_whole && level == kFull ? region : nullptr;
            st.set_ring(ring);
            st.set_short(fsa, 0);
            st.set_full(level == kFull && ring != nullptr, 0, false);
            st.set_next_prefill(false);
            st.set_cont(fsa ? fsa_id : 0, fsa && more);
            st.set_seg_first(fsa ? seg_first : INT32_MIN);
            if (fsa_on && level == kFull && ring != low) { st.note_written(low); ++notes; }
            if (fsa) { fsa_last = clock; ++armed_low; }
            if (level > floor_level) floor_level = level;
        };
        /* Engine::arena_tick: the floor's loan, FSA's hold */
        auto tick = [&]() {
            ++clock;
            int64_t want_loan = lent[floor_level];
            if (fsa_on && !broken && fsa_last > 0 && clock - fsa_last <= 3) want_loan = std::min(want_loan, lent_sa);
            if (want_loan > m.loan(Mover::kLendArena)) {
                if (st.has_held()) st.drop_held(nullptr, true);
                CHECK_OK(m.set_loan(Mover::kLendArena, want_loan));
            }
            if (clock % 2 == 0) floor_level = kDec;   /* the hold expires */
        };
        /* After a pass: every unit published inside the arena is in a lent slot the loan covers (no ring copy outlives its pass,
         * none sits in a reclaimed slot); no two units share a byte; then the pass's buffers [0, e) and every byte above them that
         * neither the loan nor a ring covers are overwritten, and every unit must read its own bytes where it is published. */
        auto hostile = [&](int level) {
            CHECK_OK(rad_stream_sync(compute));
            CHECK_OK(rad_stream_sync(m.transfer_stream()));
            const int64_t lent_from = A - m.loan(Mover::kLendArena);
            std::vector<std::pair<char*, char*>> held;
            for (int32_t u : units) {
                char* p = addr(u);
                if (p < arena || p >= arena + A) continue;
                char* const e = p + plan.units[(size_t)u].bytes;
                if (p < arena + lent_from || e > arena + A) ++fails;
                held.emplace_back(p, e);
            }
            std::sort(held.begin(), held.end());
            for (size_t i = 1; i < held.size(); ++i)
                if (held[i].first < held[i - 1].second) ++fails;
            std::memset(arena, 0xA5, (size_t)ends[level]);
            /* above the buffers: nobody's bytes but the rings' (the stager's own) and the loan's */
            const std::pair<int64_t, int64_t> keep[2] = { { sa_off, sa_off + R }, { stage_off, stage_off + R } };
            for (int64_t b = ends[level]; b < lent_from;) {
                int64_t e = lent_from;
                bool in_keep = false;
                for (const auto& k : keep) {
                    if (b >= k.first && b < k.second) { in_keep = true; e = std::min(e, k.second); }
                    else if (k.first > b) e = std::min(e, k.first);
                }
                if (!in_keep) std::memset(arena + b, 0x5A, (size_t)(e - b));
                b = e;
            }
            for (int32_t u : units) {
                ++units_checked;
                if (std::memcmp(addr(u), want[(size_t)u].data(), want[(size_t)u].size()) != 0) ++fails;
            }
            ++passes;
        };
        auto dispatch = [&]() {
            CHECK_OK(m.begin_dispatch(d++, &h));
            work.run(compute);
            CHECK_OK(m.balance(&h));
        };
        RadBatch bd{}, bs{}, bf{};
        bd.n_tok = 8;
        bs.n_tok = 128;
        bf.n_tok = 256;
        auto ops_of = [&](int a, int z, bool first) {
            std::vector<int> ops{ late };
            if (first) ops.push_back(0);
            for (int l = a; l < z; ++l) { ops.push_back(1 + 2 * l); ops.push_back(2 + 2 * l); }
            return ops;
        };
        auto run = [&](const RadBatch& b, const std::vector<int>& ops) {
            const bool armed = st.begin_pass(&b);
            for (int hh : ops) {
                if (!armed) continue;
                bool resync = false;
                CHECK_OK(st.before_op(hh, compute, &resync));
                CHECK_OK(st.after_op(hh, compute));
            }
            if (armed) CHECK_OK(st.end_pass(compute));
            dispatch();
            return armed;
        };
        auto decode = [&]() {
            step(kDec, 0, false, INT32_MIN, false);
            run(bd, ops_of(0, kL, true));
            hostile(kDec);
        };
        for (int round = 0; round < 12; ++round) {
            for (int j = 0; j < 3; ++j) { decode(); tick(); dispatch(); hostile(kDec); }
            if (round == 0) fills0 = (int64_t)(m.lent_stats().fills[Mover::kLendArena] - f00);
            /* a BG newcomer's split pass at the span level right after a decode stretch (the loan at the decode level's, its lent
             * slots filled), decode passes (with the dispatch's fills) between its segments */
            const int64_t id = 1 + round;
            const std::pair<int, int> sg[2] = { {0, kL / 2}, {kL / 2, kL} };
            for (int k = 0; k < 2; ++k) {
                step(kSpan, fsa_on ? id : 0, k == 0, sg[k].first, false);
                const bool armed = run(bs, ops_of(sg[k].first, sg[k].second, k == 0));
                if (armed != (fsa_on == 1)) ++fails;
                hostile(kSpan);
                if (k == 0) { decode(); dispatch(); hostile(kDec); }
            }
            if (st.has_held()) ++fails;
            tick();
            dispatch();
            hostile(kDec);
            /* a lone full-plan pass, armed at the region; a decode stretch; another newcomer (the ring back at `low`) */
            step(kFull, 0, false, INT32_MIN, true);
            if (!run(bf, ops_of(0, kL, true))) ++fails;
            hostile(kFull);
            tick();
            for (int j = 0; j < 2; ++j) { decode(); tick(); dispatch(); hostile(kDec); }
            for (int k = 0; k < 2; ++k) {
                step(kSpan, fsa_on ? 200 + id : 0, k == 0, sg[k].first, false);
                run(bs, ops_of(sg[k].first, sg[k].second, k == 0));
                hostile(kSpan);
                if (k == 0) { decode(); dispatch(); hostile(kDec); }
            }
            /* a MIXED full-plan pass in segments: unarmed */
            for (int k = 0; k < 2; ++k) {
                step(kFull, 0, false, INT32_MIN, false);
                if (run(bf, ops_of(sg[k].first, sg[k].second, k == 0))) ++fails;
                hostile(kFull);
            }
            tick();
            /* the next newcomer right behind it (FSA: armed at `low` behind the noted write) */
            for (int k = 0; k < 2; ++k) {
                step(kSpan, fsa_on ? 100 + id : 0, k == 0, sg[k].first, false);
                run(bs, ops_of(sg[k].first, sg[k].second, k == 0));
                hostile(kSpan);
            }
            tick();
        }
        if (broken) {
            CHECK(fails > 0);         /* staged copies over lent slots holding units: seen */
        } else {
            CHECK_EQ(fails, (int64_t)0);
        }
        CHECK(fills0 > 0);            /* the lent slots held units */
        CHECK(reclaims > 0);
        if (fsa_on) {
            CHECK(armed_low > 0);
            CHECK(st.fsa_stats().stale_moves > 0);   /* the newcomer behind the MIXED pass moved the ring in place */
            CHECK(st.fsa_stats().seg_starts > 0);
        }
        std::printf("    D157 hostile arena, FSA %s: %lld passes, %lld unit reads on their bytes, %lld reclaims, %lld lent-slot fills, "
                    "%lld segments armed at SA's place, %lld notes, %lld stale moves, %lld failures\n",
                    broken ? "on, loan NOT cut (broken on purpose)" : fsa_on ? "on" : "off",
                    (long long)passes, (long long)units_checked, (long long)reclaims,
                    (long long)(m.lent_stats().fills[Mover::kLendArena] - f00), (long long)armed_low, (long long)notes,
                    (long long)st.fsa_stats().stale_moves, (long long)fails);
        CHECK_OK(rad_stream_sync(compute));
        CHECK_OK(rad_stream_sync(m.transfer_stream()));
        rad_stream_destroy(compute);
        compute = nullptr;
        rad_dev_free(arena, RAD_MEM_DEVICE);
    }
}

/* The next step's first layers and the draft head. Six trunk layers plus a declared draft head's
 * seventh, which is never staged. When the next step continues with a prompt, a pass's end stages
 * the next trunk pass's first PrefillStager::lead() layers; a draft pass in between neither arms
 * nor touches them; the next armed trunk pass reads them in place, holding the pool's bytes; and a
 * trunk pass that does not arm returns them home before resolving anything. */
TEST(the_stager_stages_the_next_steps_first_layers_and_never_the_draft_head) {
    Fixture f;
    const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {emb}, false);
    constexpr int kL = 7, kE = 8;                   /* layer 6 is the draft head's */
    std::vector<std::vector<rad_weight>> lw(kL);
    for (int l = 0; l < kL; ++l)
        for (int e = 0; e < kE; ++e)
            lw[(size_t)l].push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." +
                                             std::to_string(e) + ".weight", 1 * MiB,
                                             RAD_ACCESS_CONDITIONAL, l, e));
    for (int l = 0; l < kL; ++l) {
        f.op("attn" + std::to_string(l), {}, false);
        f.op("moe" + std::to_string(l), lw[(size_t)l], false);
    }
    f.prog.drafter.kind = RAD_DRAFT_SERIAL;
    f.prog.meta.n_layers = kL - 1;
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = 16;
    cfg.host_pool_mib = 128;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    REQUIRE(plan.dynamic);

    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));

    std::vector<std::vector<rad_weight>> pw(kL);
    int64_t most = 0;
    const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT);
    for (int l = 0; l < kL; ++l) {
        for (rad_weight w : lw[(size_t)l])
            if (plan.weight[w].tier == Tier::HostPinned) pw[(size_t)l].push_back(w);
        most = std::max(most, each * (int64_t)pw[(size_t)l].size());
    }
    REQUIRE(most > 0);
    for (int l = 0; l < kL; ++l) REQUIRE(!pw[(size_t)l].empty());
    std::vector<void*> home(f.prog.weights.size(), nullptr);
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w)
        home[w] = m.residency()->lookup(w)->ptr;

    /* Room for every trunk layer at once, so what the ring holds is set by pacing, not size. */
    const int64_t ring = most * 8 / (2 * RAD_ALIGN_UNIT) * (2 * RAD_ALIGN_UNIT);
    std::vector<char> region((size_t)ring);
    PrefillStager st;
    CHECK_OK(st.init(f.prog, plan, &m, region.data(), nullptr, ring, 64));
    REQUIRE(st.enabled());
    CHECK_EQ(st.n_layers(), (size_t)(kL - 1));
    const int lead = (int)PrefillStager::lead();
    REQUIRE(lead >= 1 && lead < kL - 1);

    auto in_ring = [&](int l) {
        for (rad_weight w : pw[(size_t)l]) {
            const char* p = (const char*)m.residency()->lookup(w)->ptr;
            if (p < region.data() || p >= region.data() + ring) return false;
        }
        return true;
    };
    auto at_home = [&](int l) {
        for (rad_weight w : pw[(size_t)l]) if (m.residency()->lookup(w)->ptr != home[w]) return false;
        return true;
    };
    auto copies_hold_the_pool = [&](int l) {
        CHECK_OK(rad_stream_sync(m.transfer_stream()));
        for (rad_weight w : pw[(size_t)l])
            if (std::memcmp(m.residency()->lookup(w)->ptr, home[w],
                            (size_t)f.prog.weights[w].logical_bytes) != 0) return false;
        return true;
    };
    /* A whole trunk pass, checking at each layer's MoE that it reads copies and that the head's
     * layer stays home. */
    const int n_ops = 1 + 2 * (kL - 1);
    auto run_pass = [&]() {
        for (int h = 0; h < n_ops; ++h) {
            bool resync = false;
            CHECK_OK(st.before_op(h, compute, &resync));
            if (h >= 2 && h % 2 == 0) {
                const int l = (h - 2) / 2;
                CHECK(in_ring(l));
                CHECK(copies_hold_the_pool(l));
            }
            CHECK(at_home(kL - 1));
            CHECK_OK(st.after_op(h, compute));
        }
    };

    RadBatch b{};
    b.n_tok = 128;
    st.set_ring(st.ring_full());

    /* No next step: the end leaves everything home. staged() is read after the pass ends, so it
     * outlives end_pass. */
    CHECK(!st.staged());
    st.set_next_prefill(false);
    CHECK(st.begin_pass(&b));
    run_pass();
    CHECK_OK(st.end_pass(compute));
    CHECK(st.staged());
    for (int l = 0; l < kL; ++l) CHECK(at_home(l));

    /* The next step continues: the first `lead` layers go out at the end. */
    st.set_next_prefill(true);
    CHECK(st.begin_pass(&b));
    run_pass();
    CHECK_OK(st.end_pass(compute));
    for (int l = 0; l < kL; ++l) CHECK(l < lead ? in_ring(l) : at_home(l));
    for (int l = 0; l < lead; ++l) CHECK(copies_hold_the_pool(l));

    /* A draft pass neither arms nor returns them, and leaves staged() as the trunk pass set it. */
    RadBatch d = b;
    d.draft_pass = -1;
    CHECK(!st.begin_pass(&d));
    CHECK(st.staged());
    for (int l = 0; l < lead; ++l) CHECK(in_ring(l));

    /* The next armed trunk pass reads them in place and does not restage them at its first op. */
    const uint64_t layers_before = m.stats().stage_layers;
    st.set_next_prefill(true);
    CHECK(st.begin_pass(&b));
    {
        bool resync = false;
        CHECK_OK(st.before_op(0, compute, &resync));
        CHECK_EQ(m.stats().stage_layers, layers_before);
        CHECK_OK(st.after_op(0, compute));
    }
    for (int h = 1; h < n_ops; ++h) {
        bool resync = false;
        CHECK_OK(st.before_op(h, compute, &resync));
        if (h >= 2 && h % 2 == 0) {
            const int l = (h - 2) / 2;
            CHECK(in_ring(l));
            CHECK(copies_hold_the_pool(l));
        }
        CHECK_OK(st.after_op(h, compute));
    }
    CHECK_OK(st.end_pass(compute));
    for (int l = 0; l < kL; ++l) CHECK(l < lead ? in_ring(l) : at_home(l));

    /* A trunk pass too small to arm returns everything home before resolving a table. */
    b.n_tok = 8;
    CHECK(!st.begin_pass(&b));
    CHECK(!st.staged());
    for (int l = 0; l < kL; ++l) CHECK(at_home(l));
    CHECK_EQ(m.stats().stage_overflow, (uint64_t)0);
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    rad_stream_destroy(compute);
}

/* Lever EKP (tp8 loop D148, DECODE round 120): with set_keep_early(1) the next step's first layers a pass's end staged
 * stay in the ring across unarmed trunk passes -- published home there, so nothing those passes issue reads the copies --
 * and the next armed pass at the same ring finds them published at the copies at begin_pass and adopts them at its first
 * op without copying them again; the copies still hold the pool's bytes. drop_early() (the loan's) and an armed pass that
 * does not start at the first routed layer withdraw them; mode 0 withdraws them at the first unarmed pass, as today. */
TEST(ekp_the_stager_keeps_the_early_layers_across_unarmed_passes) {
    Fixture f;
    const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {emb}, false);
    constexpr int kL = 7, kE = 8;                   /* layer 6 is the draft head's */
    std::vector<std::vector<rad_weight>> lw(kL);
    for (int l = 0; l < kL; ++l)
        for (int e = 0; e < kE; ++e)
            lw[(size_t)l].push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." +
                                             std::to_string(e) + ".weight", 1 * MiB,
                                             RAD_ACCESS_CONDITIONAL, l, e));
    for (int l = 0; l < kL; ++l) {
        f.op("attn" + std::to_string(l), {}, false);
        f.op("moe" + std::to_string(l), lw[(size_t)l], false);
    }
    f.prog.drafter.kind = RAD_DRAFT_SERIAL;
    f.prog.meta.n_layers = kL - 1;
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = 16;
    cfg.host_pool_mib = 128;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    REQUIRE(plan.dynamic);

    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));

    std::vector<std::vector<rad_weight>> pw(kL);
    int64_t most = 0;
    const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT);
    for (int l = 0; l < kL; ++l) {
        for (rad_weight w : lw[(size_t)l])
            if (plan.weight[w].tier == Tier::HostPinned) pw[(size_t)l].push_back(w);
        most = std::max(most, each * (int64_t)pw[(size_t)l].size());
    }
    REQUIRE(most > 0);
    for (int l = 0; l < kL; ++l) REQUIRE(!pw[(size_t)l].empty());
    std::vector<void*> home(f.prog.weights.size(), nullptr);
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w)
        home[w] = m.residency()->lookup(w)->ptr;

    const int64_t ring = most * 8 / (2 * RAD_ALIGN_UNIT) * (2 * RAD_ALIGN_UNIT);
    std::vector<char> region((size_t)ring);
    PrefillStager st;
    CHECK_OK(st.init(f.prog, plan, &m, region.data(), nullptr, ring, 64));
    REQUIRE(st.enabled());
    const int lead = (int)PrefillStager::lead();
    REQUIRE(lead >= 1 && lead < kL - 1);

    auto in_ring = [&](int l) {
        for (rad_weight w : pw[(size_t)l]) {
            const char* p = (const char*)m.residency()->lookup(w)->ptr;
            if (p < region.data() || p >= region.data() + ring) return false;
        }
        return true;
    };
    auto at_home = [&](int l) {
        for (rad_weight w : pw[(size_t)l]) if (m.residency()->lookup(w)->ptr != home[w]) return false;
        return true;
    };
    auto copies_hold_the_pool = [&](int l) {
        CHECK_OK(rad_stream_sync(m.transfer_stream()));
        for (rad_weight w : pw[(size_t)l])
            if (std::memcmp(m.residency()->lookup(w)->ptr, home[w],
                            (size_t)f.prog.weights[w].logical_bytes) != 0) return false;
        return true;
    };
    const int n_ops = 1 + 2 * (kL - 1);
    /* a whole trunk pass from op h0; with `check`, each layer's MoE reads copies of the pool */
    auto run_from = [&](int h0, bool check) {
        for (int h = h0; h < n_ops; ++h) {
            bool resync = false;
            CHECK_OK(st.before_op(h, compute, &resync));
            if (check && h >= 2 && h % 2 == 0) {
                const int l = (h - 2) / 2;
                CHECK(in_ring(l));
                CHECK(copies_hold_the_pool(l));
            }
            CHECK(at_home(kL - 1));
            CHECK_OK(st.after_op(h, compute));
        }
    };
    RadBatch big{};
    big.n_tok = 128;
    RadBatch small = big;
    small.n_tok = 8;                                /* below min_rows: an unarmed trunk pass (a decode pass) */
    st.set_ring(st.ring_full());

    /* ---- mode 1: kept across two unarmed passes, then adopted ---- */
    st.set_keep_early(1);
    CHECK_EQ(st.keep_early(), 1);
    st.set_next_prefill(true);
    CHECK(st.begin_pass(&big));
    run_from(0, true);
    CHECK_OK(st.end_pass(compute));
    CHECK(st.has_early());
    CHECK_EQ(st.early_stats().made, (int64_t)1);
    CHECK_EQ(st.early_stats().made_layers, (int64_t)lead);
    CHECK(st.early_stats().made_bytes > 0);
    for (int l = 0; l < kL; ++l) CHECK(l < lead ? in_ring(l) : at_home(l));
    for (int k = 0; k < 2; ++k) {
        CHECK(!st.begin_pass(&small));
        CHECK(st.has_early());                      /* kept */
        for (int l = 0; l < kL; ++l) CHECK(at_home(l));   /* but nothing the unarmed pass issues reads them */
    }
    CHECK_EQ(st.early_stats().kept, (int64_t)2);
    CHECK_EQ(st.early_stats().drop_unarmed, (int64_t)0);
    const uint64_t layers_before = m.stats().stage_layers, bytes_before = m.stats().staged_bytes;
    st.set_next_prefill(false);
    CHECK(st.begin_pass(&big));
    for (int l = 0; l < kL; ++l) CHECK(l < lead ? in_ring(l) : at_home(l));   /* published at the copies again */
    for (int l = 0; l < lead; ++l) CHECK(copies_hold_the_pool(l));
    {
        bool resync = false;
        CHECK_OK(st.before_op(0, compute, &resync));
        CHECK_EQ(m.stats().stage_layers, layers_before);   /* adopted: not copied again */
        CHECK_OK(st.after_op(0, compute));
    }
    run_from(1, true);
    CHECK_OK(st.end_pass(compute));
    CHECK_EQ(st.early_stats().adopted, (int64_t)1);
    CHECK_EQ(st.early_stats().adopted_layers, (int64_t)lead);
    CHECK(!st.has_early());
    /* the pass copied only the layers after the adopted ones */
    CHECK_EQ(m.stats().staged_bytes - bytes_before,
             (uint64_t)0 + [&] { uint64_t b = 0; for (int l = lead; l < kL - 1; ++l) b += (uint64_t)(each * (int64_t)pw[(size_t)l].size()); return b; }());
    for (int l = 0; l < kL; ++l) CHECK(at_home(l));

    /* ---- mode 1: drop_early (the loan's) and an armed pass past the first routed layer withdraw them ---- */
    st.set_next_prefill(true);
    CHECK(st.begin_pass(&big));
    run_from(0, false);
    CHECK_OK(st.end_pass(compute));
    CHECK(st.has_early());
    CHECK(!st.begin_pass(&small));
    st.drop_early();
    CHECK(!st.has_early());
    CHECK_EQ(st.early_stats().drop_loan, (int64_t)1);
    for (int l = 0; l < kL; ++l) CHECK(at_home(l));
    st.set_next_prefill(true);
    CHECK(st.begin_pass(&big));
    run_from(0, false);
    CHECK_OK(st.end_pass(compute));
    CHECK(!st.begin_pass(&small));
    CHECK(st.has_early());
    st.set_next_prefill(false);
    CHECK(st.begin_pass(&big));                     /* a tail: starts at layer 2's attention */
    run_from(5, false);
    CHECK_OK(st.end_pass(compute));
    CHECK_EQ(st.early_stats().drop_armed, (int64_t)1);
    CHECK(!st.has_early());
    for (int l = 0; l < kL; ++l) CHECK(at_home(l));

    /* ---- mode 2: an armed pass past the early layers (a leader's tail part) keeps them too and stages none of its own
     * at its end; one that starts inside them withdraws them; the next pass from the first routed layer adopts them ---- */
    st.set_keep_early(2);
    CHECK_EQ(st.keep_early(), 2);
    st.set_next_prefill(true);
    CHECK(st.begin_pass(&big));
    run_from(0, false);
    CHECK_OK(st.end_pass(compute));
    CHECK(st.has_early());
    const int64_t made2 = st.early_stats().made;
    REQUIRE(lead == 3);                             /* op 7 = layer 3's attention: the first routed layer past the early ones */
    CHECK(st.begin_pass(&big));
    run_from(7, false);
    for (int l = 0; l < lead; ++l) CHECK(at_home(l));   /* the tail-like pass never reads them */
    CHECK_OK(st.end_pass(compute));
    CHECK_EQ(st.early_stats().kept_armed, (int64_t)1);
    CHECK_EQ(st.early_stats().made, made2);         /* no early layers of its own */
    CHECK(st.has_early());
    CHECK(!st.begin_pass(&small));                  /* and a decode pass after it */
    CHECK(st.has_early());
    {
        const uint64_t layers2 = m.stats().stage_layers;
        st.set_next_prefill(false);
        CHECK(st.begin_pass(&big));
        for (int l = 0; l < lead; ++l) { CHECK(in_ring(l)); CHECK(copies_hold_the_pool(l)); }
        bool resync = false;
        CHECK_OK(st.before_op(0, compute, &resync));
        CHECK_EQ(m.stats().stage_layers, layers2);  /* adopted: not copied again */
        CHECK_OK(st.after_op(0, compute));
        run_from(1, true);
        CHECK_OK(st.end_pass(compute));
        CHECK_EQ(st.early_stats().adopted, (int64_t)2);
    }
    st.set_next_prefill(true);                      /* a pass that starts inside the early layers withdraws them */
    CHECK(st.begin_pass(&big));
    run_from(0, false);
    CHECK_OK(st.end_pass(compute));
    const int64_t drop2 = st.early_stats().drop_armed;
    st.set_next_prefill(false);
    CHECK(st.begin_pass(&big));
    run_from(5, false);
    CHECK_OK(st.end_pass(compute));
    CHECK_EQ(st.early_stats().drop_armed, drop2 + 1);
    CHECK(!st.has_early());
    for (int l = 0; l < kL; ++l) CHECK(at_home(l));

    /* ---- mode 0: today's rule -- the first unarmed pass withdraws them and the next pass copies them again ---- */
    st.set_keep_early(0);
    st.set_next_prefill(true);
    CHECK(st.begin_pass(&big));
    run_from(0, false);
    CHECK_OK(st.end_pass(compute));
    CHECK(st.has_early());
    const int64_t kept0 = st.early_stats().kept;
    CHECK(!st.begin_pass(&small));
    CHECK(!st.has_early());
    CHECK_EQ(st.early_stats().kept, kept0);
    CHECK_EQ(st.early_stats().drop_unarmed, (int64_t)1);
    for (int l = 0; l < kL; ++l) CHECK(at_home(l));
    const uint64_t layers0 = m.stats().stage_layers;
    st.set_next_prefill(false);
    CHECK(st.begin_pass(&big));
    {
        bool resync = false;
        CHECK_OK(st.before_op(0, compute, &resync));
        CHECK(m.stats().stage_layers > layers0);    /* copied again at the first op */
        CHECK_OK(st.after_op(0, compute));
    }
    run_from(1, true);
    CHECK_OK(st.end_pass(compute));
    CHECK_EQ(st.early_stats().adopted, (int64_t)2);
    CHECK(st.early_text(0).find("adopted by the next armed pass 2 times") != std::string::npos);
    CHECK_EQ(m.stats().stage_overflow, (uint64_t)0);
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    rad_stream_destroy(compute);
}

/* Lever PHS's release rules (tp8 loop D179; Engine::phs_step): the one accepted case, then each refusal on its own input. */
TEST(phs_a_release_prestages_only_below_the_span_level_unarmed_with_sa_able_and_the_newcomer_in_sa_rows) {
    CHECK(phs_step_ok(1025, true, false, 2, 48, 2112, false, false));
    CHECK(phs_step_ok(1025, true, false, 3, 2112, 2112, false, false));   /* the span's level itself */
    CHECK(!phs_step_ok(0, true, false, 2, 48, 2112, false, false));       /* lever SA off */
    CHECK(!phs_step_ok(1025, false, false, 2, 48, 2112, false, false));   /* not set up on every rank */
    CHECK(!phs_step_ok(1025, true, true, 2, 48, 2112, false, false));     /* an encoder pass */
    CHECK(!phs_step_ok(1025, true, false, 0, 4160, 2112, false, false));  /* the full plan */
    CHECK(!phs_step_ok(1025, true, false, 4, 2560, 2112, false, false));  /* a rung above the span's level */
    CHECK(!phs_step_ok(1025, true, false, 2, 48, 0, false, false));       /* no span level */
    CHECK(!phs_step_ok(1025, true, false, 2, 48, 2112, true, false));     /* the step arms a stager itself */
    CHECK(!phs_step_ok(1025, true, false, 2, 48, 2112, false, true));     /* early layers / held places in a stager */
    CHECK(phs_rows_ok(1025, 2112, 1025));
    CHECK(phs_rows_ok(1025, 2112, 2112));
    CHECK(!phs_rows_ok(1025, 2112, 1024));
    CHECK(!phs_rows_ok(1025, 2112, 2113));
    CHECK(!phs_rows_ok(0, 2112, 1500));
}

/* Lever PHS (tp8 loop D179, DECODE round 145): prestage_early, between passes, moves the ring to the given place (lever SA's: the
 * stager's low place here) and stages the routed layers below `layer_end` there -- published home at once, so no pass before the
 * head reads them; they are kept across unarmed passes and across an armed pass that starts past them, in keep_early mode 0; the next
 * armed pass at that place from the first routed layer finds them published at the copies at begin_pass and adopts them at its first
 * op without copying them again, the copies holding the pool's bytes; an armed pass at another place (a ring move), one that starts
 * inside them, drop_early (the loan's) and drop_early_wait (a pass's level) withdraw them; nothing is pre-staged while the stager is
 * armed or holds early layers, and a pick that keeps no unit stages nothing. */
TEST(phs_prestage_early_puts_a_held_heads_first_layers_at_the_low_place_kept_until_the_head_adopts_them) {
    Fixture f;
    const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {emb}, false);
    constexpr int kL = 7, kE = 8;                   /* layer 6 is the draft head's */
    std::vector<std::vector<rad_weight>> lw(kL);
    for (int l = 0; l < kL; ++l)
        for (int e = 0; e < kE; ++e)
            lw[(size_t)l].push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." +
                                             std::to_string(e) + ".weight", 1 * MiB,
                                             RAD_ACCESS_CONDITIONAL, l, e));
    for (int l = 0; l < kL; ++l) {
        f.op("attn" + std::to_string(l), {}, false);
        f.op("moe" + std::to_string(l), lw[(size_t)l], false);
    }
    f.prog.drafter.kind = RAD_DRAFT_SERIAL;
    f.prog.meta.n_layers = kL - 1;
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = 16;
    cfg.host_pool_mib = 128;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    REQUIRE(plan.dynamic);

    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));

    std::vector<std::vector<rad_weight>> pw(kL);
    int64_t most = 0;
    const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT);
    for (int l = 0; l < kL; ++l) {
        for (rad_weight w : lw[(size_t)l])
            if (plan.weight[w].tier == Tier::HostPinned) pw[(size_t)l].push_back(w);
        most = std::max(most, each * (int64_t)pw[(size_t)l].size());
    }
    REQUIRE(most > 0);
    for (int l = 0; l < kL; ++l) REQUIRE(!pw[(size_t)l].empty());
    std::vector<void*> home(f.prog.weights.size(), nullptr);
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w)
        home[w] = m.residency()->lookup(w)->ptr;

    const int64_t ring = most * 8 / (2 * RAD_ALIGN_UNIT) * (2 * RAD_ALIGN_UNIT);
    std::vector<char> full((size_t)ring), low((size_t)ring);   /* the ring's two places: the full plan's, lever SA's */
    PrefillStager st;
    CHECK_OK(st.init(f.prog, plan, &m, full.data(), low.data(), ring, 64));
    REQUIRE(st.enabled());
    REQUIRE(st.ring_low() == low.data() && st.ring_full() == full.data());

    auto in_place = [&](int l, const std::vector<char>& reg) {
        for (rad_weight w : pw[(size_t)l]) {
            const char* p = (const char*)m.residency()->lookup(w)->ptr;
            if (p < reg.data() || p >= reg.data() + ring) return false;
        }
        return true;
    };
    auto at_home = [&](int l) {
        for (rad_weight w : pw[(size_t)l]) if (m.residency()->lookup(w)->ptr != home[w]) return false;
        return true;
    };
    auto copies_hold_the_pool = [&](int l) {
        CHECK_OK(rad_stream_sync(m.transfer_stream()));
        for (rad_weight w : pw[(size_t)l])
            if (std::memcmp(m.residency()->lookup(w)->ptr, home[w],
                            (size_t)f.prog.weights[w].logical_bytes) != 0) return false;
        return true;
    };
    const int n_ops = 1 + 2 * (kL - 1);
    auto run_from = [&](int h0, const std::vector<char>* reg) {
        for (int h = h0; h < n_ops; ++h) {
            bool resync = false;
            CHECK_OK(st.before_op(h, compute, &resync));
            if (reg && h >= 2 && h % 2 == 0) {
                const int l = (h - 2) / 2;
                CHECK(in_place(l, *reg));
                CHECK(copies_hold_the_pool(l));
            }
            CHECK(at_home(kL - 1));
            CHECK_OK(st.after_op(h, compute));
        }
    };
    RadBatch big{};
    big.n_tok = 128;
    RadBatch small = big;
    small.n_tok = 8;                                /* below min_rows: an unarmed trunk pass (a decode pass) */
    constexpr int32_t kCut = 3;                     /* the head part's layers [0, 3) */
    CHECK_EQ(st.keep_early(), 0);                   /* PHS's rule holds in EKP's mode 0 */

    /* ---- an ordinary armed pass at the full place first (the ring is there), then the pre-staging moves it ---- */
    st.set_ring(st.ring_full());
    CHECK(st.begin_pass(&big));
    run_from(0, &full);
    CHECK_OK(st.end_pass(compute));
    CHECK(!st.has_early());
    for (int l = 0; l < kL; ++l) CHECK(at_home(l));

    int32_t n = -1;
    CHECK_OK(st.prestage_early(st.ring_low(), compute, 0, kCut, &n));
    CHECK_EQ(n, kCut);
    CHECK(st.phs());
    CHECK(st.has_early());
    CHECK_EQ(st.phs_stats().made, (int64_t)1);
    CHECK_EQ(st.phs_stats().layers, (int64_t)kCut);
    CHECK_EQ(st.phs_stats().bytes, [&] { int64_t b = 0; for (int l = 0; l < kCut; ++l) b += each * (int64_t)pw[(size_t)l].size(); return b; }());
    for (int l = 0; l < kL; ++l) CHECK(at_home(l));   /* published home at once */
    /* nothing more while it holds them */
    CHECK_OK(st.prestage_early(st.ring_low(), compute, 0, kCut, &n));
    CHECK_EQ(n, 0);
    CHECK_EQ(st.phs_stats().made, (int64_t)1);
    for (int k = 0; k < 2; ++k) {                   /* decode passes: kept, never read */
        st.set_ring(nullptr);
        CHECK(!st.begin_pass(&small));
        CHECK(st.phs());
        for (int l = 0; l < kL; ++l) CHECK(at_home(l));
    }
    CHECK_EQ(st.phs_stats().kept, (int64_t)2);
    /* the head at the low place: published at the copies again, adopted at its first op, not copied again */
    {
        const uint64_t layers_before = m.stats().stage_layers, bytes_before = m.stats().staged_bytes;
        st.set_ring(st.ring_low());
        CHECK(st.begin_pass(&big));
        for (int l = 0; l < kCut; ++l) { CHECK(in_place(l, low)); CHECK(copies_hold_the_pool(l)); }
        bool resync = false;
        CHECK_OK(st.before_op(0, compute, &resync));
        CHECK_EQ(m.stats().stage_layers, layers_before);
        CHECK_OK(st.after_op(0, compute));
        run_from(1, &low);
        CHECK_OK(st.end_pass(compute));
        CHECK_EQ(st.phs_stats().adopted, (int64_t)1);
        CHECK_EQ(st.phs_stats().adopted_layers, (int64_t)kCut);
        CHECK(!st.phs());
        CHECK(!st.has_early());
        /* the pass copied only the layers after the adopted ones */
        CHECK_EQ(m.stats().staged_bytes - bytes_before,
                 [&] { uint64_t b = 0; for (int l = kCut; l < kL - 1; ++l) b += (uint64_t)(each * (int64_t)pw[(size_t)l].size()); return b; }());
        for (int l = 0; l < kL; ++l) CHECK(at_home(l));
    }

    /* ---- a head at another place (a BRL rung / the full plan): the ring move withdraws them; that pass copies its own ---- */
    CHECK_OK(st.prestage_early(st.ring_low(), compute, 0, kCut, &n));
    CHECK_EQ(n, kCut);
    st.set_ring(st.ring_full());
    CHECK(st.begin_pass(&big));
    CHECK(!st.has_early());
    CHECK_EQ(st.phs_stats().drop_rebase, (int64_t)1);
    for (int l = 0; l < kL; ++l) CHECK(at_home(l));
    run_from(0, &full);
    CHECK_OK(st.end_pass(compute));

    /* ---- an armed pass that starts past them (the other BG lane's tail part) keeps them; the next head adopts them ---- */
    CHECK_OK(st.prestage_early(st.ring_low(), compute, 0, kCut, &n));
    CHECK_EQ(n, kCut);
    st.set_ring(st.ring_low());
    CHECK(st.begin_pass(&big));
    run_from(1 + 2 * kCut, nullptr);                /* op 7 = layer 3's attention */
    for (int l = 0; l < kCut; ++l) CHECK(at_home(l));
    CHECK_OK(st.end_pass(compute));
    CHECK_EQ(st.phs_stats().kept_armed, (int64_t)1);
    CHECK(st.phs());
    {
        const uint64_t layers_before = m.stats().stage_layers;
        CHECK(st.begin_pass(&big));
        for (int l = 0; l < kCut; ++l) { CHECK(in_place(l, low)); CHECK(copies_hold_the_pool(l)); }
        bool resync = false;
        CHECK_OK(st.before_op(0, compute, &resync));
        CHECK_EQ(m.stats().stage_layers, layers_before);
        CHECK_OK(st.after_op(0, compute));
        run_from(1, &low);
        CHECK_OK(st.end_pass(compute));
        CHECK_EQ(st.phs_stats().adopted, (int64_t)2);
    }
    /* ---- one that starts inside them withdraws them ---- */
    CHECK_OK(st.prestage_early(st.ring_low(), compute, 0, kCut, &n));
    CHECK(st.begin_pass(&big));
    run_from(5, nullptr);                           /* op 5 = layer 2's attention */
    CHECK_OK(st.end_pass(compute));
    CHECK_EQ(st.phs_stats().drop_armed, (int64_t)1);
    CHECK(!st.has_early());
    for (int l = 0; l < kL; ++l) CHECK(at_home(l));
    /* ---- the loan's drop_early and a pass's level's drop_early_wait ---- */
    CHECK_OK(st.prestage_early(st.ring_low(), compute, 0, kCut, &n));
    CHECK(st.phs());
    st.drop_early();
    CHECK(!st.phs());
    CHECK_EQ(st.phs_stats().drop_loan, (int64_t)1);
    CHECK_OK(st.prestage_early(st.ring_low(), compute, 0, kCut, &n));
    CHECK(st.phs());
    st.drop_early_wait(compute);
    CHECK(!st.phs());
    CHECK_EQ(st.phs_stats().drop_level, (int64_t)1);
    for (int l = 0; l < kL; ++l) CHECK(at_home(l));

    /* ---- refusals: while armed; while a pass's end's early layers are there (EKP's); a pick that keeps nothing ---- */
    st.set_ring(st.ring_low());
    CHECK(st.begin_pass(&big));
    CHECK_OK(st.prestage_early(st.ring_low(), compute, 0, kCut, &n));
    CHECK_EQ(n, 0);
    CHECK(!st.phs());
    run_from(0, &low);
    CHECK_OK(st.end_pass(compute));
    st.set_next_prefill(true);
    CHECK(st.begin_pass(&big));
    run_from(0, &low);
    CHECK_OK(st.end_pass(compute));
    REQUIRE(st.has_early());                        /* a pass's end staged the next prompt pass's first layers */
    CHECK_OK(st.prestage_early(st.ring_low(), compute, 0, kCut, &n));
    CHECK_EQ(n, 0);
    CHECK(!st.phs());
    st.set_next_prefill(false);
    st.set_ring(nullptr);
    CHECK(!st.begin_pass(&small));                  /* mode 0: EKP's early layers leave at the unarmed pass, as today */
    CHECK(!st.has_early());
    const int64_t made0 = st.phs_stats().made;
    CHECK_OK(st.prestage_early(st.ring_low(), compute, 1, kCut, &n));   /* pick 1, no recorded step: no unit kept */
    CHECK_EQ(n, 0);
    CHECK(!st.phs());
    CHECK_EQ(st.phs_stats().made, made0);
    CHECK_EQ(st.phs_stats().none, (int64_t)1);
    for (int l = 0; l < kL; ++l) CHECK(at_home(l));
    CHECK(st.phs_text(0).find("adopted by an armed pass 2 times (6 layers)") != std::string::npos);
    CHECK_EQ(m.stats().stage_overflow, (uint64_t)0);
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    rad_stream_destroy(compute);
}

/* ---- lever SA (ds41-sahb, fn4 stage_short / stage_pick) --------------------------------------------------------
 *
 * The arming rule (sahb_arms, Engine::arena_step): only with the switch on, set up, a step with prefill rows of at
 * least N tokens at the span's shared level (never the full plan, never another level), where RADIANCE_STAGE_MIXED
 * lets it arm. Each refusal is its own case, and the one accepted case flips with each input. */
TEST(sahb_the_short_stager_arms_only_at_the_span_level_and_n) {
    /* stage_short, capable, enc, has_prefill, n_tok, level, level_rows, span_rows, mixed_ok */
    CHECK(sahb_arms(1025, true, false, true, 1106, 4, 2112, 2112, true));      /* a c8 newcomer step */
    CHECK(!sahb_arms(0, true, false, true, 1106, 4, 2112, 2112, true));        /* off: today */
    CHECK(!sahb_arms(1025, false, false, true, 1106, 4, 2112, 2112, true));    /* not set up */
    CHECK(!sahb_arms(1025, true, true, true, 1106, 4, 2112, 2112, true));      /* an encoder pass */
    CHECK(!sahb_arms(1025, true, false, false, 1106, 4, 2112, 2112, true));    /* decode only */
    CHECK(!sahb_arms(1200, true, false, true, 1106, 4, 2112, 2112, true));     /* fewer than N tokens */
    CHECK(sahb_arms(1106, true, false, true, 1106, 4, 2112, 2112, true));      /* exactly N */
    CHECK(!sahb_arms(1025, true, false, true, 3000, 0, 4160, 2112, true));     /* the full plan has its own ring */
    CHECK(!sahb_arms(1025, true, false, true, 1106, 3, 1024, 2112, true));     /* another level */
    CHECK(!sahb_arms(1025, true, false, true, 1106, 4, 2112, 0, true));        /* no span's shared level */
    CHECK(!sahb_arms(1025, true, false, true, 1106, 4, 2112, 2112, false));    /* RADIANCE_STAGE_MIXED says no */
    CHECK(sahb_arms(1, true, false, true, 2112, 4, 2112, 2112, true));         /* the level's top */
}

/* The pick: under stage_pick K a stage_short pass copies only the pooled units one of the last K recorded steps
 * routed; the rest stay at their pool slots (read in place, as unarmed). The copies hold the pool's bytes. Controls:
 * pick 0 copies every pooled unit, and a full-plan pass (set_short false) ignores the pick. */
TEST(sahb_a_short_pass_copies_only_the_pooled_units_recent_steps_routed) {
    Fixture f;
    const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {emb}, false);
    std::vector<rad_weight> lw[2];
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 8; ++e)
            lw[l].push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." + std::to_string(e) + ".weight",
                                     1 * MiB, RAD_ACCESS_CONDITIONAL, l, e));
    f.op("attn0", {}, false);
    f.op("moe0", lw[0], false);
    f.op("attn1", {}, false);
    f.op("moe1", lw[1], false);
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = 12;
    cfg.host_pool_mib = 64;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    REQUIRE(plan.dynamic);
    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));

    /* Each layer's pooled and resident experts. */
    std::vector<int32_t> pooled[2], resident[2];
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 8; ++e)
            (plan.weight[lw[l][(size_t)e]].tier == Tier::HostPinned ? pooled[l] : resident[l]).push_back(e);
    REQUIRE(pooled[0].size() >= 2 && pooled[1].size() >= 2 && !resident[0].empty());
    std::vector<void*> home(f.prog.weights.size(), nullptr);
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w) home[w] = m.residency()->lookup(w)->ptr;

    const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT), half = each * 8;
    std::vector<char> region((size_t)(4 * half));
    char* const low = region.data() + 2 * half;
    auto at = [&](int l, int e) { return (const char*)m.residency()->lookup(lw[l][(size_t)e])->ptr; };
    auto in_low = [&](int l, int e) { return at(l, e) >= low && at(l, e) < low + 2 * half; };
    auto in_full = [&](int l, int e) { return at(l, e) >= region.data() && at(l, e) < region.data() + 2 * half; };
    auto is_home = [&](int l, int e) { return at(l, e) == home[lw[l][(size_t)e]]; };

    PrefillStager st;
    CHECK_OK(st.init(f.prog, plan, &m, region.data(), low, 2 * half, 64));
    REQUIRE(st.enabled());
    RadBatch b{};
    b.n_tok = 128;
    bool resync = false;

    /* Step 100 routes each layer's first pooled expert and layer 0's first resident one. */
    int32_t c0[8] = {}, c1[8] = {};
    c0[pooled[0][0]] = 5;
    c0[resident[0][0]] = 3;
    c1[pooled[1][0]] = 2;
    st.note_routed(0, c0, 8, 100);
    st.note_routed(1, c1, 8, 100);
    st.note_routed(7, c1, 8, 100);                      /* a layer the stager does not serve: ignored */
    CHECK_EQ(st.sahb().big_steps, (int64_t)1);

    st.set_ring(st.ring_low());
    st.set_short(true, 1);
    CHECK(st.begin_pass(&b));
    CHECK_EQ(st.sahb().expect_units, (int64_t)2);      /* what step 100 would stream in place */
    CHECK_EQ(st.sahb().expect_bytes, 2 * MiB);
    CHECK_OK(st.before_op(0, compute, &resync));
    CHECK(resync);
    CHECK(in_low(0, pooled[0][0]));
    CHECK(in_low(1, pooled[1][0]));
    for (int l = 0; l < 2; ++l)
        for (size_t i = 1; i < pooled[l].size(); ++i) CHECK(is_home(l, pooled[l][i]));
    for (int e : resident[0]) CHECK(is_home(0, e));    /* a resident unit is never staged */
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    CHECK_EQ(std::memcmp(at(0, pooled[0][0]), home[lw[0][(size_t)pooled[0][0]]], (size_t)MiB), 0);
    CHECK_EQ(std::memcmp(at(1, pooled[1][0]), home[lw[1][(size_t)pooled[1][0]]], (size_t)MiB), 0);
    CHECK_OK(st.end_pass(compute));
    for (int l = 0; l < 2; ++l)
        for (int e : pooled[l]) CHECK(is_home(l, e));
    const int64_t dropped = (int64_t)(pooled[0].size() + pooled[1].size()) - 2;
    CHECK_EQ(st.sahb().short_steps, (int64_t)1);
    CHECK_EQ(st.sahb().short_layers, (int64_t)2);
    CHECK_EQ(st.sahb().short_units, (int64_t)2);
    CHECK_EQ(st.sahb().short_bytes, 2 * MiB);
    CHECK_EQ(st.sahb().pick_kept, (int64_t)2);
    CHECK_EQ(st.sahb().pick_dropped, dropped);

    /* CONTROL: pick 0 copies every pooled unit of a short pass. */
    st.set_short(true, 0);
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    for (int l = 0; l < 2; ++l)
        for (int e : pooled[l]) CHECK(in_low(l, e));
    CHECK_OK(st.end_pass(compute));
    CHECK_EQ(st.sahb().short_steps, (int64_t)2);
    CHECK_EQ(st.sahb().short_units, (int64_t)(2 + pooled[0].size() + pooled[1].size()));

    /* CONTROL: a full-plan pass ignores the pick and is no short pass. */
    st.set_ring(st.ring_full());
    st.set_short(false, 1);
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    for (int l = 0; l < 2; ++l)
        for (int e : pooled[l]) CHECK(in_full(l, e));
    CHECK_OK(st.end_pass(compute));
    CHECK_EQ(st.sahb().short_steps, (int64_t)2);

    /* K: step 101 routes layer 0's second pooled expert only. Under pick 1 that one alone; under pick 2 both steps'. A
     * histogram of an older step number adds stamps but no step. */
    int32_t d0[8] = {};
    d0[pooled[0][1]] = 1;
    st.note_routed(0, d0, 8, 101);
    st.note_routed(1, d0, 8, 99);
    CHECK_EQ(st.sahb().big_steps, (int64_t)2);
    st.set_ring(st.ring_low());
    st.set_short(true, 1);
    CHECK(st.begin_pass(&b));
    CHECK_EQ(st.sahb().expect_units, (int64_t)1);
    CHECK_OK(st.before_op(0, compute, &resync));
    CHECK(in_low(0, pooled[0][1]));
    CHECK(is_home(0, pooled[0][0]));
    CHECK(is_home(1, pooled[1][0]));
    CHECK_OK(st.end_pass(compute));
    st.set_short(true, 2);
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    CHECK(in_low(0, pooled[0][0]));
    CHECK(in_low(0, pooled[0][1]));
    CHECK(in_low(1, pooled[1][0]));
    CHECK_OK(st.end_pass(compute));
    for (int l = 0; l < 2; ++l)
        for (int e : pooled[l]) CHECK(is_home(l, e));

    /* An unarmed pass (no ring) copies nothing and counts no short pass, whatever set_short says. */
    st.set_ring(nullptr);
    st.set_short(true, 1);
    const int64_t ss = st.sahb().short_steps;
    CHECK(!st.begin_pass(&b));
    CHECK_EQ(st.sahb().short_steps, ss);
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    rad_stream_destroy(compute);
}

/* tp8 loop D181 (lever FSK, fn4 stage_noyield + 64 x K): an FSA split pass's segments (set_cont + set_seg_first at lever SA's place,
 * as Engine::fol_arena_step arms them) under pick K copy only the pooled units one of the last K recorded steps routed -- the first
 * segment [0, 1) stages both layers' picked units (layer 1's ahead), its end holds layer 1's place across a pass between (unarmed:
 * the held units published at their pool slots meanwhile), the second segment [1, 2) republishes it at its copy; the unpicked pooled
 * units stay at their pool slots (read in place) through both segments; every copy holds the pool's bytes; lever SA's pick counters
 * count it. Control: pick 0 (FSA as it is) copies every pooled unit of both layers the same way. */
TEST(fsk_an_fsa_split_pass_copies_only_the_pooled_units_recent_steps_routed_and_holds_them_across_the_gap) {
    Fixture f;
    const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {emb}, false);
    std::vector<rad_weight> lw[2];
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 8; ++e)
            lw[l].push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." + std::to_string(e) + ".weight",
                                     1 * MiB, RAD_ACCESS_CONDITIONAL, l, e));
    f.op("attn0", {}, false);   /* op 1 */
    f.op("moe0", lw[0], false);  /* op 2 */
    f.op("attn1", {}, false);   /* op 3 */
    f.op("moe1", lw[1], false);  /* op 4 */
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = 12;
    cfg.host_pool_mib = 64;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    REQUIRE(plan.dynamic);
    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));
    std::vector<int32_t> pooled[2];
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 8; ++e)
            if (plan.weight[lw[l][(size_t)e]].tier == Tier::HostPinned) pooled[l].push_back(e);
    REQUIRE(pooled[0].size() >= 3 && pooled[1].size() >= 3);
    std::vector<void*> home(f.prog.weights.size(), nullptr);
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w) home[w] = m.residency()->lookup(w)->ptr;
    const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT), half = each * 8;
    std::vector<char> region((size_t)(4 * half));
    char* const low = region.data() + 2 * half;
    auto at = [&](int l, int e) { return (const char*)m.residency()->lookup(lw[l][(size_t)e])->ptr; };
    auto in_low = [&](int l, int e) { return at(l, e) >= low && at(l, e) < low + 2 * half; };
    auto is_home = [&](int l, int e) { return at(l, e) == home[lw[l][(size_t)e]]; };
    auto bytes_ok = [&](int l, int e) { return std::memcmp(at(l, e), home[lw[l][(size_t)e]], (size_t)MiB) == 0; };
    PrefillStager st;
    CHECK_OK(st.init(f.prog, plan, &m, region.data(), low, 2 * half, 64));
    REQUIRE(st.enabled());
    RadBatch b{}, bd{};
    b.n_tok = 128;   /* a BG newcomer's body (its segments arm below the size rule too: set_cont) */
    bd.n_tok = 8;    /* a decode pass between its segments */
    /* the last recorded big step (a previous body) routed two pooled units of layer 0 and one of layer 1 */
    int32_t c0[8] = {}, c1[8] = {};
    c0[pooled[0][0]] = 7;
    c0[pooled[0][2]] = 1;
    c1[pooled[1][1]] = 4;
    st.note_routed(0, c0, 8, 200);
    st.note_routed(1, c1, 8, 200);
    for (const int pick : { 1, 0 }) {
        const int64_t id = 10 + pick;
        auto picked = [&](int l, int e) {
            return pick == 0 || (l == 0 && (e == pooled[0][0] || e == pooled[0][2])) || (l == 1 && e == pooled[1][1]);
        };
        const int64_t kept0 = st.sahb().pick_kept, drop0 = st.sahb().pick_dropped, units0 = st.sahb().short_units;
        bool resync = false;
        /* segment [0, 1): both layers' picked units staged, layer 1's ahead */
        st.set_ring(st.ring_low());
        st.set_short(true, pick);
        st.set_cont(id, true);
        st.set_seg_first(0);
        CHECK(st.begin_pass(&b));
        CHECK_OK(st.before_op(0, compute, &resync));
        CHECK_OK(st.before_op(1, compute, &resync));
        CHECK_OK(st.before_op(2, compute, &resync));
        for (int l = 0; l < 2; ++l)
            for (int e : pooled[l]) CHECK_EQ(in_low(l, e), picked(l, e));
        CHECK_OK(rad_stream_sync(m.transfer_stream()));
        for (int l = 0; l < 2; ++l)
            for (int e : pooled[l]) CHECK(bytes_ok(l, e));   /* a copy or the pool slot: the pool's bytes either way */
        CHECK_OK(st.after_op(2, compute));
        CHECK_OK(st.end_pass(compute));
        CHECK(st.has_held());                                 /* layer 1's place held for the next segment */
        for (int e : pooled[1]) CHECK(is_home(1, e));         /* published at the pool meanwhile */
        /* a decode pass between the segments: unarmed, the held place stays hidden */
        st.set_ring(nullptr);
        st.set_short(false, 0);
        st.set_cont(0, false);
        st.set_seg_first(INT32_MIN);
        CHECK(!st.begin_pass(&bd));
        for (int e : pooled[1]) CHECK(is_home(1, e));
        /* segment [1, 2): the held layer published at its copy again, the unpicked ones still home */
        st.set_ring(st.ring_low());
        st.set_short(true, pick);
        st.set_cont(id, false);
        st.set_seg_first(1);
        CHECK(st.begin_pass(&b));
        CHECK_OK(st.before_op(3, compute, &resync));
        CHECK_OK(st.before_op(4, compute, &resync));
        for (int e : pooled[1]) CHECK_EQ(in_low(1, e), picked(1, e));
        CHECK_OK(rad_stream_sync(m.transfer_stream()));
        for (int e : pooled[1]) CHECK(bytes_ok(1, e));
        CHECK_OK(st.after_op(4, compute));
        CHECK_OK(st.end_pass(compute));
        CHECK(!st.has_held());
        for (int l = 0; l < 2; ++l)
            for (int e : pooled[l]) CHECK(is_home(l, e));
        const int64_t all = (int64_t)(pooled[0].size() + pooled[1].size());
        if (pick == 1) {
            CHECK_EQ(st.sahb().pick_kept - kept0, (int64_t)3);
            CHECK_EQ(st.sahb().pick_dropped - drop0, all - 3);
            CHECK_EQ(st.sahb().short_units - units0, (int64_t)3);
        } else {
            CHECK_EQ(st.sahb().short_units - units0, all);
        }
        CHECK(st.fsa_stats().holds > 0);
        CHECK(st.fsa_stats().resumed > 0);
    }
    /* the body in flight (note_routed push false, Engine::tiering_dispatch under FSK): step 300 routes layer 0's second pooled unit;
     * its units are stamped but the bar stays at step 200, so a pass now picks 200's units AND 300's; after note_step(300) (the body's
     * end) only 300's; note_step twice records it once */
    int32_t e0[8] = {};
    e0[pooled[0][1]] = 2;
    const int64_t bs0 = st.sahb().big_steps;
    st.note_routed(0, e0, 8, 300, false, 1);   /* + FSK's hit count: step 200 did not route it -> routed 1, hit 0 */
    CHECK_EQ(st.sahb().big_steps, bs0);
    CHECK_EQ(st.fsk_stats().routed, (int64_t)1);
    CHECK_EQ(st.fsk_stats().hit, (int64_t)0);
    int32_t e1[8] = {};
    e1[pooled[1][1]] = 3;
    st.note_routed(1, e1, 8, 300, false, 1);   /* step 200 routed this one: a hit */
    CHECK_EQ(st.fsk_stats().routed, (int64_t)2);
    CHECK_EQ(st.fsk_stats().hit, (int64_t)1);
    st.note_routed(1, e1, 8, 300, false);      /* no hit_k: not counted */
    CHECK_EQ(st.fsk_stats().routed, (int64_t)2);
    auto short_pass = [&]() {
        bool rs = false;
        st.set_ring(st.ring_low());
        st.set_short(true, 1);
        st.set_cont(0, false);
        st.set_seg_first(INT32_MIN);
        CHECK(st.begin_pass(&b));
        CHECK_OK(st.before_op(0, compute, &rs));
    };
    short_pass();
    CHECK(in_low(0, pooled[0][0]));
    CHECK(in_low(0, pooled[0][1]));
    CHECK(in_low(0, pooled[0][2]));
    CHECK(in_low(1, pooled[1][1]));
    CHECK_OK(st.end_pass(compute));
    st.note_step(300);
    st.note_step(300);
    CHECK_EQ(st.sahb().big_steps, bs0 + 1);
    short_pass();
    CHECK(in_low(0, pooled[0][1]));
    CHECK(is_home(0, pooled[0][0]));
    CHECK(is_home(0, pooled[0][2]));
    for (int e : pooled[1]) CHECK_EQ(in_low(1, e), e == pooled[1][1]);   /* step 300 routed layer 1's second pooled unit */
    CHECK_OK(st.end_pass(compute));
    std::printf("    D181 FSK: an FSA split pass under pick 1 copied 3 of %zu pooled units (the last body's), pick 0 all; %lld holds, "
                "%lld resumes\n", pooled[0].size() + pooled[1].size(), (long long)st.fsa_stats().holds,
                (long long)st.fsa_stats().resumed);
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    rad_stream_destroy(compute);
}

/* ---- lever SP (ds41-int9, fn4 stage_full_min / stage_full_pick) ------------------------------------------------
 *
 * The streaming rule (sp_full_streams, Engine::arena_step): only with the switch on, a step that is no encoder pass, at
 * the full plan (level 0), with fewer than N tokens. Each refusal is its own case, and the one accepted case flips with
 * each input. On DeepSeek-V4.1 at --prefill-span 2 the full plan is 4160 rows and the span's shared level 2112, so a
 * full-plan step has 2113 .. 4160 tokens: N 4097 streams a new turn's tail and every lone step below a long prompt's
 * 4096-row chunk; N 4161 (above the full plan) streams every full-plan step. */
TEST(sp_the_full_plan_streams_below_n_only) {
    /* stage_full_min, enc, n_tok, level */
    CHECK(sp_full_streams(3001, false, 2386, 0));      /* a scr3 new-turn tail of 2386 rows under N 3001 */
    CHECK(!sp_full_streams(0, false, 2386, 0));        /* off: today (the full plan's ring) */
    CHECK(!sp_full_streams(3001, true, 2386, 0));      /* an encoder pass */
    CHECK(!sp_full_streams(3001, false, 3001, 0));     /* exactly N: armed as today */
    CHECK(!sp_full_streams(3001, false, 4096, 0));     /* above N: armed as today */
    CHECK(sp_full_streams(3002, false, 3001, 0));      /* one below N */
    CHECK(!sp_full_streams(3001, false, 2000, 4));     /* the span's shared level (lever SA's, never SP's) */
    CHECK(!sp_full_streams(3001, false, 900, 3));      /* another level */
    CHECK(sp_full_streams(4161, false, 4160, 0));      /* N above the full plan: every full-plan step streams */
    CHECK(sp_full_streams(4097, false, 4096, 0));      /* a long prompt's lone 4096-row chunk under N 4097 */
    CHECK(!sp_full_streams(4096, false, 4096, 0));     /* ... and armed under N 4096 */
    CHECK(sp_full_streams(1, false, 0, 0) && !sp_full_streams(1, false, 1, 0));   /* N 1: only an empty step */
}

/* The full pick and the counters: under stage_full_pick K an armed full-plan pass (set_full true) copies only the
 * pooled units one of the last K recorded steps routed (lever SA's stamps); the rest stay at their pool slots (read in
 * place). The copies hold the pool's bytes. Controls: K 0 copies every pooled unit (today's full plan, counted the
 * same); a stage_short pass is never a full one; lever SA's counters never move for a full pass; a pass left
 * unarmed by stage_full_min (no ring, `streamed`) copies nothing and counts a stream step only at the stager's size. */
TEST(sp_a_full_pass_copies_only_the_picked_units_and_counts_the_full_plan) {
    Fixture f;
    const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {emb}, false);
    std::vector<rad_weight> lw[2];
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 8; ++e)
            lw[l].push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." + std::to_string(e) + ".weight",
                                     1 * MiB, RAD_ACCESS_CONDITIONAL, l, e));
    f.op("attn0", {}, false);
    f.op("moe0", lw[0], false);
    f.op("attn1", {}, false);
    f.op("moe1", lw[1], false);
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = 12;
    cfg.host_pool_mib = 64;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    REQUIRE(plan.dynamic);
    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));

    std::vector<int32_t> pooled[2], resident[2];
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 8; ++e)
            (plan.weight[lw[l][(size_t)e]].tier == Tier::HostPinned ? pooled[l] : resident[l]).push_back(e);
    REQUIRE(pooled[0].size() >= 2 && pooled[1].size() >= 2 && !resident[0].empty());
    const int64_t n_pooled = (int64_t)(pooled[0].size() + pooled[1].size());
    std::vector<void*> home(f.prog.weights.size(), nullptr);
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w) home[w] = m.residency()->lookup(w)->ptr;

    const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT), half = each * 8;
    std::vector<char> region((size_t)(4 * half));
    char* const low = region.data() + 2 * half;
    auto at = [&](int l, int e) { return (const char*)m.residency()->lookup(lw[l][(size_t)e])->ptr; };
    auto in_full = [&](int l, int e) { return at(l, e) >= region.data() && at(l, e) < region.data() + 2 * half; };
    auto in_low = [&](int l, int e) { return at(l, e) >= low && at(l, e) < low + 2 * half; };
    auto is_home = [&](int l, int e) { return at(l, e) == home[lw[l][(size_t)e]]; };

    PrefillStager st;
    CHECK_OK(st.init(f.prog, plan, &m, region.data(), low, 2 * half, 64));
    REQUIRE(st.enabled());
    RadBatch b{};
    b.n_tok = 2386;
    bool resync = false;

    /* Step 100 routes each layer's first pooled expert and layer 0's first resident one. */
    int32_t c0[8] = {}, c1[8] = {};
    c0[pooled[0][0]] = 5;
    c0[resident[0][0]] = 3;
    c1[pooled[1][0]] = 2;
    st.note_routed(0, c0, 8, 100);
    st.note_routed(1, c1, 8, 100);

    /* stage_full_pick 1: an armed full-plan pass copies the two units step 100 routed, nothing else. */
    st.set_ring(st.ring_full());
    st.set_short(false, 0);
    st.set_full(true, 1, false);
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    CHECK(resync);
    CHECK(in_full(0, pooled[0][0]));
    CHECK(in_full(1, pooled[1][0]));
    for (int l = 0; l < 2; ++l)
        for (size_t i = 1; i < pooled[l].size(); ++i) CHECK(is_home(l, pooled[l][i]));
    for (int e : resident[0]) CHECK(is_home(0, e));    /* a resident unit is never staged */
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    CHECK_EQ(std::memcmp(at(0, pooled[0][0]), home[lw[0][(size_t)pooled[0][0]]], (size_t)MiB), 0);
    CHECK_EQ(std::memcmp(at(1, pooled[1][0]), home[lw[1][(size_t)pooled[1][0]]], (size_t)MiB), 0);
    CHECK_OK(st.end_pass(compute));
    for (int l = 0; l < 2; ++l)
        for (int e : pooled[l]) CHECK(is_home(l, e));
    CHECK_EQ(st.sp().full_steps, (int64_t)1);
    CHECK_EQ(st.sp().full_rows, (int64_t)2386);
    CHECK_EQ(st.sp().full_layers, (int64_t)2);
    CHECK_EQ(st.sp().full_units, (int64_t)2);
    CHECK_EQ(st.sp().full_bytes, 2 * MiB);
    CHECK_EQ(st.sp().full_pick_kept, (int64_t)2);
    CHECK_EQ(st.sp().full_pick_dropped, n_pooled - 2);
    CHECK_EQ(st.sp().stream_steps, (int64_t)0);
    /* lever SA's counters do not move for a full pass */
    CHECK_EQ(st.sahb().short_steps, (int64_t)0);
    CHECK_EQ(st.sahb().short_units, (int64_t)0);
    CHECK_EQ(st.sahb().pick_kept, (int64_t)0);
    CHECK_EQ(st.sahb().pick_dropped, (int64_t)0);

    /* CONTROL: stage_full_pick 0 = today's full plan, every pooled unit, counted as a full pass; no pick counted. */
    st.set_full(true, 0, false);
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    for (int l = 0; l < 2; ++l)
        for (int e : pooled[l]) CHECK(in_full(l, e));
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    for (int l = 0; l < 2; ++l)
        for (int e : pooled[l]) CHECK_EQ(std::memcmp(at(l, e), home[lw[l][(size_t)e]], (size_t)MiB), 0);
    CHECK_OK(st.end_pass(compute));
    CHECK_EQ(st.sp().full_steps, (int64_t)2);
    CHECK_EQ(st.sp().full_units, (int64_t)(2 + n_pooled));
    CHECK_EQ(st.sp().full_bytes, (2 + n_pooled) * MiB);
    CHECK_EQ(st.sp().full_pick_kept, (int64_t)2);
    CHECK_EQ(st.sp().full_pick_dropped, n_pooled - 2);

    /* CONTROL: the same pass with set_full false (an int8 engine never calls it) copies every pooled unit too and
     * counts nothing of lever SP: the pick is SP's alone. */
    st.set_full(false, 1, false);
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    for (int l = 0; l < 2; ++l)
        for (int e : pooled[l]) CHECK(in_full(l, e));
    CHECK_OK(st.end_pass(compute));
    CHECK_EQ(st.sp().full_steps, (int64_t)2);
    CHECK_EQ(st.sp().full_units, (int64_t)(2 + n_pooled));

    /* K: step 101 routes layer 0's second pooled expert only. Under pick 1 that one alone; under pick 2 both steps'. */
    int32_t d0[8] = {};
    d0[pooled[0][1]] = 1;
    st.note_routed(0, d0, 8, 101);
    st.set_full(true, 1, false);
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    CHECK(in_full(0, pooled[0][1]));
    CHECK(is_home(0, pooled[0][0]));
    CHECK(is_home(1, pooled[1][0]));
    CHECK_OK(st.end_pass(compute));
    st.set_full(true, 2, false);
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    CHECK(in_full(0, pooled[0][0]));
    CHECK(in_full(0, pooled[0][1]));
    CHECK(in_full(1, pooled[1][0]));
    CHECK_OK(st.end_pass(compute));
    for (int l = 0; l < 2; ++l)
        for (int e : pooled[l]) CHECK(is_home(l, e));
    CHECK_EQ(st.sp().full_steps, (int64_t)4);

    /* A stage_short pass is never a full one: lever SA's pick applies, lever SP counts nothing. */
    const PrefillStager::SpStats before = st.sp();
    b.n_tok = 1106;
    st.set_ring(st.ring_low());
    st.set_short(true, 1);
    st.set_full(true, 2, false);
    CHECK(st.begin_pass(&b));
    CHECK_OK(st.before_op(0, compute, &resync));
    CHECK(in_low(0, pooled[0][1]));
    CHECK(is_home(0, pooled[0][0]));
    CHECK_OK(st.end_pass(compute));
    CHECK_EQ(st.sahb().short_steps, (int64_t)1);
    CHECK_EQ(st.sp().full_steps, before.full_steps);
    CHECK_EQ(st.sp().full_units, before.full_units);
    CHECK_EQ(st.sp().full_pick_kept, before.full_pick_kept);

    /* stage_full_min: a full-plan step the engine left without a ring copies nothing; a stream step is counted when
     * the stager's own size rule would have armed it, not below min_rows. */
    st.set_short(false, 0);
    st.set_ring(nullptr);
    st.set_full(false, 0, true);
    b.n_tok = 2386;
    CHECK(!st.begin_pass(&b));
    CHECK(!st.staged());
    for (int l = 0; l < 2; ++l)
        for (int e : pooled[l]) CHECK(is_home(l, e));
    CHECK_EQ(st.sp().stream_steps, (int64_t)1);
    CHECK_EQ(st.sp().stream_rows, (int64_t)2386);
    CHECK_EQ(st.sp().full_steps, before.full_steps);
    b.n_tok = 32;                                       /* below min_rows (64): no stream step */
    CHECK(!st.begin_pass(&b));
    CHECK_EQ(st.sp().stream_steps, (int64_t)1);
    st.set_full(false, 0, false);                       /* unarmed for another reason: not SP's */
    b.n_tok = 2386;
    CHECK(!st.begin_pass(&b));
    CHECK_EQ(st.sp().stream_steps, (int64_t)1);
    CHECK_OK(rad_stream_sync(m.transfer_stream()));
    rad_stream_destroy(compute);
}

/* ---- lever HB (ds41-sahb, fn4 place_hb): the reserve by the long-memory prefill heat ----------------------------
 *
 * Fixture: experts 0-3 resident, 4-7 pooled; decode pin 0.5. Prompts route experts 5 and 6; decode rows route 0, 1
 * (the pinned core) and 2. Without the reserve the prompts' experts leave once their prefill heat decays and the
 * next prompt streams them; with place_hb 2 the reserve brings them in (ordinary swaps against the unprotected
 * residents, never the decode core) and keeps them, so the next prompt streams none -- the price is expert 2, which
 * decode wants, kept out. Back to 0 the ranking is today's again and 2 returns. A rank with the reserve and one
 * without stream unequal amounts for the same prompt: the balance lever. */
TEST(sahb_the_hb_reserve_keeps_the_prompts_experts_and_never_the_decode_core) {
    HeatFixture hf;
    HeatEngine h;
    HeatParams hp;
    hp.prefill_decay = 0.7f;
    hp.decode_pin = 0.5f;
    CHECK_OK(h.init(hf.plan, hp));
    REQUIRE(h.dual());
    int32_t e[8];
    for (int i = 0; i < 8; ++i) e[i] = hf.unit_of_expert(i);
    for (int i = 0; i < 4; ++i) REQUIRE(h.tier(e[i]) == Tier::VRAM);
    for (int i = 4; i < 8; ++i) REQUIRE(h.tier(e[i]) != Tier::VRAM);
    bool core_kept = true;
    std::vector<Swap> sw;
    auto step_apply = [&] {
        CHECK_OK(h.step(&sw));
        for (const Swap& s : sw) {
            core_kept = core_kept && s.demote != e[0] && s.demote != e[1];
            h.set_tier(s.promote, Tier::VRAM);
            h.set_tier(s.demote, Tier::HostPinned);
            h.set_busy(s.promote, false);
            h.set_busy(s.demote, false);
        }
    };
    const int32_t dec[8] = {4, 3, 2, 0, 0, 0, 0, 0};
    const int32_t pf[8] = {0, 0, 0, 0, 0, 40, 30, 0};
    auto decode = [&](int n) { for (int k = 0; k < n; ++k) { h.observe(0, dec, 8, 1.0f, 1.0f, 0.0f); step_apply(); } };
    auto prompt = [&] { h.observe(0, pf, 8, 1.0f, 0.0f, 1.0f); step_apply(); };
    auto streamed = [&] { return (int)(h.tier(e[5]) != Tier::VRAM) + (int)(h.tier(e[6]) != Tier::VRAM); };

    decode(1);
    for (int p = 0; p < 3; ++p) { prompt(); decode(6); }
    decode(40);
    /* Off: today's ranking. The prompts' experts left; expert 2 is back; nothing reserved. */
    const int streamed_off = streamed();
    CHECK(streamed_off >= 1);
    CHECK(h.tier(e[2]) == Tier::VRAM);
    CHECK_EQ(h.hb_reserve(), 0);
    CHECK_EQ(h.hb_stats().promotions, (int64_t)0);
    CHECK(h.heat_prefill_long(e[5]) > 0.0f && h.heat_prefill_long(e[6]) > 0.0f);   /* kept all along */
    CHECK(h.heat_prefill_long(e[2]) == 0.0f);

    /* place_hb 2: the next step takes the reserve, the next observe ranks by it, and swaps bring 5 and 6 in. */
    h.set_hb_reserve(2);
    CHECK_EQ(h.hb_reserve(), 2);
    decode(3);
    CHECK_EQ(streamed(), 0);
    CHECK(h.hb_stats().promotions >= (int64_t)streamed_off);
    CHECK_EQ(h.hb_stats().reserved, (int64_t)2);
    CHECK_EQ(h.hb_stats().resident, (int64_t)2);
    CHECK(h.tier(e[2]) != Tier::VRAM);                 /* the price: decode's expert 2 is out */
    /* They stay through a long decode stretch and more prompts. */
    decode(60);
    prompt();
    decode(20);
    CHECK_EQ(streamed(), 0);
    CHECK(h.tier(e[0]) == Tier::VRAM && h.tier(e[1]) == Tier::VRAM);
    CHECK(core_kept);

    /* The balance: a second rank with the same history and no reserve streams what the first no longer does. */
    {
        HeatEngine g;
        CHECK_OK(g.init(hf.plan, hp));
        std::vector<Swap> gs;
        auto g_apply = [&] {
            CHECK_OK(g.step(&gs));
            for (const Swap& s : gs) {
                g.set_tier(s.promote, Tier::VRAM);
                g.set_tier(s.demote, Tier::HostPinned);
                g.set_busy(s.promote, false);
                g.set_busy(s.demote, false);
            }
        };
        g.observe(0, dec, 8, 1.0f, 1.0f, 0.0f); g_apply();
        for (int p = 0; p < 3; ++p) {
            g.observe(0, pf, 8, 1.0f, 0.0f, 1.0f); g_apply();
            for (int k = 0; k < 6; ++k) { g.observe(0, dec, 8, 1.0f, 1.0f, 0.0f); g_apply(); }
        }
        for (int k = 0; k < 43 + 60; ++k) { g.observe(0, dec, 8, 1.0f, 1.0f, 0.0f); g_apply(); }
        g.observe(0, pf, 8, 1.0f, 0.0f, 1.0f); g_apply();
        for (int k = 0; k < 20; ++k) { g.observe(0, dec, 8, 1.0f, 1.0f, 0.0f); g_apply(); }
        const int g_streamed = (int)(g.tier(e[5]) != Tier::VRAM) + (int)(g.tier(e[6]) != Tier::VRAM);
        CHECK(g_streamed >= 1);
        CHECK(g.tier(e[2]) == Tier::VRAM);
    }

    /* Back to 0: no bonus from the next observe on; decode's expert 2 wins its slot back. */
    h.set_hb_reserve(0);
    decode(30);
    CHECK(h.tier(e[2]) == Tier::VRAM);
    CHECK(core_kept);
}

/* place_hb without the dual heat is refused by the engine (set_hb_reserve keeps 0). */
TEST(sahb_the_hb_reserve_needs_the_dual_heat) {
    HeatFixture hf;
    HeatEngine h;
    HeatParams hp;
    CHECK_OK(h.init(hf.plan, hp));
    REQUIRE(!h.dual());
    h.set_hb_reserve(4);
    CHECK_EQ(h.hb_reserve(), 0);
}

TEST(mover_reserves_from_the_weight_pool_rather_than_beside_it) {
    /* The production path. Pools has already allocated the weights pool as one block; allocating
     * beside it would spend the budget twice and surface later as an unrelated out-of-memory.
     * Reserving from Pools::weights() also means a promotion can never reach a KV block. */
    HeatFixture hf;
    Pools pools;
    Config c = hf.cfg;
    c.vram_kv_mib = 16;
    c.gpu_headroom_mib = 1;
    CHECK_OK(pools.configure(c, /*vram_capacity=*/0, &rad_malloc_allocator(),
                             &rad_malloc_allocator()));

    const int64_t weights_before = pools.weights().used();
    const int64_t host_before = pools.host_pinned().used();

    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(hf.f.prog, hf.plan, mc, &pools));

    /* Every byte the mover took came from the pools' budgets, none from KV. */
    CHECK(pools.weights().used() > weights_before);
    CHECK(pools.host_pinned().used() > host_before);
    CHECK_EQ(pools.kv().used(), (int64_t)0);
    CHECK(pools.weights().ok());
    CHECK(pools.host_pinned().ok());
    for (rad_weight w = 1; (size_t)w < hf.f.prog.weights.size(); ++w)
        CHECK(m.residency()->lookup(w)->ptr != nullptr);
}

TEST(mover_declines_to_move_under_a_static_plan) {
    Fixture f;
    std::vector<rad_weight> ex;
    build_moe(f, 8, 1 * MiB, &ex);
    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 5;
    c.host_pool_mib = 64;
    c.deterministic = true;
    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));

    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, p, mc));
    Swap s{0, 1};
    CHECK_OK(m.issue(s, nullptr));
    CHECK_EQ(m.stats().promotions, (uint64_t)0);
    CHECK_EQ(m.stats().h2d_bytes, (uint64_t)0);
}

TEST(the_plan_report_names_every_class_once) {
    Fixture f;
    std::vector<rad_weight> ex;
    build_moe(f, 8, 1 * MiB, &ex);
    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 5;
    c.host_pool_mib = 64;
    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));

    const std::string r = p.report(f.prog);
    /* Eight experts, one line: the class key collapses indexed weights in the report. */
    size_t n = 0, at = 0;
    const std::string key = "blk.*.ffn_gate_exps.*.weight";
    while ((at = r.find(key, at)) != std::string::npos) { ++n; at += key.size(); }
    CHECK_EQ((int)n, 1);
    CHECK(r.find("token_embd.weight") != std::string::npos);
    CHECK(r.find("zero-copy") != std::string::npos);
    CHECK(r.find("expert_tiered") != std::string::npos);
}

/* ================================================================== the planner's own helpers
 *
 * Small functions the planner is built from, where two components must agree or a budget
 * overruns a pool. The mover, the report and the budget resolver call them instead of rederiving
 * the answer, so they are tested directly.
 */

TEST(the_strategy_names_round_trip_and_an_unknown_one_is_refused) {
    for (Strategy s : { Strategy::AllVram, Strategy::LayerOffload, Strategy::ExpertTiered,
                        Strategy::Auto }) {
        Strategy back = Strategy::Auto;
        CHECK_OK(strategy_parse(strategy_name(s), &back));
        CHECK((int)back == (int)s);
    }
    /* These spellings are the --placement flag's legal set, so they are pinned literally. */
    CHECK_EQ(std::string(strategy_name(Strategy::AllVram)), std::string("all_vram"));
    CHECK_EQ(std::string(strategy_name(Strategy::LayerOffload)), std::string("layer_offload"));
    CHECK_EQ(std::string(strategy_name(Strategy::ExpertTiered)), std::string("expert_tiered"));
    CHECK_EQ(std::string(strategy_name(Strategy::Auto)), std::string("auto"));

    /* *out is untouched on a refusal, so a caller ignoring the status keeps its prior value. */
    Strategy keep = Strategy::ExpertTiered;
    CHECK_EQ(strategy_parse("layerOffload", &keep), RAD_E_INVAL);
    CHECK((int)keep == (int)Strategy::ExpertTiered);
    CHECK_EQ(strategy_parse("", &keep), RAD_E_INVAL);
    CHECK_EQ(strategy_parse(nullptr, &keep), RAD_E_INVAL);
    CHECK((int)keep == (int)Strategy::ExpertTiered);
    CHECK_EQ(strategy_parse("all_vram", nullptr), RAD_E_INVAL);
}

/* The strongest access class in a group decides the group's, so this ordering keeps the heat
 * engine from demoting what the next token needs. VOCAB ranks equal to per-token: lm_head and the
 * embedding are read every token, and are a separate class only for their size and the gather. */
TEST(access_strength_orders_the_classes_and_is_pessimistic_about_an_unknown_one) {
    CHECK_EQ(access_strength(RAD_ACCESS_PER_TOKEN), access_strength(RAD_ACCESS_VOCAB));
    CHECK(access_strength(RAD_ACCESS_PER_TOKEN) > access_strength(RAD_ACCESS_PER_REQUEST));
    CHECK(access_strength(RAD_ACCESS_PER_REQUEST) > access_strength(RAD_ACCESS_CONDITIONAL));
    CHECK(access_strength(RAD_ACCESS_CONDITIONAL) > access_strength(RAD_ACCESS_RARE));
    CHECK_EQ(access_strength(RAD_ACCESS_RARE), 0);

    /* An unknown access class (from a newer plugin) is treated as per-token, not as rare as a
       zero default would. */
    CHECK_EQ(access_strength(9999), access_strength(RAD_ACCESS_PER_TOKEN));
    CHECK_EQ(access_strength(-1), access_strength(RAD_ACCESS_PER_TOKEN));
}

/* The stored layout is what occupies a tier. A kernel that re-layouts its weights may store a
 * different byte count than the declared shape, so budgeting the logical size would short the
 * pool. */
TEST(weight_bytes_prefers_the_stored_layout_then_the_logical_then_the_shape) {
    WeightInfo w;
    w.decl.dtype = RAD_BF16;
    w.decl.rank = 2;
    w.decl.shape[0] = 4;
    w.decl.shape[1] = 8;
    /* Nothing resolved yet: the declared dtype and shape, as in planner unit-test fixtures. */
    CHECK_EQ(weight_bytes(w), (int64_t)(4 * 8 * 2));

    w.logical_bytes = 100;
    CHECK_EQ(weight_bytes(w), 100ll);
    w.stored_bytes = 160;                 /* the layout pass re-laid this one out */
    CHECK_EQ(weight_bytes(w), 160ll);

    /* A rank-0 weight has no elements, not one. */
    WeightInfo z;
    z.decl.dtype = RAD_BF16;
    z.decl.rank = 0;
    CHECK_EQ(weight_bytes(z), 0ll);
}

/* The footprint must agree with the planner: the VRAM budget resolver calls it before a Planner
 * exists and gives the planner a budget computed from it. It must reproduce the unit grouping, the
 * per-unit alignment and the mapped-tier pin. */
TEST(the_weight_footprint_splits_statics_from_the_elastic_expert_plane) {
    Fixture f;
    std::vector<rad_weight> experts;
    build_moe(f, /*n=*/4, /*each=*/2 * MiB, &experts);

    WeightFootprint fp;
    weight_footprint(f.prog, &fp, TablePlacement::Vram, TablePlacement::Disk, false, true);

    /* One model-level weight and four experts: five units. */
    CHECK_EQ(fp.n_units, 5ll);
    CHECK_EQ(fp.statics, 1 * MiB);
    CHECK_EQ(fp.experts, 4 * 2 * MiB);
    CHECK_EQ(fp.mapped, 0ll);

    /* Every weight is in exactly one bucket; one counted twice or not at all would silently skew
       the budget by its size. */
    int64_t declared = 0;
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w)
        declared += weight_bytes(f.prog.weights[w]);
    CHECK_EQ(fp.statics + fp.experts + fp.mapped + fp.hosted, declared);
}

TEST(weights_in_one_layer_are_one_unit_and_are_aligned_once_each) {
    /* Two weights in each of two layers, at a size not a multiple of the unit alignment, so the
       padding shows in the total. */
    Fixture f;
    const int64_t odd = 1000;
    for (int l = 0; l < 2; ++l) {
        const rad_weight a = f.weight("blk." + std::to_string(l) + ".attn.weight", odd,
                                      RAD_ACCESS_PER_TOKEN, l, -1);
        const rad_weight b = f.weight("blk." + std::to_string(l) + ".ffn.weight", odd,
                                      RAD_ACCESS_PER_TOKEN, l, -1);
        f.op("gemm", { a, b }, false);
    }

    WeightFootprint fp;
    weight_footprint(f.prog, &fp, TablePlacement::Vram, TablePlacement::Disk, false, true);
    CHECK_EQ(fp.n_units, 2ll);              /* the declared group is the unit, not the weight */

    /* One align_up inside the unit and one for the unit, as Mover::init spends the slab. Raw byte
       sums would fall short by an alignment per unit and overrun the weights pool on large MoEs. */
    const int64_t per_unit = align_up(align_up(odd, RAD_ALIGN_UNIT) + odd, RAD_ALIGN_UNIT);
    CHECK_EQ(fp.statics, 2 * per_unit);
    CHECK(fp.statics > 4 * odd);
}

/* A weight no device kernel can read never enters a pool, and its whole unit goes with it, since
 * a unit is what moves. Counting it against VRAM would reserve card memory for something read only
 * in the container's mapping. */
TEST(a_weight_with_no_device_band_takes_its_whole_unit_to_the_mapped_tier) {
    Fixture f;
    /* Layer 0 has two weights; the op reading one of them has only a host kernel. */
    const rad_weight a = f.weight("blk.0.a.weight", 4 * MiB, RAD_ACCESS_PER_TOKEN, 0, -1);
    const rad_weight b = f.weight("blk.0.b.weight", 2 * MiB, RAD_ACCESS_PER_TOKEN, 0, -1);
    f.op("gemm", { a }, /*host_kernel=*/false);

    f.host_op("host_op", { b });

    WeightFootprint fp;
    weight_footprint(f.prog, &fp, TablePlacement::Vram, TablePlacement::Disk, false, true);
    CHECK_EQ(fp.n_units, 1ll);
    CHECK_EQ(fp.statics, 0ll);
    CHECK_EQ(fp.mapped, 6 * MiB);          /* both weights: the unit is what moves */
}

/* On the host backend the weights pool is host memory, so a host-only weight stays in the
 * container's mapping only if it is stored as its kernel reads it. One its host kernel widens at
 * load takes a copy in the pool instead, and the footprint counts it the same way. */
TEST(on_the_host_backend_a_converted_host_only_weight_takes_a_pool_copy) {
    Fixture f;
    const rad_weight direct = f.weight("blk.0.a.weight", 4 * MiB, RAD_ACCESS_PER_TOKEN, 0, -1);
    const rad_weight widened = f.weight("output_norm.weight", 2 * MiB, RAD_ACCESS_PER_TOKEN, -1, -1);
    f.prog.weights[widened].widen = true;
    for (rad_weight w : { direct, widened }) f.host_op("host_op", { w });

    WeightFootprint card, host;
    weight_footprint(f.prog, &card, TablePlacement::Vram, TablePlacement::Disk, false, true);
    weight_footprint(f.prog, &host, TablePlacement::Vram, TablePlacement::Disk, true, true);
    CHECK_EQ(card.mapped, 6 * MiB);          /* on a card both stay in the mapping */
    CHECK_EQ(card.statics, 0ll);
    CHECK_EQ(host.mapped, 4 * MiB);
    CHECK_EQ(host.statics, 2 * MiB);         /* the widened one is the pool's */

    Config cfg = base_config();
    cfg.vram_weights_mib = 8;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    in.host_backend = true;
    CHECK_OK(Planner(in).plan(&plan));
    CHECK(plan.weight[direct].tier == Tier::Mapped);
    CHECK(plan.weight[widened].tier == Tier::VRAM);   /* the weights pool, host memory here */

    /* A checkpoint served directly has no container mapping, so on the host backend both take a
     * pool copy and the footprint counts both, or the planner would overfill the pool. */
    WeightFootprint ckpt;
    weight_footprint(f.prog, &ckpt, TablePlacement::Vram, TablePlacement::Disk, true, false);
    CHECK_EQ(ckpt.mapped, 0ll);
    CHECK_EQ(ckpt.statics, 6 * MiB);
    Plan cplan;
    PlannerInput cin{&f.prog, &cfg, 0, 1, nullptr, 0};
    cin.host_backend = true;
    cin.container = false;
    CHECK_OK(Planner(cin).plan(&cplan));
    CHECK(cplan.weight[direct].tier == Tier::VRAM);
    CHECK(cplan.weight[widened].tier == Tier::VRAM);
}

/* On the host backend an op may read a weight from the container's mapping beside one its kernel
 * converted into the pool (Flash-Next's hc_read: a gain read as stored, mixing matrices joined at
 * load). Both are host memory and the op runs its host kernel, so the plan reports no site
 * disagreement, which on a card would mean the op cannot run. */
TEST(on_the_host_backend_an_op_reads_a_mapped_and_a_pooled_weight_together) {
    Fixture f;
    const rad_weight gain = f.weight("blk.0.hc_norm.weight", 1 * MiB, RAD_ACCESS_PER_TOKEN, 0, -1);
    const rad_weight mix = f.weight("blk.0.hc_down.weight", 2 * MiB, RAD_ACCESS_PER_TOKEN, -1, -1);
    f.prog.weights[mix].widen = true;
    f.host_op("hc_read", { gain, mix });

    Config cfg = base_config();
    cfg.vram_weights_mib = 8;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    in.host_backend = true;
    int rc = 0;
    const std::string err = stderr_of([&] { rc = Planner(in).plan(&plan); });
    CHECK_OK(rc);
    CHECK(plan.weight[gain].tier == Tier::Mapped);
    CHECK(plan.weight[mix].tier == Tier::VRAM);   /* the weights pool, host memory here */
    for (const std::string& n : plan.notes) CHECK(!has(n, "no site serves both"));
    CHECK(!has(err, "mixes a mapped weight"));
}

/* A unit that cannot be read from the mapping is one misfit, however many weights it groups. */
TEST(a_mapped_unit_that_cannot_be_read_in_place_is_counted_once) {
    Fixture f;
    const rad_weight a = f.weight("blk.0.a.weight", 4 * MiB, RAD_ACCESS_PER_TOKEN, 0, -1);
    const rad_weight b = f.weight("blk.0.b.weight", 2 * MiB, RAD_ACCESS_PER_TOKEN, 0, -1);
    f.prog.weights[a].widen = true;
    f.prog.weights[b].widen = true;
    f.host_op("host_op", { a, b });

    Config cfg = base_config();
    cfg.vram_weights_mib = 8;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    (void)Planner(in).plan(&plan);
    CHECK(plan.weight[a].tier == Tier::Mapped);
    REQUIRE_EQ(plan.unfit.size(), (size_t)1);
    CHECK_EQ(plan.unfit[0].count, 1ll);
    CHECK_EQ(plan.unfit[0].bytes, plan.units[(size_t)plan.weight[a].unit].bytes);
}

/* --embedding-placement fixture: the embedding is read by `embed_lookup`, as every arch declares
 * it, and the head by a GEMM; the flag moves only the former. */
void build_dense_lookup(Fixture& f, int layers, int64_t per_layer, int64_t emb = 1 * MiB) {
    const rad_weight m = f.weight("token_embd.weight", emb, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed_lookup", {m}, false);
    for (int l = 0; l < layers; ++l) {
        const rad_weight w = f.weight("blk." + std::to_string(l) + ".ffn_down.weight", per_layer,
                                      RAD_ACCESS_PER_TOKEN, l, -1);
        f.op("gemm", {w}, false);
    }
    const rad_weight o = f.weight("output.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("logits_gemm", {o}, false);
}

/* An n-gram table: model-level, read only by `embed_lookup_q`, which only a host kernel serves. */
rad_weight add_ngram_table(Fixture& f, int64_t bytes) {
    const rad_weight t = f.weight("ngram.weight", bytes, RAD_ACCESS_VOCAB, -1, -1);
    f.host_op("embed_lookup_q", { t });
    return t;
}

/* Tables are identified by their readers: a model-level weight read only by embed_lookup is the
 * embedding, one read only by embed_lookup_q an n-gram table. A head read by a GEMM is neither, and
 * neither is a table also read by a GEMM (a tied head would stream over the link every step).
 * Placed in RAM, the embedding moves from statics to hosted, since the resolver sizes a derived
 * weight budget from the statics. */
TEST(the_placement_flags_find_their_tables_by_what_reads_them) {
    Fixture f;
    build_dense_lookup(f, /*layers=*/2, /*per_layer=*/4 * MiB);
    add_ngram_table(f, 8 * MiB);

    WeightFootprint fp;
    weight_footprint(f.prog, &fp, TablePlacement::Vram, TablePlacement::Disk, false, true);
    CHECK_EQ(fp.embedding, 1 * MiB);
    CHECK_EQ(fp.ngram, 8 * MiB);
    CHECK(!fp.ngram_device);
    CHECK_EQ(fp.hosted, 0ll);
    CHECK_EQ(fp.statics, 2 * 4 * MiB + 2 * MiB);
    CHECK_EQ(fp.mapped, 8 * MiB);

    weight_footprint(f.prog, &fp, TablePlacement::Ram, TablePlacement::Disk, false, true);
    CHECK_EQ(fp.embedding, 1 * MiB);
    CHECK_EQ(fp.hosted, 1 * MiB);
    CHECK_EQ(fp.statics, 2 * 4 * MiB + 1 * MiB);

    CHECK(is_embedding_table(f.prog, 1));
    CHECK(!is_embedding_table(f.prog, 2));                 /* a layer's GEMM operand */
    CHECK(!is_embedding_table(f.prog, 4));                 /* the head */
    CHECK(is_ngram_table(f.prog, 5));
    CHECK(!is_ngram_table(f.prog, 1));

    /* A head tied to the table: one weight read by both the lookup and the logits GEMM. */
    Fixture t;
    const rad_weight m = t.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    t.op("embed_lookup", {m}, false);
    t.op("logits_gemm", {m}, false);
    CHECK(!is_embedding_table(t.prog, m));
    weight_footprint(t.prog, &fp, TablePlacement::Ram, TablePlacement::Disk, false, true);
    CHECK_EQ(fp.embedding, 0ll);
    CHECK_EQ(fp.hosted, 0ll);
}

/* Lever VA "emb": RADIANCE_DS41_EMB_RAM=1 makes a model-level table read only by embed_lookup_ggml (a
 * token embedding in llama.cpp's blocks, DeepSeek-V4.1's) a token embedding the placement flag
 * moves, as embed_lookup's; unset, it is not one (the start keeps it on the card, as before). A table
 * a GEMM also reads stays out either way. */
TEST(a_ggml_token_table_is_an_embedding_only_under_its_switch) {
    Fixture f;
    const rad_weight m = f.weight("token_embd.weight", 2 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed_lookup_ggml", {m}, false);
    f.op("embed_lookup_ggml", {m}, false);          /* a drafter's lookup of the same table */
    const rad_weight w = f.weight("blk.0.ffn_down.weight", 4 * MiB, RAD_ACCESS_PER_TOKEN, 0, -1);
    f.op("gemm", {w}, false);
    const rad_weight o = f.weight("output.weight", 2 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("logits_gemm_ggml", {o}, false);
    Fixture t;                                       /* tied: the lookup and the head */
    const rad_weight tm = t.weight("token_embd.weight", 2 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    t.op("embed_lookup_ggml", {tm}, false);
    t.op("logits_gemm_ggml", {tm}, false);

    WeightFootprint fp;
    unsetenv("RADIANCE_DS41_EMB_RAM");
    CHECK(!embed_ggml_table());
    CHECK(!is_embedding_table(f.prog, m));
    weight_footprint(f.prog, &fp, TablePlacement::Ram, TablePlacement::Disk, false, true);
    CHECK_EQ(fp.embedding, 0ll);
    CHECK_EQ(fp.hosted, 0ll);
    const int64_t statics_off = fp.statics;

    setenv("RADIANCE_DS41_EMB_RAM", "1", 1);
    CHECK(embed_ggml_table());
    CHECK(is_embedding_table(f.prog, m));
    CHECK(!is_embedding_table(f.prog, w));
    CHECK(!is_embedding_table(f.prog, o));
    CHECK(!is_embedding_table(t.prog, tm));
    weight_footprint(f.prog, &fp, TablePlacement::Ram, TablePlacement::Disk, false, true);
    CHECK_EQ(fp.embedding, 2 * MiB);
    CHECK_EQ(fp.hosted, 2 * MiB);
    CHECK_EQ(fp.statics, statics_off - 2 * MiB);
    /* Placed in RAM: the pinned pool, read in place by the card. */
    Config c = base_config();
    c.placement = "all_vram";
    c.vram_weights_mib = 8;
    c.host_pool_mib = 4;
    c.embedding_placement = TablePlacement::Ram;
    c.embedding_resolved = TablePlacement::Ram;
    Plan plan;
    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    CHECK(plan.weight[m].tier == Tier::HostPinned);
    CHECK(plan.weight[m].site == Site::DeviceZeroCopy);
    CHECK_EQ(plan.embedding_host_bytes, 2 * MiB);
    setenv("RADIANCE_DS41_EMB_RAM", "0", 1);
    CHECK(!embed_ggml_table());
    unsetenv("RADIANCE_DS41_EMB_RAM");
}

TEST(embedding_ram_goes_to_the_pinned_pool_read_in_place_and_costs_no_vram) {
    Fixture f;
    build_dense_lookup(f, /*layers=*/2, /*per_layer=*/4 * MiB);
    Config cfg = base_config();
    cfg.placement = "all_vram";
    cfg.vram_weights_mib = 9;           /* exactly the layers and the head, not the embedding */
    cfg.host_pool_mib = 2;
    cfg.embedding_placement = TablePlacement::Ram;
    cfg.embedding_resolved = TablePlacement::Ram;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));

    const rad_weight emb = 1;           /* declared first */
    CHECK(plan.weight[emb].tier == Tier::HostPinned);
    CHECK(plan.weight[emb].site == Site::DeviceZeroCopy);
    CHECK(!plan.units[(size_t)plan.weight[emb].unit].movable);
    CHECK_EQ(plan.embedding_host_bytes, 1 * MiB);
    for (rad_weight w = 2; (size_t)w < f.prog.weights.size(); ++w)
        CHECK(plan.weight[w].tier == Tier::VRAM);

    /* Vram keeps it with the other weights. */
    cfg.embedding_resolved = TablePlacement::Vram;
    cfg.vram_weights_mib = 10;
    Plan plan2;
    CHECK_OK(Planner(in).plan(&plan2));
    CHECK(plan2.weight[emb].tier == Tier::VRAM);
    CHECK_EQ(plan2.embedding_host_bytes, 0ll);
}

/* The embedding gets its own room: the resolver sizes Config::embedding_host_mib on top of
 * --host-pool-mib, so a dense model with no pool still places the table, and the experts keep all
 * of --host-pool-mib after the table is pinned. */
TEST(embedding_ram_brings_its_own_room_beside_the_host_pool) {
    Fixture f;
    build_dense_lookup(f, /*layers=*/2, /*per_layer=*/4 * MiB);
    Config cfg = base_config();
    cfg.placement = "all_vram";
    cfg.vram_weights_mib = 9;
    cfg.host_pool_mib = 0;              /* no weights pool */
    cfg.embedding_host_mib = 1;
    cfg.embedding_resolved = TablePlacement::Ram;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    CHECK(plan.weight[1].tier == Tier::HostPinned);
    CHECK_EQ(plan.host_budget, 0ll);

    cfg.host_pool_mib = 3;
    Plan plan2;
    CHECK_OK(Planner(in).plan(&plan2));
    CHECK(plan2.weight[1].tier == Tier::HostPinned);
    CHECK_EQ(plan2.host_budget, 3 * MiB);  /* --host-pool-mib, whole */
}

/* An encoder tower as architectures declare one: a stem and a merger at model level, one layer
 * unit per block numbered past the text layers, every weight read once per request. */
void add_tower(Fixture& f, int first_layer, int blocks, int64_t per_block) {
    const rad_weight s = f.weight("v.patch_embd.weight", 1 * MiB, RAD_ACCESS_PER_REQUEST, -1, -1);
    f.op("vit_gemm", {s}, false);
    for (int b = 0; b < blocks; ++b) {
        const rad_weight w = f.weight("v.blk." + std::to_string(b) + ".attn_qkv.weight", per_block,
                                      RAD_ACCESS_PER_REQUEST, first_layer + b, -1);
        f.op("vit_gemm", {w}, false);
    }
    const rad_weight m = f.weight("v.merger.weight", 1 * MiB, RAD_ACCESS_PER_REQUEST, -1, -1);
    f.op("vit_gemm", {m}, false);
}

/* The tower is identified by its access class at every level: the footprint counts every unit
 * whose weights are all per-request, model-level and per-block alike, within the statics (the
 * resolver subtracts it from them). */
TEST(the_footprint_counts_an_encoder_tower_at_every_level) {
    Fixture f;
    build_dense_lookup(f, /*layers=*/2, /*per_layer=*/4 * MiB);
    add_tower(f, /*first_layer=*/2, /*blocks=*/3, /*per_block=*/2 * MiB);
    WeightFootprint fp;
    weight_footprint(f.prog, &fp, TablePlacement::Vram, TablePlacement::Disk, false, true);
    CHECK_EQ(fp.tower, 1 * MiB + 3 * 2 * MiB + 1 * MiB);
    CHECK_EQ(fp.statics, 2 * 4 * MiB + 2 * MiB + fp.tower);

    Fixture t;
    build_dense_lookup(t, /*layers=*/2, /*per_layer=*/4 * MiB);
    weight_footprint(t.prog, &fp, TablePlacement::Vram, TablePlacement::Disk, false, true);
    CHECK_EQ(fp.tower, 0ll);
}

/* A tower's own lookup table: model-level, read once a request and only by embed_lookup, like
 * Gemma 4's patch-position tables. Both the embedding's test and the tower's take it. */
rad_weight add_tower_lookup(Fixture& f, int64_t bytes) {
    const rad_weight t = f.weight("v.pos_x.weight", bytes, RAD_ACCESS_PER_REQUEST, -1, -1);
    f.op("embed_lookup", {t}, false);
    return t;
}

/* Both tables in RAM: pin_embedding pins the tower's lookup table and pin_towers skips it, so the
 * split Engine::plan makes (the statics less the embedding and less tower_pin_bytes) is what the
 * planner keeps on the card, and every text weight stays there. Taking the table out twice
 * leaves the split short by it, and auto offloads the last layers in issue order. With the
 * embedding on the card the table stays with the tower. */
TEST(a_tower_lookup_table_the_embedding_pins_leaves_the_card_once) {
    Fixture f;
    build_dense_lookup(f, /*layers=*/2, /*per_layer=*/4 * MiB);
    add_tower(f, /*first_layer=*/2, /*blocks=*/3, /*per_block=*/2 * MiB);
    const rad_weight pos = add_tower_lookup(f, 1 * MiB);
    WeightFootprint fp;
    weight_footprint(f.prog, &fp, TablePlacement::Vram, TablePlacement::Disk, false, true);
    CHECK_EQ(fp.embedding, 1 * MiB + 1 * MiB);                      /* the token table and pos */
    CHECK_EQ(fp.tower, 1 * MiB + 3 * 2 * MiB + 1 * MiB + 1 * MiB);  /* stem, blocks, merger, pos */
    CHECK_EQ(fp.tower_lookup, 1 * MiB);
    CHECK_EQ(tower_pin_bytes(fp, TablePlacement::Vram), fp.tower);

    const int64_t emb = fp.embedding, towers = tower_pin_bytes(fp, TablePlacement::Ram);
    Config cfg = base_config();
    cfg.placement = "auto";
    cfg.vram_weights_mib = (fp.statics - emb - towers) / MiB;       /* the layers and the head */
    cfg.host_pool_mib = 0;
    cfg.embedding_placement = TablePlacement::Ram;
    cfg.embedding_resolved = TablePlacement::Ram;
    cfg.embedding_host_mib = emb / MiB;
    cfg.tower_resolved = TablePlacement::Ram;
    cfg.tower_host_mib = towers / MiB;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    CHECK(plan.strategy == Strategy::AllVram);
    CHECK(plan.weight[pos].tier == Tier::HostPinned);
    CHECK_EQ(plan.embedding_host_bytes, emb);
    CHECK_EQ(plan.tower_host_bytes, towers);
    CHECK_EQ(plan.host_budget, 0ll);
    int64_t vram = 0;
    for (const MoveUnit& mu : plan.units)
        if (mu.tier == Tier::VRAM) vram += mu.slot_bytes;
    CHECK_EQ(vram, cfg.vram_weights_mib * MiB);

    /* The table taken out of the statics twice: a table short, and the tail leaves the card. */
    cfg.vram_weights_mib = (fp.statics - emb - fp.tower) / MiB;
    Plan plan2;
    CHECK(Planner(in).plan(&plan2) < 0);
    CHECK(plan2.strategy == Strategy::LayerOffload);

    /* The embedding on the card: pin_towers pins the table with the rest of the tower. */
    const int64_t whole = tower_pin_bytes(fp, TablePlacement::Vram);
    Config vc = base_config();
    vc.placement = "auto";
    vc.vram_weights_mib = (fp.statics - whole) / MiB;
    vc.host_pool_mib = 0;
    vc.embedding_placement = TablePlacement::Vram;
    vc.embedding_resolved = TablePlacement::Vram;
    vc.tower_resolved = TablePlacement::Ram;
    vc.tower_host_mib = whole / MiB;
    Plan plan3;
    PlannerInput vin{&f.prog, &vc, 0, 1, nullptr, 0};
    CHECK_OK(Planner(vin).plan(&plan3));
    CHECK(plan3.strategy == Strategy::AllVram);
    CHECK(plan3.weight[pos].tier == Tier::HostPinned);
    CHECK_EQ(plan3.embedding_host_bytes, 0ll);
    CHECK_EQ(plan3.tower_host_bytes, whole);
    CHECK_EQ(plan3.host_budget, 0ll);
}

/* --vision-tower-placement ram: every tower unit goes to the pinned pool, read in place, before
 * any strategy runs, so a weights budget sized for the text model alone still plans and keeps the
 * text model on the card. Vram keeps the tower with the other weights. */
TEST(tower_ram_pins_every_tower_unit_in_the_pool_and_costs_no_vram) {
    Fixture f;
    build_dense_lookup(f, /*layers=*/2, /*per_layer=*/4 * MiB);
    const size_t first_tower = f.prog.weights.size();
    add_tower(f, /*first_layer=*/2, /*blocks=*/3, /*per_block=*/2 * MiB);
    Config cfg = base_config();
    cfg.placement = "all_vram";
    cfg.vram_weights_mib = 10;          /* exactly the text model: layers, embedding and head */
    cfg.host_pool_mib = 0;
    cfg.tower_resolved = TablePlacement::Ram;
    cfg.tower_host_mib = 8;             /* the resolver's room beside the pool */
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w) {
        if ((size_t)w < first_tower) {
            CHECK(plan.weight[w].tier == Tier::VRAM);
            continue;
        }
        CHECK(plan.weight[w].tier == Tier::HostPinned);
        CHECK(plan.weight[w].site == Site::DeviceZeroCopy);
        const MoveUnit& mu = plan.units[(size_t)plan.weight[w].unit];
        CHECK(!mu.movable);
        CHECK(mu.preplaced());
    }
    CHECK_EQ(plan.tower_host_bytes, 8 * MiB);
    CHECK_EQ(plan.forced_host_used, 8 * MiB);
    CHECK_EQ(plan.host_budget, 0ll);
    CHECK(plan.report(f.prog).find("--vision-tower-placement ram") != std::string::npos);

    cfg.tower_resolved = TablePlacement::Vram;
    cfg.tower_host_mib = 0;
    cfg.vram_weights_mib = 18;
    Plan plan2;
    CHECK_OK(Planner(in).plan(&plan2));
    for (rad_weight w = 1; (size_t)w < f.prog.weights.size(); ++w)
        CHECK(plan2.weight[w].tier == Tier::VRAM);
    CHECK_EQ(plan2.tower_host_bytes, 0ll);
}

/* A tower too large for its room is refused, and so is ram for a program with no tower (the
 * resolver only picks Ram when the footprint found one, so that is a wiring fault). */
TEST(tower_ram_refuses_a_pool_too_small_and_a_program_with_no_tower) {
    Fixture f;
    build_dense_lookup(f, /*layers=*/2, /*per_layer=*/4 * MiB);
    add_tower(f, /*first_layer=*/2, /*blocks=*/3, /*per_block=*/2 * MiB);
    Config cfg = base_config();
    cfg.placement = "all_vram";
    cfg.vram_weights_mib = 10;
    cfg.host_pool_mib = 0;
    cfg.tower_resolved = TablePlacement::Ram;
    cfg.tower_host_mib = 7;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_EQ(Planner(in).plan(&plan), RAD_E_NOMEM);

    Fixture t;
    build_dense_lookup(t, /*layers=*/2, /*per_layer=*/4 * MiB);
    cfg.tower_host_mib = 8;
    Plan plan2;
    PlannerInput tin{&t.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_EQ(Planner(tin).plan(&plan2), RAD_E_STATE);
}

/* A table that is not a whole number of pages still leaves the report's pinned total consistent:
 * the pool slot is charged rounded up while the tier total counts weight bytes, so the report
 * subtracts the same weight bytes it added. */
TEST(the_report_counts_a_hosted_embedding_once_in_one_unit) {
    Fixture f;
    build_dense_lookup(f, /*layers=*/1, /*per_layer=*/4 * MiB, /*emb=*/3 * MiB + 100);
    Config cfg = base_config();
    cfg.placement = "all_vram";
    cfg.host_pool_mib = 8;
    cfg.embedding_resolved = TablePlacement::Ram;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    CHECK_EQ(plan.forced_host_used, 3 * MiB + 100);
    CHECK(plan.embedding_host_bytes >= plan.forced_host_used);
    const std::string r = plan.report(f.prog);
    const size_t at = r.find("host pinned");
    CHECK(at != std::string::npos);
    if (at != std::string::npos) {
        const std::string line = r.substr(at, r.find('\n', at) - at);
        CHECK(line.find('-') == std::string::npos);           /* no negative total */
    }
    CHECK(r.find("--embedding-placement ram") != std::string::npos);
}

/* Ram resolved for a program with no table read only by embed_lookup means the budget was split
 * for a different program; the plan refuses rather than keep the table on a split without it. */
TEST(embedding_ram_with_no_table_to_place_is_refused) {
    Fixture t;
    const rad_weight m = t.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    t.op("embed_lookup", {m}, false);
    t.op("logits_gemm", {m}, false);
    Config cfg = base_config();
    cfg.placement = "all_vram";
    cfg.host_pool_mib = 4;
    cfg.embedding_resolved = TablePlacement::Ram;
    Plan plan;
    PlannerInput in{&t.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_EQ(Planner(in).plan(&plan), RAD_E_STATE);
    CHECK(!plan.notes.empty());
    CHECK(plan.weight[m].tier == Tier::VRAM);
}

TEST(embedding_ram_that_does_not_fit_the_host_pool_is_refused_with_the_plan_filled_in) {
    Fixture f;
    build_dense_lookup(f, /*layers=*/1, /*per_layer=*/4 * MiB);
    Config cfg = base_config();
    cfg.placement = "all_vram";
    cfg.host_pool_mib = 0;              /* nowhere to put it */
    cfg.embedding_resolved = TablePlacement::Ram;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_EQ(Planner(in).plan(&plan), RAD_E_NOMEM);
    CHECK_EQ(plan.weight.size(), f.prog.weights.size());   /* finish() ran, so the report prints */
    CHECK(!plan.notes.empty());
}

/* --ngram-placement ram keeps the table on the mapped tier (counted by no pool) and names the
 * load-time copy: the reason says where rows come from, the report what the copy costs in RAM. */
TEST(ngram_ram_stays_mapped_and_reports_the_copy) {
    Fixture f;
    build_dense_lookup(f, /*layers=*/1, /*per_layer=*/4 * MiB);
    const rad_weight t = add_ngram_table(f, 8 * MiB);
    Config cfg = base_config();
    cfg.placement = "all_vram";
    cfg.ngram_resolved = TablePlacement::Ram;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    CHECK(plan.weight[t].tier == Tier::Mapped);
    CHECK(plan.weight[t].site == Site::Host);
    CHECK_EQ(plan.ngram_copy_bytes, 8 * MiB);
    CHECK(std::string(plan.weight[t].reason).find("--ngram-placement ram") != std::string::npos);
    CHECK(plan.report(f.prog).find("n-gram copy") != std::string::npos);

    cfg.ngram_resolved = TablePlacement::Disk;
    Plan plan2;
    CHECK_OK(Planner(in).plan(&plan2));
    CHECK_EQ(plan2.ngram_copy_bytes, 0ll);
    CHECK(plan2.report(f.prog).find("n-gram copy") == std::string::npos);
}

/* An n-gram table read by both a device and a host kernel: --ngram-placement decides where it is
 * and so who gathers. vram counts and places it with the statics; ram keeps it mapped at the
 * zero-copy site (the pinned copy a card reads) and reports the copy; disk keeps it mapped at the
 * host site, where the host gather reads the container. */
TEST(an_ngram_table_a_device_kernel_reads_goes_where_the_placement_says) {
    Fixture f;
    build_dense_lookup(f, /*layers=*/1, /*per_layer=*/4 * MiB);
    const rad_weight t = f.weight("ngram.weight", 8 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed_lookup_q", {t}, /*host_kernel=*/true);

    WeightFootprint fp;
    weight_footprint(f.prog, &fp, TablePlacement::Vram, TablePlacement::Vram, false, true);
    CHECK(fp.ngram_device);
    CHECK(fp.ngram_host);
    CHECK_EQ(fp.ngram, 8 * MiB);
    CHECK_EQ(fp.mapped, 0ll);
    CHECK_EQ(fp.statics, 4 * MiB + 2 * MiB + 8 * MiB);
    for (TablePlacement off : { TablePlacement::Ram, TablePlacement::Disk }) {
        weight_footprint(f.prog, &fp, TablePlacement::Vram, off, false, true);
        CHECK_EQ(fp.ngram, 8 * MiB);
        CHECK_EQ(fp.mapped, 8 * MiB);
        CHECK_EQ(fp.statics, 4 * MiB + 2 * MiB);
    }

    Config cfg = base_config();
    cfg.placement = "all_vram";
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};

    cfg.ngram_resolved = TablePlacement::Vram;
    Plan on_card;
    CHECK_OK(Planner(in).plan(&on_card));
    CHECK(on_card.weight[t].tier == Tier::VRAM);
    CHECK(on_card.weight[t].site == Site::Device);
    CHECK_EQ(on_card.ngram_copy_bytes, 0ll);

    cfg.ngram_resolved = TablePlacement::Ram;
    Plan in_ram;
    CHECK_OK(Planner(in).plan(&in_ram));
    CHECK(in_ram.weight[t].tier == Tier::Mapped);
    CHECK(in_ram.weight[t].site == Site::DeviceZeroCopy);
    CHECK_EQ(in_ram.ngram_copy_bytes, 8 * MiB);
    CHECK(in_ram.ngram_copy_card);
    CHECK(std::string(in_ram.weight[t].reason).find("the card reads") != std::string::npos);
    CHECK(in_ram.report(f.prog).find("pinned RAM the card reads") != std::string::npos);

    cfg.ngram_resolved = TablePlacement::Disk;
    Plan on_disk;
    CHECK_OK(Planner(in).plan(&on_disk));
    CHECK(on_disk.weight[t].tier == Tier::Mapped);
    CHECK(on_disk.weight[t].site == Site::Host);
    CHECK_EQ(on_disk.ngram_copy_bytes, 0ll);
    CHECK(std::string(on_disk.weight[t].reason).find("--ngram-placement disk") !=
          std::string::npos);
}

/* Disk needs the host gather kernel: an n-gram table only a device kernel reads has no host site,
 * and the footprint reports that. */
TEST(an_ngram_table_with_no_host_kernel_cannot_stay_on_disk) {
    Fixture f;
    const rad_weight t = f.weight("ngram.weight", 8 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed_lookup_q", {t}, /*host_kernel=*/false);
    WeightFootprint fp;
    weight_footprint(f.prog, &fp, TablePlacement::Vram, TablePlacement::Disk, false, true);
    CHECK(fp.ngram_device);
    CHECK(!fp.ngram_host);
}

TEST(an_empty_program_has_an_empty_footprint) {
    Fixture f;
    WeightFootprint fp;
    fp.statics = 1;                         /* the out parameter is reset, not accumulated */
    weight_footprint(f.prog, &fp, TablePlacement::Vram, TablePlacement::Disk, false, true);
    CHECK_EQ(fp.statics, 0ll);
    CHECK_EQ(fp.experts, 0ll);
    CHECK_EQ(fp.mapped, 0ll);
    CHECK_EQ(fp.n_units, 0ll);
    /* a null out parameter does not crash */
    weight_footprint(f.prog, nullptr, TablePlacement::Vram, TablePlacement::Disk, false, true);
}

/* ================================================================== planner decisions */
namespace {

/* `layers` routed layers of `n` experts of `each` bytes, one weight and one op per layer, plus a
 * model-level embedding. */
void build_moe_grid(Fixture& f, int layers, int n, int64_t each) {
    const rad_weight m = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {m}, false);
    for (int l = 0; l < layers; ++l) {
        std::vector<rad_weight> g;
        for (int e = 0; e < n; ++e)
            g.push_back(f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." + std::to_string(e) +
                                 ".weight", each, RAD_ACCESS_CONDITIONAL, l, e));
        f.op("moe_gemm", g, false);
    }
}

/* Resident (VRAM) routed units per layer. */
std::vector<int> residents_per_layer(const Plan& p, int layers) {
    std::vector<int> n((size_t)layers, 0);
    for (const MoveUnit& mu : p.units)
        if (mu.expert >= 0 && mu.layer >= 0 && mu.layer < layers && mu.tier == Tier::VRAM)
            ++n[(size_t)mu.layer];
    return n;
}

int spread(const std::vector<int>& v, size_t from = 0, size_t to = SIZE_MAX) {
    int lo = INT32_MAX, hi = INT32_MIN;
    for (size_t i = from; i < v.size() && i < to; ++i) { lo = std::min(lo, v[i]); hi = std::max(hi, v[i]); }
    return hi - lo;
}

}  /* namespace */

/* Without a calibration profile every share is zero and the tie-break is the whole policy. It is
 * expert-major: expert 0 of every layer before expert 1 of any, so the budget cut lands at the
 * same expert everywhere and every layer starts with its share of the slab. Layer-major filling
 * leaves the last layers (and a draft head) with nothing resident, streaming every expert over the
 * link each step. With a profile, the profile decides. */
TEST(planner_spreads_residents_over_the_layers_and_follows_a_profile) {
    Fixture f;
    build_moe_grid(f, 4, 16, 1 * MiB);
    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 31;
    c.host_pool_mib = 128;
    Plan p;
    { PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0}; CHECK_OK(Planner(in).plan(&p)); }
    const std::vector<int> flat = residents_per_layer(p, 4);
    const int total = flat[0] + flat[1] + flat[2] + flat[3];
    CHECK(total >= 8 && total < 64);
    CHECK(spread(flat) <= 1);

    /* Layer 3 is hot in the calibration set: it fills first, and the rest still spreads. */
    std::vector<RadFileProfile> prof;
    for (int l = 0; l < 4; ++l)
        for (int e = 0; e < 16; ++e) prof.push_back(RadFileProfile{ l, e, l == 3 ? 0.05f : 0.001f, 0.0f });
    Plan q;
    {
        PlannerInput in{&f.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
        CHECK_OK(Planner(in).plan(&q));
    }
    const std::vector<int> hot = residents_per_layer(q, 4);
    CHECK_EQ(hot[0] + hot[1] + hot[2] + hot[3], total);
    CHECK(total > 16);
    CHECK_EQ(hot[3], 16);
    CHECK(spread(hot, 0, 3) <= 1);
}

/* tp8 loop P123 (lever BLR, RADIANCE_PLACE_BODY_LAYERS=N): the routed experts of layers below N rank first in the initial residency --
 * with room for 40 units of 64 (4 layers x 16, 1 MiB each), N = 2 puts all 32 of layers 0-1 on the card and spreads the rest over
 * layers 2-3 expert-major; N = 0, unset or a bad value is today's order (the same plan, unit for unit); N past every layer is today's
 * order too (every unit ranks first). The total resident count does not move: the rank decides which units, not how many. */
TEST(blr_puts_the_body_layers_on_the_card_first) {
    REQUIRE(std::getenv("RADIANCE_PLACE_BODY_LAYERS") == nullptr);
    auto plan = [](Plan* p) {
        Fixture f;
        build_moe_grid(f, 4, 16, 1 * MiB);
        Config c = base_config();
        c.placement = "expert_tiered";
        c.vram_weights_mib = 48;
        c.host_pool_mib = 128;
        PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
        CHECK_OK(Planner(in).plan(p));
        return residents_per_layer(*p, 4);
    };
    auto tiers = [](const Plan& p) {
        std::vector<int> t;
        for (const MoveUnit& mu : p.units) t.push_back((int)mu.tier);
        return t;
    };
    Plan p0;
    const std::vector<int> today = plan(&p0);
    const int total = today[0] + today[1] + today[2] + today[3];
    CHECK(total >= 33 && total < 64);
    CHECK(spread(today) <= 1);
    CHECK_EQ(place_body_layers(), 0);

    setenv("RADIANCE_PLACE_BODY_LAYERS", "2", 1);
    CHECK_EQ(place_body_layers(), 2);
    Plan p2;
    const std::vector<int> body = plan(&p2);
    CHECK_EQ(body[0], 16);
    CHECK_EQ(body[1], 16);
    CHECK_EQ(body[0] + body[1] + body[2] + body[3], total);
    CHECK(spread(body, 2, 4) <= 1);
    CHECK(body[2] + body[3] == total - 32);

    for (const char* v : { "0", "", "-1", "x", "4097" }) {
        setenv("RADIANCE_PLACE_BODY_LAYERS", v, 1);
        CHECK_EQ(place_body_layers(), 0);
        Plan q;
        (void)plan(&q);
        CHECK(tiers(q) == tiers(p0));
    }
    setenv("RADIANCE_PLACE_BODY_LAYERS", "64", 1);
    Plan pa;
    (void)plan(&pa);
    CHECK(tiers(pa) == tiers(p0));
    unsetenv("RADIANCE_PLACE_BODY_LAYERS");
    CHECK_EQ(place_body_layers(), 0);
    std::printf("    BLR: today %d / %d / %d / %d on the card, body 2: %d / %d / %d / %d\n", today[0], today[1], today[2], today[3],
                body[0], body[1], body[2], body[3]);
}

/* tp8 loop P124 (lever BLP, HeatParams::body_pin_layers): the heat engine never demotes a routed unit of a layer below N and
 * promotes such a unit back while it is off the card. 4 layers x 16 units (1 MiB), room for ~35, today's spread plan (every layer
 * with pooled units), N = 2. Decode heat on the POOLED units of layers 2-3 only: without the pin the zero-heat residents of every
 * layer are the victims (the tie-break by layer residents spreads them); with it no victim is of layer 0-1. A pooled unit of layer 0
 * that turns hot is promoted against a non-body resident, and once it lands it is pinned too. step() = repeated picks under the pin.
 * RADIANCE_HEAT_BODY_PIN=1 reads RADIANCE_PLACE_BODY_LAYERS; anything else is 0 (today). */
TEST(blp_keeps_the_body_layers_on_the_card_through_decode_heat) {
    REQUIRE(std::getenv("RADIANCE_HEAT_BODY_PIN") == nullptr);
    REQUIRE(std::getenv("RADIANCE_PLACE_BODY_LAYERS") == nullptr);
    Fixture f;
    build_moe_grid(f, 4, 16, 1 * MiB);
    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 48;
    c.host_pool_mib = 128;
    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan plan;
    CHECK_OK(Planner(in).plan(&plan));
    const std::vector<int> res = residents_per_layer(plan, 4);
    CHECK(res[0] < 16 && res[1] < 16 && res[2] < 16 && res[3] < 16);   /* every layer has pooled units */

    auto unit_of = [&](int l, int e) {
        for (int32_t i = 0; i < (int32_t)plan.units.size(); ++i)
            if (plan.units[(size_t)i].layer == l && plan.units[(size_t)i].expert == e) return i;
        return -1;
    };
    auto layer_of = [&](int32_t u) { return plan.units[(size_t)u].layer; };
    /* Decode heat on layers 2-3's pooled units, none anywhere else. */
    auto heat_up_tail = [&](HeatEngine& h) {
        for (int l = 0; l < 4; ++l) {
            int32_t counts[16];
            for (int e = 0; e < 16; ++e) {
                const int32_t u = unit_of(l, e);
                counts[e] = l >= 2 && u >= 0 && h.tier(u) != Tier::VRAM ? 20 : 0;
            }
            h.observe(l, counts, 16);
        }
    };

    HeatParams off;
    off.moves_per_step = 64;
    HeatParams on = off;
    on.body_pin_layers = 2;

    HeatEngine h0, h1;
    CHECK_OK(h0.init(plan, off));
    CHECK_OK(h1.init(plan, on));
    CHECK(h0.enabled() && h1.enabled());
    CHECK_EQ(h0.body_pinned(), (int64_t)0);
    CHECK_EQ(h1.body_pinned(), (int64_t)32);
    CHECK_EQ(h1.body_pinned_resident(), (int64_t)(res[0] + res[1]));

    heat_up_tail(h0);
    heat_up_tail(h1);
    std::vector<Swap> s0, s1;
    CHECK_OK(h0.step(&s0));
    HeatEngine ref = h1;
    const std::vector<Swap> want = repeated_picks(ref, on.moves_per_step);
    CHECK_OK(h1.step(&s1));
    CHECK(same_swaps(s1, want));
    int body0 = 0, body1 = 0;
    for (const Swap& s : s0) { body0 += layer_of(s.demote) < 2; CHECK(layer_of(s.promote) >= 2); h0.abandon(s); }
    for (const Swap& s : s1) { body1 += layer_of(s.demote) < 2; CHECK(layer_of(s.promote) >= 2); }
    CHECK(!s0.empty() && !s1.empty());
    CHECK(body0 > 0);                 /* today: the body layers' cold residents go */
    CHECK_EQ(body1, 0);               /* BLP: none of them */
    /* The mover lands every proposal. */
    for (const Swap& s : s1) {
        h1.set_tier(s.promote, Tier::VRAM);
        h1.set_tier(s.demote, Tier::HostPinned);
        h1.set_busy(s.promote, false);
        h1.set_busy(s.demote, false);
    }

    /* A pooled body unit turns hot (a prompt's body pass): it comes back against a non-body resident. */
    int32_t pooled0 = -1;
    for (int e = 15; e >= 0 && pooled0 < 0; --e)
        if (h1.tier(unit_of(0, e)) != Tier::VRAM) pooled0 = unit_of(0, e);
    CHECK(pooled0 >= 0);
    {
        int32_t counts[16] = {};
        for (int e = 0; e < 16; ++e) counts[e] = unit_of(0, e) == pooled0 ? 40 : 0;
        h1.observe(0, counts, 16);
        for (int l = 1; l < 4; ++l) {
            int32_t z[16] = {};
            h1.observe(l, z, 16);
        }
    }
    std::vector<Swap> s2;
    CHECK_OK(h1.step(&s2));
    bool back = false;
    for (const Swap& s : s2) {
        CHECK(layer_of(s.demote) >= 2);
        if (s.promote == pooled0) back = true;
    }
    CHECK(back);
    for (const Swap& s : s2) {
        h1.set_tier(s.promote, Tier::VRAM);
        h1.set_tier(s.demote, Tier::HostPinned);
        h1.set_busy(s.promote, false);
        h1.set_busy(s.demote, false);
    }
    /* Landed, it is pinned like the rest: heavy heat on every non-body pooled unit takes no body unit off. */
    for (int round = 0; round < 3; ++round) {
        heat_up_tail(h1);
        std::vector<Swap> s3;
        CHECK_OK(h1.step(&s3));
        for (const Swap& s : s3) {
            CHECK(layer_of(s.demote) >= 2);
            h1.set_tier(s.promote, Tier::VRAM);
            h1.set_tier(s.demote, Tier::HostPinned);
            h1.set_busy(s.promote, false);
            h1.set_busy(s.demote, false);
        }
    }
    CHECK(h1.tier(pooled0) == Tier::VRAM);
    int body_on = 0;
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 16; ++e) body_on += h1.tier(unit_of(l, e)) == Tier::VRAM;
    CHECK_EQ(body_on, res[0] + res[1] + 1);

    /* The start variable. */
    CHECK_EQ(heat_body_pin_from_env(), 0);
    setenv("RADIANCE_HEAT_BODY_PIN", "1", 1);
    CHECK_EQ(heat_body_pin_from_env(), 0);        /* no RADIANCE_PLACE_BODY_LAYERS: nothing to pin (said once) */
    setenv("RADIANCE_PLACE_BODY_LAYERS", "20", 1);
    CHECK_EQ(heat_body_pin_from_env(), 20);
    for (const char* v : { "0", "", "2", "x", "-1", "11" }) {
        setenv("RADIANCE_HEAT_BODY_PIN", v, 1);
        CHECK_EQ(heat_body_pin_from_env(), 0);
    }
    unsetenv("RADIANCE_HEAT_BODY_PIN");
    CHECK_EQ(heat_body_pin_from_env(), 0);
    unsetenv("RADIANCE_PLACE_BODY_LAYERS");
    std::printf("    BLP: plan %d / %d / %d / %d on the card; tail heat: today %zu swaps (%d body victims), pinned %zu (0)\n",
                res[0], res[1], res[2], res[3], s0.size(), body0, s1.size());
}

/* `auto`, the default, is one of the three named strategies: everything on the card when it fits
 * (or no budget caps it), routed experts spilled when there are any, whole layers otherwise; the
 * plan says which and why. */
TEST(auto_placement_picks_the_strategy_the_model_and_budget_call_for) {
    struct Case { const char* what; bool moe; int64_t mib; Strategy want; };
    for (const Case& k : { Case{ "fits", true, 64, Strategy::AllVram },
                           Case{ "no budget", true, 0, Strategy::AllVram },
                           Case{ "routed experts spill", true, 4, Strategy::ExpertTiered },
                           Case{ "dense layers spill", false, 3, Strategy::LayerOffload } }) {
        Fixture f;
        if (k.moe) build_moe(f, 8, 1 * MiB, nullptr);
        else       build_dense(f, 4, 1 * MiB, /*host_kernel=*/true);
        Config c = base_config();
        c.vram_weights_mib = k.mib;
        c.host_pool_mib = 64;
        PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
        Plan p;
        CHECK_OK(Planner(in).plan(&p));
        if (p.strategy != k.want) fprintf(stderr, "    %s: auto chose %s\n", k.what, strategy_name(p.strategy));
        CHECK(p.strategy == k.want);
        CHECK(!p.strategy_why.empty());
    }
}

/* The spilled layers are a suffix of execution order, which a plugin's layer numbering need not
 * follow: declared last-numbered first, the layers executed last are layers 0-3. */
TEST(layer_offload_spills_the_layers_that_run_last_not_the_highest_numbered) {
    Fixture f;
    const rad_weight m = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {m}, true);
    for (int l = 7; l >= 0; --l)
        f.op("gemm", { f.weight("blk." + std::to_string(l) + ".ffn_down.weight", 1 * MiB,
                                RAD_ACCESS_PER_TOKEN, l, -1) }, true);
    Config c = base_config();
    c.placement = "layer_offload";
    c.vram_weights_mib = 5;
    c.host_pool_mib = 64;
    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    for (const MoveUnit& mu : p.units) {
        if (mu.layer < 0) continue;
        CHECK(mu.site == (mu.layer < 4 ? Site::Host : Site::Device));
    }
    REQUIRE_EQ(p.host_runs.size(), 1u);
    CHECK_EQ(p.host_runs[0].first_layer, 0);
    CHECK_EQ(p.host_runs[0].last_layer, 3);
}

/* When the dense weights alone overflow the budget, expert_tiered spills layers first and then
 * places the routed experts. The host pool is spent once across both: the experts get what the
 * spilled dense units left, the rest are listed as unfit, and nothing past the pool is placed,
 * which the mover would refuse at reserve. */
TEST(an_expert_fill_after_a_layer_spill_spends_the_host_pool_once) {
    Fixture f;
    const rad_weight m = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {m}, true);
    for (int l = 0; l < 4; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        f.op("gemm", { f.weight(b + "ffn_down.weight", 2 * MiB, RAD_ACCESS_PER_TOKEN, l, -1) }, true);
        f.op("moe_gemm", { f.weight(b + "ffn_gate_exps.0.weight", 1 * MiB, RAD_ACCESS_CONDITIONAL, l, 0),
                           f.weight(b + "ffn_gate_exps.1.weight", 1 * MiB, RAD_ACCESS_CONDITIONAL, l, 1) },
             true);
    }
    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 5;          /* below the 9 MiB of dense weights */
    /* What the layer spill places: three layers' dense units and experts. The expert fill
     * that follows keeps none resident, so it has the six dense MiB left over for eight experts. */
    c.host_pool_mib = 12;
    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    (void)stderr_of([&] { (void)Planner(in).plan(&p); });
    int64_t host = 0, dense_host = 0, unfit = 0, lost = 0;
    for (const MoveUnit& mu : p.units) {
        const bool off = mu.tier == Tier::HostPinned || mu.tier == Tier::HostPageable;
        if (off) {
            host += mu.slot_bytes;
            if (mu.expert < 0) dense_host += mu.slot_bytes;
        }
        if (mu.reason && std::string(mu.reason) == "fits in no tier") ++unfit;
        else if (!off && mu.tier != Tier::VRAM) ++lost;
    }
    CHECK(dense_host > 0);
    CHECK(host <= p.host_budget);
    /* Every unit is placed or listed as unfit, never left in between. */
    int64_t listed = 0;
    for (const Plan::Unfit& u : p.unfit) listed += u.count;
    CHECK_EQ(listed, unfit);
    CHECK(unfit > 0);
    CHECK_EQ(lost, 0ll);
    CHECK(p.totals.bytes[(int)Tier::VRAM] + p.slab_overhead <= p.vram_budget);
}

/* An op runs in one domain, so its weights must agree on the site. An op reading a host-run
 * layer's weight beside a device one demotes the host unit to staged, which every tier supports,
 * and says so; the plan still fits. */
TEST(an_op_reading_host_and_device_weights_demotes_the_host_one_to_staged) {
    Fixture f;
    build_dense(f, 8, 1 * MiB, /*host_kernel=*/true);
    /* Layer 7 runs on the host under this budget, layer 0 on the device. */
    f.op("mix", { (rad_weight)9, (rad_weight)2 }, true);
    Config c = base_config();
    c.placement = "layer_offload";
    c.vram_weights_mib = 5;
    c.host_pool_mib = 64;
    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    int rc = 0;
    const std::string log = stderr_of([&] { rc = Planner(in).plan(&p); });
    CHECK_OK(rc);
    CHECK(has(log, "mixes host-site and device-site"));
    for (const MoveUnit& mu : p.units) {
        if (mu.layer == 7) {
            CHECK(mu.site == Site::DeviceStaged);
            CHECK(mu.reason && has(mu.reason, "demoted"));
        } else if (mu.layer >= 4) {
            CHECK(mu.site == Site::Host);
        }
    }
    CHECK(p.fits());
}

/* ================================================================== heat tie-breaks
 *
 * Most residents sit at exactly zero heat, so the tie-break is effectively the policy: on equal
 * heat, promote into the layer holding the fewest residents and demote from the one holding the
 * most, then the lower unit index. step() is checked against pick() elsewhere; these pin pick()
 * itself against hand-set residency.
 */
namespace {
struct TwoLayers {
    Fixture f;
    Plan plan;
    HeatEngine h;
    int build(int res0, int res1) {
        build_moe_grid(f, 2, 8, 1 * MiB);
        Config c = base_config();
        c.placement = "expert_tiered";
        c.vram_weights_mib = 12;
        c.host_pool_mib = 64;
        PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
        RAD_TRY(Planner(in).plan(&plan));
        RAD_TRY(h.init(plan, HeatParams{}));
        /* Residency as asked: the first `res` experts of each layer. */
        for (int32_t u = 0; u < (int32_t)plan.units.size(); ++u) {
            const MoveUnit& mu = plan.units[(size_t)u];
            if (mu.expert < 0) continue;
            h.set_tier(u, mu.expert < (mu.layer == 0 ? res0 : res1) ? Tier::VRAM : Tier::HostPinned);
        }
        return RAD_OK;
    }
    int32_t unit(int layer, int expert) const {
        for (int32_t u = 0; u < (int32_t)plan.units.size(); ++u)
            if (plan.units[(size_t)u].layer == layer && plan.units[(size_t)u].expert == expert) return u;
        return -1;
    }
    void heat(int layer, int expert, float credit) {
        const int32_t counts[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        int32_t c[8];
        std::memcpy(c, counts, sizeof c);
        c[expert] = 1;
        h.observe(layer, c, 8, credit);
    }
};
}  /* namespace */

TEST(on_equal_heat_the_thinner_layer_is_promoted_into_and_the_fuller_one_gives_up) {
    TwoLayers t;
    REQUIRE_EQ(t.build(5, 2), RAD_OK);
    CHECK_EQ(t.h.layer_residents(t.unit(0, 0)), 5);
    CHECK_EQ(t.h.layer_residents(t.unit(1, 0)), 2);
    t.heat(0, 6, 4.0f);
    t.heat(1, 6, 4.0f);
    CHECK_EQ(t.h.heat(t.unit(0, 6)), t.h.heat(t.unit(1, 6)));
    Swap s;
    REQUIRE(t.h.pick(&s));
    CHECK_EQ(s.promote, t.unit(1, 6));
    /* Every resident is at zero: the victim comes from the layer holding five, lowest index first. */
    CHECK_EQ(s.demote, t.unit(0, 0));
    std::vector<Swap> sw;
    CHECK_OK(t.h.step(&sw));
    REQUIRE(!sw.empty());
    CHECK_EQ(sw[0].promote, s.promote);
    CHECK_EQ(sw[0].demote, s.demote);
}

TEST(on_equal_heat_and_residents_the_lower_unit_wins) {
    TwoLayers t;
    REQUIRE_EQ(t.build(3, 3), RAD_OK);
    t.heat(1, 5, 4.0f);
    t.heat(0, 5, 4.0f);
    Swap s;
    REQUIRE(t.h.pick(&s));
    const int32_t a = t.unit(0, 5), b = t.unit(1, 5);
    CHECK_EQ(s.promote, std::min(a, b));
    CHECK_EQ(s.demote, std::min(t.unit(0, 0), t.unit(1, 0)));
}

/* The guard is `hot >= cold * hysteresis + min_gain`, inclusive: against a zero-heat victim a
 * candidate at exactly min_gain is promoted, and one a float step below it is not. */
TEST(the_promotion_guard_is_inclusive_at_its_boundary) {
    const HeatParams hp;
    for (bool at : { true, false }) {
        TwoLayers t;
        REQUIRE_EQ(t.build(4, 4), RAD_OK);
        const float credit = at ? hp.min_gain : std::nextafter(hp.min_gain, 0.0f);
        t.heat(0, 6, credit);
        CHECK_EQ(t.h.heat(t.unit(0, 6)), credit);
        Swap s;
        CHECK_EQ(t.h.pick(&s), at);
        std::vector<Swap> sw;
        CHECK_OK(t.h.step(&sw));
        CHECK_EQ(sw.empty(), !at);
    }
}

/* ================================================================== the loan fill, by layer */

/* On a cold start every heat is equal, so the fill's tie-break decides where a loan's slots go:
 * the layer with the fewest residents first, counting the promotions the batch has issued, since
 * none has retired yet. A fill in unit order gives the first layers everything and the last layers
 * nothing. Every slot is issued in the dispatch the loan arrives in. */
TEST(a_cold_fill_spreads_the_loan_over_the_layers) {
    Fixture f;
    build_moe_grid(f, 4, 16, 256 * KiB);
    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 3;
    c.host_pool_mib = 64;
    Plan plan;
    { PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0}; REQUIRE_EQ(Planner(in).plan(&plan), RAD_OK); }
    HeatEngine h;
    REQUIRE_EQ(h.init(plan, HeatParams{}), RAD_OK);
    Mover m;
    MoverConfig mc;
    mc.turnover_slots = 0;
    REQUIRE_EQ(m.init(f.prog, plan, mc), RAD_OK);
    RadStream compute = nullptr;
    REQUIRE_EQ(rad_stream_create(&compute, 0), RAD_OK);
    CHECK_OK(m.bind_compute_stream(compute));
    Loan loan;
    CHECK_OK(m.lend_from(Mover::kLendKV, loan.strips));
    const std::vector<int> before = residents_per_layer(plan, 4);
    CHECK(spread(before) <= 1);
    int32_t pooled = 0, cls = -1;
    for (const MoveUnit& mu : plan.units) {
        if (mu.expert < 0) continue;
        pooled += mu.tier == Tier::HostPinned;
        cls = mu.slab_class;
    }
    REQUIRE(cls >= 0);
    const int64_t slots = m.flex_capacity() / plan.classes[(size_t)cls].stride;
    const int64_t expect = std::min<int64_t>(slots, pooled);
    CHECK(expect >= 8);

    ComputeWork work;
    int d = 0;
    CHECK_OK(m.set_loan(Mover::kLendKV, Loan::kAll));
    CHECK_OK(m.begin_dispatch(d++, &h));
    work.run(compute);
    CHECK_OK(m.balance(&h));
    int64_t issued = 0;
    for (int32_t u = 0; u < (int32_t)plan.units.size(); ++u) issued += h.busy(u);
    CHECK_EQ(issued, expect);
    auto now = [&]() {
        std::vector<int> n(4, 0);
        for (int32_t u = 0; u < (int32_t)plan.units.size(); ++u) {
            const MoveUnit& mu = plan.units[(size_t)u];
            if (mu.expert >= 0 && h.tier(u) == Tier::VRAM) ++n[(size_t)mu.layer];
        }
        return n;
    };
    const int planned = before[0] + before[1] + before[2] + before[3];
    for (Deadline dl; any_busy(h, plan) && !dl.passed();) {
        CHECK_OK(m.begin_dispatch(d++, &h));
        work.run(compute);
        CHECK_OK(m.balance(&h));
    }
    const std::vector<int> after = now();
    CHECK_EQ(after[0] + after[1] + after[2] + after[3], planned + (int)expect);
    CHECK(spread(after) <= 1);
    CHECK_OK(rad_stream_sync(compute));
    rad_stream_destroy(compute);
}

/* ================================================================== teardown */

namespace {

/* The VRAM this process holds, as KFD counts it per process (/sys/class/kfd/kfd/proc/<pid>/
 * vram_<gpu>, summed over the cards). The card-wide figure also moves with other processes and
 * with this process's page tables, which grow as address ranges are first mapped and are not
 * returned on free: a page, or a page plus a 2 MiB directory, of difference there is no leak.
 * Without KFD (the host backend) the backend's own figure. */
int process_vram(int64_t* out) {
    const std::string dir = "/sys/class/kfd/kfd/proc/" + std::to_string((long long)getpid());
    DIR* d = opendir(dir.c_str());
    if (!d) return dev_vram_used(0, out);
    int64_t sum = 0;
    bool any = false;
    while (const dirent* e = readdir(d)) {
        if (std::strncmp(e->d_name, "vram_", 5) != 0) continue;
        FILE* f = std::fopen((dir + "/" + e->d_name).c_str(), "r");
        long long v = 0;
        if (f && std::fscanf(f, "%lld", &v) == 1) { sum += v; any = true; }
        if (f) std::fclose(f);
    }
    closedir(d);
    if (!any) return dev_vram_used(0, out);
    *out = sum;
    return RAD_OK;
}

/* process_vram once it holds still. A stream is a hardware queue, and KFD gives each queue a
 * context save area (the topology's cwsr_size + ctl_stack_size: 29.3 MiB on a 64-CU RDNA4 card)
 * that can be released a few milliseconds after the queue is destroyed, so a reading straight
 * after a stream's destruction may still include it. Reads every 10 ms until 100 ms pass
 * without a change, for at most 2 s. */
int settled_vram(int64_t* out) {
    int64_t v = 0;
    RAD_TRY(process_vram(&v));
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (int still = 0; still < 10 && std::chrono::steady_clock::now() < end;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        int64_t w = 0;
        RAD_TRY(process_vram(&w));
        still = w == v ? still + 1 : 0;
        v = w;
    }
    *out = v;
    return RAD_OK;
}

}  /* namespace */

/* Tools and tests build and tear down movers repeatedly, and on a card every event or stream is
 * a hardware queue and VRAM. A mover that staged, promoted and filled a loan gives back every
 * event and every byte of device memory it took. */
/* The runtime and the driver keep some memory for the life of the process once a path is first
 * used: page tables for address ranges first mapped (a page, or a page and a 2 MiB directory). So
 * the work runs once before the count is taken, and the count after a second run may differ by a
 * page and a directory, never by a buffer. Both counts are taken once the figure holds still: a
 * destroyed stream's queue save area can outlive it by a few milliseconds (settled_vram). */
TEST(a_mover_gives_back_every_event_and_device_byte) {
    auto run = [&]() {
        const int64_t events0 = rad_dev_live_events();
        {
            Fixture f;
            build_dense(f, 8, 1 * MiB, /*host_kernel=*/false);
            Config c = base_config();
            c.placement = "layer_offload";
            c.vram_weights_mib = 5;
            c.host_pool_mib = 64;
            PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
            Plan p;
            REQUIRE_EQ(Planner(in).plan(&p), RAD_OK);
            Mover m;
            MoverConfig mc;
            REQUIRE_EQ(m.init(f.prog, p, mc), RAD_OK);
            RadStream compute = nullptr;
            REQUIRE_EQ(rad_stream_create(&compute, 0), RAD_OK);
            CHECK_OK(m.bind_compute_stream(compute));
            CHECK(rad_dev_live_events() > events0);
            ComputeWork work;
            for (int d = 0; d < 20; ++d) {
                CHECK_OK(m.begin_dispatch(d, nullptr));
                work.run(compute);
                CHECK_OK(m.prefetch_to_op(p.prefetch[(size_t)d % p.prefetch.size()].at_op));
            }
            CHECK(m.stats().prefetched > 0);
            CHECK_OK(rad_stream_sync(compute));
            rad_stream_destroy(compute);
        }
        {
            LoanRig r;
            REQUIRE_EQ(r.build(), RAD_OK);
            CHECK_OK(r.m.set_loan(Mover::kLendKV, Loan::kAll));
            for (Deadline dl; (r.m.flex_used_bytes() == 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
                CHECK_OK(r.dispatch());
            CHECK(r.m.stats().promotions > 0);
        }
        CHECK_EQ(rad_dev_live_events(), events0);
    };
    run();
    int64_t vram0 = 0, vram1 = 0;
    CHECK_OK(settled_vram(&vram0));
    run();
    CHECK_OK(settled_vram(&vram1));
    CHECK(vram1 - vram0 <= 2 * MiB + 4096);
}

/* ================================================================== the two placement flags
 *
 * --draft-expert-placement host pins a draft head's routed experts in the host pool before any
 * strategy runs, so they fit beside a trunk that already fills the card. --expert-pin-top keeps
 * the hottest fraction of the routed experts resident, so heat never demotes them. */

/* A trunk of `trunk` routed layers and a draft head of `head` layers past it, `n` experts each. */
void build_drafted(Fixture& f, int trunk, int head, int n, int64_t each) {
    f.prog.meta.n_layers = (uint32_t)trunk;
    f.prog.drafter.kind = RAD_DRAFT_BLOCK;
    f.prog.drafter.depth = 5;
    build_moe_layers(f, trunk + head, n, each, 0);
}

TEST(draft_experts_pin_to_the_host_pool) {
    Fixture f;
    build_drafted(f, 2, 1, 4, 1 * MiB);

    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 1024;
    c.host_pool_mib = 64;
    c.draft_expert_placement = "host";
    c.draft_expert_placement_given = true;

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));

    int pinned = 0, trunk_vram = 0;
    for (const MoveUnit& mu : p.units) {
        if (mu.expert < 0) continue;
        if (mu.layer >= 2) {
            CHECK(mu.host_forced);
            CHECK(mu.tier == Tier::HostPinned);
            CHECK(mu.site == Site::DeviceZeroCopy);
            CHECK(!mu.movable);
            ++pinned;
        } else if (mu.tier == Tier::VRAM) {
            ++trunk_vram;
        }
    }
    /* The head's four experts, and only those, are forced into the pool. */
    CHECK_EQ(pinned, 4);
    CHECK(trunk_vram > 0);
    CHECK(p.draft_host_bytes >= 4 * MiB);
    CHECK(p.report(f.prog).find("drafter") != std::string::npos);

    /* The footprint agrees: the head is the part of the plane the flag takes out. */
    WeightFootprint wf;
    weight_footprint(f.prog, &wf, TablePlacement::Vram, TablePlacement::Disk, false, false);
    CHECK(wf.draft_experts >= 4 * MiB);
    CHECK(wf.draft_experts < wf.experts);
}

TEST(draft_placement_auto_leaves_the_head_to_the_strategy) {
    Fixture f;
    build_drafted(f, 2, 1, 4, 1 * MiB);

    Config c = base_config();
    c.placement = "all_vram";
    c.vram_weights_mib = 1024;

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    for (const MoveUnit& mu : p.units)
        if (mu.expert >= 0 && mu.layer >= 2) CHECK(!mu.host_forced);
    CHECK_EQ(p.draft_host_bytes, (int64_t)0);
}

TEST(draft_placement_host_refuses_a_model_with_no_drafter) {
    Fixture f;
    build_moe_layers(f, 2, 4, 1 * MiB, 0);

    Config c = base_config();
    c.placement = "all_vram";
    c.vram_weights_mib = 1024;
    c.host_pool_mib = 64;
    c.draft_expert_placement = "host";
    c.draft_expert_placement_given = true;

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_EQ(Planner(in).plan(&p), RAD_E_INVAL);
}

TEST(draft_placement_host_refuses_when_the_pool_is_short) {
    Fixture f;
    build_drafted(f, 1, 1, 8, 4 * MiB);

    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 1024;
    c.host_pool_mib = 1;
    c.draft_expert_placement = "host";

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_EQ(Planner(in).plan(&p), RAD_E_NOMEM);
    CHECK(p.report(f.prog).find("DID NOT FIT") != std::string::npos);
}

/* Lever DCH: RADIANCE_DRAFT_COLD names an expert-stats file; only the draft head's experts with at most
 * RADIANCE_DRAFT_COLD_MAX draft selections there are pinned in the host pool, the rest stay with the strategy. */
static std::string dch_write(const char* name, const char* body) {
    const std::string path = std::string("/tmp/") + name + "-" + std::to_string((long long)getpid()) + ".json";
    FILE* f = std::fopen(path.c_str(), "w");
    if (f) { std::fputs(body, f); std::fclose(f); }
    return path;
}

TEST(draft_cold_pins_only_the_cold_head_experts) {
    Fixture f;
    build_drafted(f, 2, 1, 4, 1 * MiB);
    const std::string js = dch_write("dch-a",
        "{\"format\": \"radiance-expert-stats/1\", \"n_trunk_layers\": 2, \"counts\": {\"draft\": "
        "[[0, 0, 0, 0], [0, 0, 0, 0], [5, 0, 7, 0]]}}");
    setenv("RADIANCE_DRAFT_COLD", js.c_str(), 1);
    unsetenv("RADIANCE_DRAFT_COLD_MAX");

    Config c = base_config();
    c.placement = "all_vram";
    c.vram_weights_mib = 1024;
    c.host_pool_mib = 64;

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    int cold = 0, kept = 0;
    for (const MoveUnit& mu : p.units) {
        if (mu.expert < 0 || mu.layer < 2) continue;
        if (mu.expert == 1 || mu.expert == 3) {
            CHECK(mu.host_forced);
            CHECK(mu.tier == Tier::HostPinned);
            CHECK(mu.site == Site::DeviceZeroCopy);
            CHECK(!mu.movable);
            ++cold;
        } else {
            CHECK(!mu.host_forced);
            CHECK(mu.tier == Tier::VRAM);
            ++kept;
        }
    }
    CHECK_EQ(cold, 2);
    CHECK_EQ(kept, 2);
    CHECK(p.draft_host_bytes >= 2 * MiB);

    WeightFootprint wf;
    weight_footprint(f.prog, &wf, TablePlacement::Vram, TablePlacement::Disk, false, false);
    CHECK(wf.draft_cold >= 2 * MiB);
    CHECK(wf.draft_cold < wf.draft_experts);

    /* A count bound: expert 0 (5 selections) joins at RADIANCE_DRAFT_COLD_MAX=5. */
    setenv("RADIANCE_DRAFT_COLD_MAX", "5", 1);
    Plan p2;
    CHECK_OK(Planner(in).plan(&p2));
    int cold2 = 0;
    for (const MoveUnit& mu : p2.units)
        if (mu.expert >= 0 && mu.layer >= 2 && mu.host_forced) ++cold2;
    CHECK_EQ(cold2, 3);

    unsetenv("RADIANCE_DRAFT_COLD_MAX");
    unsetenv("RADIANCE_DRAFT_COLD");
    std::remove(js.c_str());
    /* Unset: nothing pinned. */
    Plan p3;
    CHECK_OK(Planner(in).plan(&p3));
    for (const MoveUnit& mu : p3.units)
        if (mu.expert >= 0 && mu.layer >= 2) CHECK(!mu.host_forced);
    CHECK_EQ(p3.draft_host_bytes, (int64_t)0);
}

TEST(draft_cold_needs_every_expert_of_a_draft_layer_on_the_rank) {
    /* Expert parallel: the rank holds 4 of the file's 8 experts, so its group ids are not the file's: nothing cold. */
    Fixture f;
    build_drafted(f, 2, 1, 4, 1 * MiB);
    const std::string js = dch_write("dch-d",
        "{\"format\": \"radiance-expert-stats/1\", \"n_trunk_layers\": 2, \"counts\": {\"draft\": "
        "[[0], [0], [5, 0, 7, 0, 1, 1, 1, 1]]}}");
    setenv("RADIANCE_DRAFT_COLD", js.c_str(), 1);
    Config c = base_config();
    c.placement = "all_vram";
    c.vram_weights_mib = 1024;
    c.host_pool_mib = 64;
    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    for (const MoveUnit& mu : p.units) CHECK(!mu.host_forced);
    WeightFootprint wf;
    weight_footprint(f.prog, &wf, TablePlacement::Vram, TablePlacement::Disk, false, false);
    CHECK_EQ(wf.draft_cold, (int64_t)0);
    unsetenv("RADIANCE_DRAFT_COLD");
    std::remove(js.c_str());
}

TEST(draft_cold_refuses_a_file_it_cannot_use) {
    Fixture f;
    build_drafted(f, 2, 1, 4, 1 * MiB);
    const std::string js = dch_write("dch-b", "{\"format\": \"something-else\"}");
    setenv("RADIANCE_DRAFT_COLD", js.c_str(), 1);
    Config c = base_config();
    c.placement = "all_vram";
    c.vram_weights_mib = 1024;
    c.host_pool_mib = 64;
    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_EQ(Planner(in).plan(&p), RAD_E_INVAL);
    unsetenv("RADIANCE_DRAFT_COLD");
    std::remove(js.c_str());
}

TEST(draft_cold_leaves_a_model_with_no_drafter_alone) {
    Fixture f;
    build_moe_layers(f, 3, 4, 1 * MiB, 0);
    const std::string js = dch_write("dch-c",
        "{\"format\": \"radiance-expert-stats/1\", \"n_trunk_layers\": 2, \"counts\": {\"draft\": "
        "[[0, 0, 0, 0], [0, 0, 0, 0], [5, 0, 7, 0]]}}");
    setenv("RADIANCE_DRAFT_COLD", js.c_str(), 1);
    Config c = base_config();
    c.placement = "all_vram";
    c.vram_weights_mib = 1024;
    c.host_pool_mib = 64;
    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    for (const MoveUnit& mu : p.units) CHECK(!mu.host_forced);
    unsetenv("RADIANCE_DRAFT_COLD");
    std::remove(js.c_str());
}

TEST(expert_pin_top_keeps_the_hottest_resident) {
    Fixture f;
    build_moe_layers(f, 2, 8, 1 * MiB, 0);

    /* Expert e of each layer takes share e + 1, so the hottest are the high indices. */
    std::vector<RadFileProfile> prof;
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 8; ++e) {
            RadFileProfile r{};
            r.layer = l;
            r.expert = e;
            r.share = (float)(e + 1);
            prof.push_back(r);
        }

    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 1024;
    c.host_pool_mib = 1024;
    c.expert_pin_top = 0.25f;

    PlannerInput in{&f.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));

    int pinned = 0, hot_pinned = 0;
    for (const MoveUnit& mu : p.units) {
        if (mu.expert < 0) continue;
        if (mu.pinned) {
            CHECK(mu.tier == Tier::VRAM);
            CHECK(!mu.movable);
            ++pinned;
            if (mu.expert >= 6) ++hot_pinned;
        }
    }
    /* The top quarter of 16 experts: the two hottest of each layer. */
    CHECK_EQ(pinned, 4);
    CHECK_EQ(hot_pinned, 4);
    CHECK(p.report(f.prog).find("pinned hot") != std::string::npos);
}

TEST(expert_pin_top_zero_pins_nothing) {
    Fixture f;
    build_moe_layers(f, 1, 4, 1 * MiB, 0);

    Config c = base_config();
    c.placement = "all_vram";
    c.vram_weights_mib = 1024;
    c.expert_pin_top = 0.0f;

    PlannerInput in{&f.prog, &c, 0, 1, nullptr, 0};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    for (const MoveUnit& mu : p.units) CHECK(!mu.pinned);
    CHECK_EQ(p.pinned_units, (int64_t)0);
}

TEST(a_pinned_resident_is_never_demoted) {
    Fixture f;
    build_moe_layers(f, 1, 4, 1 * MiB, 0);

    std::vector<RadFileProfile> prof;
    for (int e = 0; e < 4; ++e) {
        RadFileProfile r{};
        r.layer = 0;
        r.expert = e;
        r.share = (float)(e + 1);
        prof.push_back(r);
    }
    Config c = base_config();
    c.placement = "expert_tiered";
    c.vram_weights_mib = 1024;
    c.host_pool_mib = 1024;
    c.expert_pin_top = 0.5f;

    PlannerInput in{&f.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
    Plan p;
    CHECK_OK(Planner(in).plan(&p));

    /* Force one pinned unit and one cold unit onto the host, so the engine has a swap to make,
     * and heat the cold one far above the pinned one. */
    int32_t pinned_u = -1, cold_u = -1;
    for (size_t u = 0; u < p.units.size(); ++u) {
        if (p.units[u].pinned && pinned_u < 0) pinned_u = (int32_t)u;
        if (p.units[u].expert == 0) cold_u = (int32_t)u;
    }
    CHECK(pinned_u >= 0 && cold_u >= 0);
    p.units[(size_t)cold_u].tier = Tier::HostPinned;
    p.units[(size_t)cold_u].movable = true;

    HeatEngine h;
    HeatParams hp;
    hp.warmup_dispatches = 0;
    CHECK_OK(h.init(p, hp));
    const int32_t ids[] = {0};
    const int32_t counts[] = {1000};
    for (int i = 0; i < 8; ++i) h.observe_ids(0, ids, counts, 1);
    Swap sw{};
    if (h.pick(&sw)) CHECK(sw.demote != pinned_u);
}

TEST(the_draft_floor_charges_only_the_trunk) {
    WeightFootprint wf;
    wf.experts = 100;
    wf.draft_experts = 30;
    wf.expert_unit_max = 5;
    wf.expert_spare = 10;
    /* With the drafter hosted, the pool's room serves the trunk alone. */
    const int64_t hosted = expert_vram_floor_draft_hosted(wf, 80);
    const int64_t plain = expert_vram_floor(wf, 80);
    CHECK(hosted < plain);
    CHECK(hosted <= wf.experts - wf.draft_experts + wf.expert_spare);
    /* No drafter: the two floors agree. */
    wf.draft_experts = 0;
    CHECK_EQ(expert_vram_floor_draft_hosted(wf, 80), expert_vram_floor(wf, 80));
}

/* ---- lever LF (ds41-lf): the lent slots' fill by the long-memory decode heat, and the slot-class counters.
 *
 * Expert A was routed ten times long ago and nothing since: its placement heat has decayed to nothing (0.95 a
 * step) while its long-memory heat (0.998 a step) still holds most of the ten. B and C were routed once on the
 * last step. A loan of two slots is filled by placement heat with B and C (today's fill); under place_lf with A
 * first. Either way only which unit sits in which slot changes: every unit's bytes stay where its table entry
 * says, through the fill and the recall. The counters: the fill by lender (fills, fills_lf, fills_hot), the
 * occupancy, the class a routed expert is counted under while it sits in a lent slot (a hit) and after the
 * recall dropped it (a miss), and drop_recall. */
namespace {
struct LfCase {
    int32_t a = -1, b = -1, c = -1;
    bool    a_lent = false, b_lent = false, c_lent = false;
    LentStats ls_fill, ls_end;
    SlotStats ss_hit, ss_end;
    uint8_t   cls_a = 255;
    int       bad = 0;
};
int lf_case(bool lf, LfCase* out) {
    LoanRig r(16);
    RAD_TRY(r.build());
    std::vector<int32_t> pooled;
    for (int32_t e = 0; e < 16; ++e) {
        const int32_t u = r.hf.unit_of_expert(e);
        if (u >= 0 && r.hf.plan.units[(size_t)u].movable && r.h.tier(u) != Tier::VRAM) pooled.push_back(e);
    }
    if (pooled.size() < 3) return RAD_E_STATE;
    const int32_t ea = pooled[0], eb = pooled[1], ec = pooled[2];
    out->a = r.hf.unit_of_expert(ea);
    out->b = r.hf.unit_of_expert(eb);
    out->c = r.hf.unit_of_expert(ec);
    std::vector<int32_t> counts(16, 0);
    counts[(size_t)ea] = 10;
    r.h.observe(0, counts.data(), 16);
    counts.assign(16, 0);
    for (int k = 0; k < 200; ++k) r.h.observe(0, counts.data(), 16);
    counts[(size_t)eb] = 1;
    counts[(size_t)ec] = 1;
    r.h.observe(0, counts.data(), 16);
    if (!(r.h.heat(out->a) < r.h.heat(out->b) && r.h.heat_long(out->a) > r.h.heat_long(out->b))) return RAD_E_STATE;

    RAD_TRY(stamp_units(r, false, nullptr));
    r.m.set_place_lf(lf);
    /* The smallest loan that covers two lent slots (one a stretch: they are cut from each top). */
    const int64_t stride = r.hf.plan.classes[0].stride;
    int64_t amount = 0;
    for (; amount <= Loan::kAll; amount += Loan::kUnitTokens) {
        RAD_TRY(r.m.set_loan(Mover::kLendKV, amount));
        if (r.m.flex_offered_bytes() >= 2 * stride) break;
    }
    if (r.m.flex_offered_bytes() != 2 * stride) return RAD_E_STATE;
    for (Deadline dl; (r.m.flex_used_bytes() < 2 * stride || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        RAD_TRY(r.dispatch());
    out->a_lent = r.loan.inside(r.addr(out->a));
    out->b_lent = r.loan.inside(r.addr(out->b));
    out->c_lent = r.loan.inside(r.addr(out->c));
    out->ls_fill = r.m.lent_stats();
    out->cls_a = r.h.slot_class(out->a);
    RAD_TRY(stamp_units(r, true, &out->bad));

    /* Route A once while it sits where the fill put it, recall the loan, route A again. */
    counts.assign(16, 0);
    counts[(size_t)ea] = 1;
    r.h.observe(0, counts.data(), 16);
    out->ss_hit = r.h.slot_stats();
    RAD_TRY(r.m.set_loan(Mover::kLendKV, 0));
    for (Deadline dl; (r.m.loan_held(Mover::kLendKV) > 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        RAD_TRY(r.dispatch());
    r.h.observe(0, counts.data(), 16);
    out->ss_end = r.h.slot_stats();
    out->ls_end = r.m.lent_stats();
    RAD_TRY(stamp_units(r, true, &out->bad));
    return RAD_OK;
}
}  /* namespace */

TEST(lever_lf_fills_lent_slots_by_the_long_memory_heat) {
    LfCase off, on;
    CHECK_OK(lf_case(false, &off));
    CHECK_OK(lf_case(true, &on));
    /* Today's fill: the two units routed last; A stays pooled. */
    CHECK(!off.a_lent);
    CHECK(off.b_lent && off.c_lent);
    CHECK_EQ(off.ls_fill.fills[Mover::kLendKV], (uint64_t)2);
    CHECK_EQ(off.ls_fill.fills_lf[Mover::kLendKV], (uint64_t)0);
    CHECK_EQ(off.ls_fill.fills_hot[Mover::kLendKV], (uint64_t)2);
    /* Lever LF: A first, then one of the two (equal long heat). */
    CHECK(on.a_lent);
    CHECK(on.b_lent != on.c_lent);
    CHECK_EQ(on.ls_fill.fills[Mover::kLendKV], (uint64_t)2);
    CHECK_EQ(on.ls_fill.fills_lf[Mover::kLendKV], (uint64_t)2);
    CHECK_EQ(on.ls_fill.fills_hot[Mover::kLendKV], (uint64_t)1);
    /* The occupancy: two slots covered, both held. */
    CHECK_EQ(on.ls_fill.covered[Mover::kLendKV], (int64_t)2);
    CHECK_EQ(on.ls_fill.held[Mover::kLendKV], (int64_t)2);
    CHECK_EQ(on.ls_fill.covered[Mover::kLendArena], (int64_t)0);
    /* A sits in a KV-lent slot: routed there it is a KV-class hit; after the recall a KV-class miss. */
    CHECK_EQ((int)on.cls_a, (int)kSlotKV);
    CHECK_EQ(on.ss_hit.hit[kSlotKV], (uint64_t)1);
    CHECK_EQ(on.ss_end.miss[kSlotKV], (uint64_t)1);
    CHECK_EQ(on.ss_end.hit[kSlotKV], (uint64_t)1);
    /* Off, A never left the pool: its misses are cold-class ones (B and C were routed while pooled too). */
    CHECK_EQ(off.ss_hit.hit[kSlotKV], (uint64_t)0);
    CHECK(off.ss_end.miss[kSlotNone] >= 2);
    /* The recall dropped both lent units, counted as recalls; nothing else dropped them. */
    CHECK_EQ(on.ls_end.drop_recall[Mover::kLendKV], (uint64_t)2);
    CHECK_EQ(on.ls_end.drop_victim[Mover::kLendKV] + on.ls_end.drop_reserve[Mover::kLendKV], (uint64_t)0);
    CHECK_EQ(on.ls_end.covered[Mover::kLendKV], (int64_t)0);
    CHECK_EQ(on.ls_end.held[Mover::kLendKV], (int64_t)0);
    /* Exact: every unit's bytes where its table entry says, after the fill and after the recall, both ways. */
    CHECK_EQ(off.bad, 0);
    CHECK_EQ(on.bad, 0);
}

/* ---- lever L2 (ds41-swl, fn4 heat_min_gain_x100 / heat_hyst_x100): the heat guard, settable between steps. The env
 * forms (RADIANCE_HEAT_MIN_GAIN / _HYSTERESIS) parse to the switch's hundredths, the shipped values are 150 / 125 to
 * the bit, and the bar `hot >= cold x hysteresis + min_gain` follows each setter from the next step() on, back to
 * today's when set back. */
TEST(lever_l2_heat_guard_parses_and_moves_the_bar) {
    CHECK_EQ(heat_env_x100("1.5", 0, kHeatMinGainX100Max), 150);
    CHECK_EQ(heat_env_x100("0.75", 0, kHeatMinGainX100Max), 75);
    CHECK_EQ(heat_env_x100("1", 0, kHeatMinGainX100Max), 100);
    CHECK_EQ(heat_env_x100("0", 0, kHeatMinGainX100Max), 0);
    CHECK_EQ(heat_env_x100("100", 0, kHeatMinGainX100Max), 10000);
    CHECK_EQ(heat_env_x100("100.01", 0, kHeatMinGainX100Max), -1);
    CHECK_EQ(heat_env_x100("-0.5", 0, kHeatMinGainX100Max), -1);
    CHECK_EQ(heat_env_x100("1.25", kHeatHystX100Min, kHeatHystX100Max), 125);
    CHECK_EQ(heat_env_x100("0.9", kHeatHystX100Min, kHeatHystX100Max), -1);
    CHECK_EQ(heat_env_x100("10.5", kHeatHystX100Min, kHeatHystX100Max), -1);
    for (const char* bad : { "", "abc", "1.5x", "nan", " " })
        CHECK_EQ(heat_env_x100(bad, 0, kHeatMinGainX100Max), -1);
    CHECK_EQ(heat_env_x100(nullptr, 0, kHeatMinGainX100Max), -1);
    const HeatParams shipped;
    CHECK(heat_x100(150) == shipped.min_gain);
    CHECK(heat_x100(125) == shipped.hysteresis);
    CHECK(heat_x100(75) == 0.75f);
    CHECK(heat_x100(100) == 1.0f);

    HeatFixture hf;
    HeatEngine h;
    CHECK_OK(h.init(hf.plan, shipped));
    CHECK_EQ(h.min_gain_x100(), (int64_t)150);
    CHECK_EQ(h.hysteresis_x100(), (int64_t)125);
    const int32_t hot = hf.unit_of_expert(7);
    CHECK(hot >= 0 && h.tier(hot) != Tier::VRAM);
    /* Every resident expert at heat 1, the pooled expert 7 at 2 (one credit, from zero: exact). */
    std::vector<int32_t> counts(8, 0);
    for (int32_t e = 0; e < 8; ++e) {
        const int32_t u = hf.unit_of_expert(e);
        if (u >= 0 && h.tier(u) == Tier::VRAM) counts[(size_t)e] = 1;
    }
    counts[7] = 2;
    h.observe(0, counts.data(), 8);
    CHECK(h.heat(hot) == 2.0f);
    auto proposes = [&]() {
        std::vector<Swap> sw;
        CHECK_OK(h.step(&sw));
        const bool got = !sw.empty() && sw[0].promote == hot;
        for (const Swap& x : sw) h.abandon(x);
        return got;
    };
    CHECK(!proposes());                          /* 2 < 1 x 1.25 + 1.5 */
    h.set_min_gain(heat_x100(75));
    CHECK_EQ(h.min_gain_x100(), (int64_t)75);
    CHECK(proposes());                           /* 2 >= 1 x 1.25 + 0.75 */
    h.set_hysteresis(heat_x100(200));
    CHECK_EQ(h.hysteresis_x100(), (int64_t)200);
    CHECK(!proposes());                          /* 2 < 1 x 2 + 0.75 */
    h.set_hysteresis(heat_x100(125));
    CHECK(proposes());
    h.set_min_gain(heat_x100(100));
    CHECK(!proposes());                          /* 2 < 1 x 1.25 + 1 */
    h.set_min_gain(heat_x100(150));              /* today's, to the bit */
    CHECK(h.min_gain() == shipped.min_gain && h.hysteresis() == shipped.hysteresis);
    CHECK(!proposes());
}

/* ---- lever PHG (tp8 loop D170, DECODE round 133; fn4 heat_min_gain_x100 + 100000 x P): the dual heat's prefill gain, settable
 * between steps. A prompt row's credit to the prefill heat is w x pshare x prefill_gain at every credit after the set; the heats
 * already held keep their values; P 0 puts back the gain init() found; the decode heat and the guard are untouched. With the
 * gain low, the prompt's pooled expert is no longer promoted over the residents (the ranking is the decision the lever moves). */
TEST(lever_phg_prefill_gain_scales_a_prompts_credit_and_restores_the_start) {
    HeatFixture hf;
    HeatParams hp;
    hp.prefill_decay = 0.5f;
    {
        HeatEngine h;
        CHECK_OK(h.init(hf.plan, hp));
        CHECK(h.dual());
        CHECK_EQ(h.prefill_gain_set_x100(), (int64_t)0);
        CHECK(h.prefill_gain() == 1.0f);
        const int32_t a = hf.unit_of_expert(4), b = hf.unit_of_expert(5);
        int32_t dec[8] = {0, 0, 0, 0, 10, 0, 0, 0};
        h.observe(0, dec, 8, 1.0f, 1.0f, 0.0f);                 /* decode: expert 4 at 10 */
        int32_t pf[8] = {0, 0, 0, 0, 0, 100, 0, 0};
        h.observe(0, pf, 8, 1.0f, 0.0f, 1.0f);                  /* prefill at gain 1: expert 5 at 100 */
        CHECK_EQ(h.heat(b), 100.0f);
        h.set_prefill_gain_x100(5);
        CHECK_EQ(h.prefill_gain_set_x100(), (int64_t)5);
        CHECK(h.prefill_gain() == 0.05f);
        CHECK_EQ(h.heat(b), 100.0f);                             /* the set itself moves no heat */
        h.observe(0, pf, 8, 1.0f, 0.0f, 1.0f);                  /* decay 0.5, then 100 x 0.05 */
        CHECK(std::fabs(h.heat(b) - (100.0f * 0.5f + 100.0f * 0.05f)) < 1e-3f);
        CHECK_EQ(h.heat(a), 10.0f);                              /* a prefill step leaves the decode heat */
        h.set_prefill_gain_x100(0);                              /* back to the start's gain */
        CHECK_EQ(h.prefill_gain_set_x100(), (int64_t)0);
        CHECK(h.prefill_gain() == 1.0f);
        const float before = h.heat(b);
        h.observe(0, pf, 8, 1.0f, 0.0f, 1.0f);
        CHECK(std::fabs(h.heat(b) - (before * 0.5f + 100.0f)) < 1e-3f);
        CHECK(h.min_gain() == hp.min_gain && h.hysteresis() == hp.hysteresis);
    }
    {   /* a start gain (RADIANCE_HEAT_PREFILL_GAIN) is what P 0 restores */
        HeatParams h2 = hp;
        h2.prefill_gain = 0.5f;
        HeatEngine h;
        CHECK_OK(h.init(hf.plan, h2));
        h.set_prefill_gain_x100(100);
        CHECK(h.prefill_gain() == 1.0f);
        h.set_prefill_gain_x100(0);
        CHECK(h.prefill_gain() == 0.5f);
    }
    /* The decision: a prompt's pooled expert at gain 1 comes in over the residents; at 0.01 it does not. */
    auto promotes_prompt_expert = [&](int p) {
        HeatEngine h;
        CHECK_OK(h.init(hf.plan, hp));
        h.set_prefill_gain_x100(p);
        std::vector<int32_t> c(8, 0);
        for (int32_t e = 0; e < 8; ++e) {
            const int32_t u = hf.unit_of_expert(e);
            if (u >= 0 && h.tier(u) == Tier::VRAM) c[(size_t)e] = 4;   /* residents warm in decode */
        }
        h.observe(0, c.data(), 8, 1.0f, 1.0f, 0.0f);
        const int32_t pooled = hf.unit_of_expert(7);
        CHECK(pooled >= 0 && h.tier(pooled) != Tier::VRAM);
        int32_t pf[8] = {0, 0, 0, 0, 0, 0, 0, 100};
        h.observe(0, pf, 8, 1.0f, 0.0f, 1.0f);
        std::vector<Swap> sw;
        CHECK_OK(h.step(&sw));
        bool in = false;
        for (const Swap& s : sw) { in = in || s.promote == pooled; h.abandon(s); }
        return in;
    };
    CHECK(promotes_prompt_expert(0));     /* today: gain 1, 100 >> 4 x 1.25 + 1.5 */
    CHECK(promotes_prompt_expert(100));   /* P 100 = gain 1.00, the same */
    CHECK(!promotes_prompt_expert(1));    /* gain 0.01: 1 < the bar */
}

/* ---- lever SWL (ds41-swl, fn4 place_swap_lent): a heat promotion may take a free LENT slot. The rig: a full loan, then
 * swaps whose promotion takes a budgeted swap slot and whose victim is a lent unit (dropped: its lent slot comes free)
 * until no budgeted slot is free -- every free slot is then a lent one, the state 63-74 % of DeepSeek's heat promotions
 * starved in (res12). Off (today), the next promotion starves (starved_slab) and only its victim goes. On, it lands in
 * a free lent slot, keeps its host copy (promote_to), is counted (lent.swaps) and classed (kSlotKV), and from there is a
 * fill's unit: a demotion drops it by address, a shrinking loan's sweep (balance) and a synchronous recall (reclaim,
 * with the promotion still in flight: the hard case) drop it without a copy across the link and leave no table entry
 * naming a slot the loan gave back. Every unit's bytes stay where its table entry says throughout. */
namespace {
struct SwlCase {
    int       swaps = 0;            /* swaps issued until the decisive one, that one included */
    int32_t   hot = -1;             /* the decisive promotion's unit */
    bool      taken = false;        /* right after the decisive swap: its promotion is in flight */
    bool      hot_vram = false, hot_lent = false, victim_out = false, all_out = false, quiet = false;
    uint64_t  starved = 0;          /* starved_slab on the decisive swap */
    uint64_t  d2h = 0;              /* d2h bytes from the decisive swap through the drops of the lent units it concerns */
    uint8_t   cls = 255;
    int64_t   held_end = -1;
    LentStats ls;
    int       bad = 0;
};
/* mode 0: settle; a demotion of the promoted unit; then the loan shrunk to 0 (balance's sweep; its working-reserve
 * rebuild may then demote budgeted units, a real copy, as today). mode 1: reclaim(0) at once, the promotion still in
 * flight. */
int swl_case(bool swl, int mode, SwlCase* out) {
    LoanRig r(24);
    RAD_TRY(r.build());
    RAD_TRY(stamp_units(r, false, nullptr));
    r.m.set_swap_lent(swl);
    if (r.m.swap_lent() != swl) return RAD_E_STATE;
    RAD_TRY(r.m.set_loan(Mover::kLendKV, Loan::kAll));
    for (Deadline dl; (r.m.flex_used_bytes() == 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
        RAD_TRY(r.dispatch());
    for (int k = 0; k < 64; ++k) {
        int32_t hot = -1, cold = -1;
        for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u) {
            if (!r.hf.plan.units[(size_t)u].movable || r.h.busy(u)) continue;
            if (hot < 0 && r.h.tier(u) != Tier::VRAM) hot = u;
            if (cold < 0 && r.h.tier(u) == Tier::VRAM && r.loan.inside(r.addr(u))) cold = u;
        }
        if (hot < 0 || cold < 0) return RAD_E_STATE;
        const uint64_t st0 = r.m.stats().starved_slab, sw0 = r.m.lent_stats().swaps[Mover::kLendKV];
        const uint64_t d2h0 = r.m.stats().d2h_bytes;
        RAD_TRY(r.m.begin_dispatch(r.d++, &r.h));
        r.work.run(r.compute);
        Swap sw;
        sw.promote = hot;
        sw.demote = cold;
        r.h.set_busy(hot, true);
        r.h.set_busy(cold, true);
        RAD_TRY(r.m.issue(sw, &r.h));                    /* the victim's drop goes out either way */
        RAD_TRY(r.m.balance(&r.h));
        ++out->swaps;
        const bool starved = r.m.stats().starved_slab > st0;
        const bool lent = r.m.lent_stats().swaps[Mover::kLendKV] > sw0;
        if (!starved && !lent) {                         /* a budgeted slot took it: settle and go on */
            for (Deadline dl; any_busy(r.h, r.hf.plan) && !dl.passed();) RAD_TRY(r.dispatch());
            if (r.loan.inside(r.addr(hot))) return RAD_E_STATE;
            continue;
        }
        out->hot = hot;
        out->starved = r.m.stats().starved_slab - st0;
        out->taken = r.h.busy(hot);
        if (mode == 1) {
            RAD_TRY(r.m.reclaim(Mover::kLendKV, 0, &r.h));
            out->hot_vram = r.h.tier(hot) == Tier::VRAM;
            out->hot_lent = r.loan.inside(r.addr(hot));
            out->d2h = r.m.stats().d2h_bytes - d2h0;
        } else {
            for (Deadline dl; any_busy(r.h, r.hf.plan) && !dl.passed();) RAD_TRY(r.dispatch());
            out->hot_vram = r.h.tier(hot) == Tier::VRAM;
            out->hot_lent = r.loan.inside(r.addr(hot));
            out->cls = r.h.slot_class(hot);
            RAD_TRY(stamp_units(r, true, &out->bad));
            if (out->hot_lent) {                         /* the heat engine's next victim is this unit: a drop */
                RAD_TRY(r.m.begin_dispatch(r.d++, &r.h));
                r.work.run(r.compute);
                Swap dv;
                dv.demote = hot;
                r.h.set_busy(hot, true);
                RAD_TRY(r.m.issue(dv, &r.h));
                /* A drop publishes the host copy at issue (the fill may take the unit back once the slot clears). */
                out->victim_out = r.h.tier(hot) != Tier::VRAM && !r.loan.inside(r.addr(hot));
                for (Deadline dl; any_busy(r.h, r.hf.plan) && !dl.passed();) RAD_TRY(r.dispatch());
                RAD_TRY(stamp_units(r, true, &out->bad));
            }
            out->d2h = r.m.stats().d2h_bytes - d2h0;
            RAD_TRY(r.m.set_loan(Mover::kLendKV, 0));
            for (Deadline dl; (r.m.loan_held(Mover::kLendKV) > 0 || any_busy(r.h, r.hf.plan)) && !dl.passed();)
                RAD_TRY(r.dispatch());
        }
        out->held_end = r.m.loan_held(Mover::kLendKV);
        out->all_out = true;
        for (int32_t u = 0; u < (int32_t)r.hf.plan.units.size(); ++u)
            if (r.loan.inside(r.addr(u))) out->all_out = false;
        out->quiet = !any_busy(r.h, r.hf.plan);
        out->ls = r.m.lent_stats();
        RAD_TRY(stamp_units(r, true, &out->bad));
        return RAD_OK;
    }
    return RAD_E_STATE;
}
}  /* namespace */

TEST(lever_swl_promotes_into_a_free_lent_slot_and_a_recall_drops_it) {
    SwlCase off, on, fly;
    CHECK_OK(swl_case(false, 0, &off));
    CHECK_OK(swl_case(true, 0, &on));
    CHECK_OK(swl_case(true, 1, &fly));
    /* The same rig and the same swaps up to the decisive one: the budgeted swap slots ran out at the same point. */
    CHECK(off.swaps >= 2);
    CHECK_EQ(on.swaps, off.swaps);
    CHECK_EQ(fly.swaps, off.swaps);
    /* Off (today): the promotion starves and its unit is let go (the lent slots' fill may take it later); no heat
     * promotion entered a lent slot. */
    CHECK_EQ(off.starved, (uint64_t)1);
    CHECK(!off.taken);
    CHECK_EQ(off.ls.swaps[Mover::kLendKV], (uint64_t)0);
    /* On: it lands in a KV-lent slot, classed as one, counted once. */
    CHECK_EQ(on.starved, (uint64_t)0);
    CHECK(on.taken);
    CHECK(on.hot_vram && on.hot_lent);
    CHECK_EQ((int)on.cls, (int)kSlotKV);
    CHECK_EQ(on.ls.swaps[Mover::kLendKV], (uint64_t)1);
    CHECK_EQ(on.ls.swaps[Mover::kLendArena], (uint64_t)0);
    /* A demotion drops it by address (a victim drop, as every lent victim of the loop), and the shrink to 0 drops the
     * rest (recall drops). */
    CHECK(on.victim_out);
    CHECK(on.ls.drop_victim[Mover::kLendKV] >= (uint64_t)(on.swaps + 1));
    CHECK(on.ls.drop_recall[Mover::kLendKV] >= 1);
    /* In flight at a synchronous recall: published, then dropped to its host copy before reclaim returns. */
    CHECK_EQ(fly.starved, (uint64_t)0);
    CHECK(fly.taken);
    CHECK_EQ(fly.ls.swaps[Mover::kLendKV], (uint64_t)1);
    CHECK(!fly.hot_vram && !fly.hot_lent);
    CHECK(fly.ls.drop_recall[Mover::kLendKV] >= 1);
    /* Every way: the lent units' drops crossed nothing over the link, the loan holds nothing at the end, no unit is read
     * from inside it, nothing is left busy, and every unit's bytes are where its table entry says. */
    for (const SwlCase* c : { &off, &on, &fly }) {
        CHECK_EQ(c->d2h, (uint64_t)0);
        CHECK_EQ(c->held_end, (int64_t)0);
        CHECK(c->all_out);
        CHECK(c->quiet);
        CHECK_EQ(c->ls.held[Mover::kLendKV], (int64_t)0);
        CHECK_EQ(c->bad, 0);
    }
}

/* Lever VHI (tp8 loop P161, PREFILL round 122): the FOLLOWER's victims' order of choice at PRB's entry / top-ups (prb_pie.h vhi_on,
 * vic_order). The bit (pp_prb_x 524288, the follower's); off = today's order exactly (heat ascending, stable: ties keep the given unit
 * order, which is layer order); on = the highest non-body layer first, the coldest first inside a layer, then the unit. Then the pick
 * as Engine::prb_enter makes it (each victim taken while its class still needs a slot): with ties at heat 0 (an idle follower) the
 * off order takes the LOWEST cone layers' units (START 57: rank 0's victims concentrated at layers 20-22), VHI the highest; both pick
 * the same count of each class and never a unit twice. */
TEST(lever_vhi_orders_victims_from_the_highest_non_body_layer_and_off_keeps_todays_order) {
    CHECK(!rad::vhi_on(true, 0));
    CHECK(!rad::vhi_on(true, -1));
    CHECK(!rad::vhi_on(true, 6011));
    CHECK(!rad::vhi_on(true, 513915));    /* the PREFILL stack */
    CHECK(!rad::vhi_on(true, 524287));
    CHECK(rad::vhi_on(true, 524288));
    CHECK(rad::vhi_on(true, 1038203));    /* 513915 + VHI */
    CHECK(rad::vhi_on(true, 1048575));
    CHECK(!rad::vhi_on(false, 1038203));  /* a leader ignores it */
    /* layers 20 .. 30, 6 units a layer, two classes alternating; heats: most 0 (idle), a few warm */
    std::vector<rad::VicCand> base;
    std::vector<int32_t> klass;
    int32_t u = 0;
    for (int32_t l = 20; l <= 30; ++l)
        for (int k = 0; k < 6; ++k, ++u) {
            const float h = (k == 5) ? 0.5f + 0.01f * (float)l : (k == 4 ? 0.25f : 0.0f);
            base.push_back(rad::VicCand{ h, l, u });
            klass.push_back(u % 2);
        }
    /* off: identical to the stable heat sort Engine::prb_enter made before VHI */
    std::vector<rad::VicCand> off = base, ref = base;
    rad::vic_order(&off, false);
    std::stable_sort(ref.begin(), ref.end(), [](const rad::VicCand& a, const rad::VicCand& c) { return a.h < c.h; });
    REQUIRE(off.size() == ref.size());
    for (size_t i = 0; i < off.size(); ++i) CHECK_EQ(off[i].u, ref[i].u);
    /* on: layer descending; inside a layer heat ascending then unit */
    std::vector<rad::VicCand> on = base;
    rad::vic_order(&on, true);
    REQUIRE(on.size() == base.size());
    for (size_t i = 1; i < on.size(); ++i) {
        const rad::VicCand& a = on[i - 1];
        const rad::VicCand& c = on[i];
        CHECK(a.layer > c.layer || (a.layer == c.layer && (a.h < c.h || (a.h == c.h && a.u < c.u))));
    }
    CHECK_EQ(on.front().layer, 30);
    CHECK_EQ(on.back().layer, 20);
    /* the pick: 12 slots of class 0 and 12 of class 1 needed */
    auto pick = [&](const std::vector<rad::VicCand>& v, std::map<int32_t, int64_t> need) {
        std::vector<int32_t> out;
        for (const rad::VicCand& x : v) {
            auto it = need.find(klass[(size_t)x.u]);
            if (it == need.end() || it->second <= 0) continue;
            --it->second;
            out.push_back(x.u);
        }
        return out;
    };
    const std::map<int32_t, int64_t> need{ { 0, 12 }, { 1, 12 } };
    const std::vector<int32_t> po = pick(off, need), pv = pick(on, need);
    CHECK_EQ(po.size(), (size_t)24);
    CHECK_EQ(pv.size(), (size_t)24);
    std::map<int32_t, int> lo, lv, co, cv;
    std::set<int32_t> so(po.begin(), po.end()), sv(pv.begin(), pv.end());
    CHECK_EQ(so.size(), po.size());
    CHECK_EQ(sv.size(), pv.size());
    for (int32_t x : po) { ++lo[base[(size_t)x].layer]; ++co[klass[(size_t)x]]; }
    for (int32_t x : pv) { ++lv[base[(size_t)x].layer]; ++cv[klass[(size_t)x]]; }
    CHECK_EQ(co[0], 12);
    CHECK_EQ(co[1], 12);
    CHECK_EQ(cv[0], 12);
    CHECK_EQ(cv[1], 12);
    /* off: the 44 heat-0 units come first in layer order, so the 24 victims are layers 20-25's cold ones (4 a layer); VHI: layers 30-27 */
    CHECK_EQ(lo.begin()->first, 20);
    CHECK(lo.rbegin()->first <= 25);
    CHECK_EQ(lv.rbegin()->first, 30);
    CHECK(lv.begin()->first >= 27);
    CHECK_EQ(lv[30], 6);   /* a whole layer, its warm units too (layer first, then heat) */
}

/* Lever RKL (tp8 loop P162, PREFILL round 123; fn4 pp_prb_x + 1048576 on the follower): the ring region's bytes a full-plan pass keeps
 * lent (rkl_ring_lend: from the ring's start plus the guard, rounded up to the alignment, to the arena's top), when a pass tries it
 * (rkl_tries: the switch, level 0, no FSA segment, a region to lend) and keeps it (rkl_keeps: it would not arm, or no rank has a pooled
 * unit to stage before its layer end); the stager's own read of that need (need_before_end) on the stager bed: both layers' pooled
 * units, layer 0's alone under a layer end of 1, none under 0, unchanged by the read. Off: rkl_on false, so fol_arena_step takes
 * today's branch. The engine path (the reclaim to the ring, the fallback, the leave's resident victims) is the pair's: the host stand-in
 * declares one arena level (pp_e2e p150 / d162 take the bit on both nodes and keep one process's tokens). */
TEST(lever_rkl_keeps_the_ring_region_lent_only_when_the_stager_would_stage_nothing) {
    CHECK(!rkl_on(true, 0));
    CHECK(!rkl_on(true, 524288));
    CHECK(!rkl_on(false, 1048576));              /* a leader ignores it */
    CHECK(rkl_on(true, 1048576));
    CHECK(rkl_on(true, 1546107));                /* milestone 6's 497531 + RKL */
    CHECK(!rkl_on(true, 497531));
    const int64_t MiBv = 1 << 20, al = 2 * MiBv;
    /* the follower's arena on cards: top 3.42 GiB, the ring 1007.89 MiB at the full plan's end (2.43 GiB), a 1-MiB guard */
    const int64_t stage_off = 2488 * MiBv, ring = 1008 * MiBv, top = stage_off + ring;
    CHECK_EQ(rkl_ring_lend(top, stage_off, ring, MiBv, al), top - (stage_off + al));   /* the guard rounds up to one alignment unit */
    CHECK_EQ(rkl_ring_lend(top, stage_off, ring, 0, al), ring);
    CHECK_EQ(rkl_ring_lend(top, -1, ring, MiBv, al), (int64_t)0);        /* no ring */
    CHECK_EQ(rkl_ring_lend(top, stage_off, 0, MiBv, al), (int64_t)0);
    CHECK_EQ(rkl_ring_lend(stage_off, stage_off, ring, MiBv, al), (int64_t)0);
    CHECK_EQ(rkl_ring_lend(stage_off + MiBv, stage_off, ring, 4 * MiBv, al), (int64_t)0);   /* the guard past the top */
    CHECK(rkl_tries(true, 0, false, ring));
    CHECK(!rkl_tries(false, 0, false, ring));
    CHECK(!rkl_tries(true, 1, false, ring));     /* below the full plan: the level's own loan (today's) */
    CHECK(!rkl_tries(true, 0, true, ring));      /* an FSA segment arms at lever SA's place */
    CHECK(!rkl_tries(true, 0, false, 0));
    CHECK(rkl_keeps(false, 0));
    CHECK(rkl_keeps(false, 123));                /* would not arm: nothing reads the ring */
    CHECK(rkl_keeps(true, 0));                   /* armed with nothing to stage */
    CHECK(!rkl_keeps(true, 1));                  /* a pooled unit to stage: today's rule */

    Fixture f;
    const rad_weight emb = f.weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
    f.op("embed", {emb}, false);
    std::vector<rad_weight> l0, l1;
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 8; ++e) {
            const rad_weight w = f.weight("blk." + std::to_string(l) + ".ffn_gate_exps." + std::to_string(e) + ".weight", 1 * MiB,
                                          RAD_ACCESS_CONDITIONAL, l, e);
            (l ? l1 : l0).push_back(w);
        }
    f.op("attn0", {}, false);
    f.op("moe0", l0, false);
    f.op("attn1", {}, false);
    f.op("moe1", l1, false);
    Config cfg = base_config();
    cfg.placement = "expert_tiered";
    cfg.vram_weights_mib = 12;
    cfg.host_pool_mib = 64;
    Plan plan;
    PlannerInput in{&f.prog, &cfg, 0, 1, nullptr, 0};
    CHECK_OK(Planner(in).plan(&plan));
    REQUIRE(plan.dynamic);
    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(f.prog, plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));
    int64_t n0 = 0, n1 = 0;
    for (rad_weight w : l0) n0 += plan.weight[w].tier == Tier::HostPinned;
    for (rad_weight w : l1) n1 += plan.weight[w].tier == Tier::HostPinned;
    REQUIRE(n0 > 0 && n1 > 0);
    const int64_t each = align_up(1 * MiB, RAD_ALIGN_UNIT);
    std::vector<char> region((size_t)(32 * each));
    PrefillStager st;
    CHECK_OK(st.init(f.prog, plan, &m, region.data(), region.data() + 16 * each, 16 * each, 64));
    REQUIRE(st.enabled());
    CHECK_EQ(st.need_before_end(), (n0 + n1) * each);   /* INT32_MAX: every routed layer */
    st.set_layer_end(1);
    CHECK_EQ(st.need_before_end(), n0 * each);          /* a PSK body ending before layer 1 */
    st.set_layer_end(0);
    CHECK_EQ(st.need_before_end(), (int64_t)0);
    st.set_layer_end(INT32_MAX);
    CHECK_EQ(st.need_before_end(), (n0 + n1) * each);   /* a read: nothing moved */
    rad_stream_destroy(compute);
}

/* Lever RKR (tp8 loop P164, PREFILL round 124; fn4 pp_prb_x + 2097152 on the follower, only with RKL's 1048576): the switch rule
 * (rkr_on), the rung a kept pass runs at (rkr_level: the smallest RUNGS_HIGH level >= the pass's rows that lends more than the ring
 * region; 0 = the full plan) and the loan step (rkr_grow_to: up to the rung's lend, never down); then on a PRB rig with an arena
 * lender, one cold prompt held by PRB, in two orders:
 *   0 RKL: the loan held at the ring region's share through the body passes, the dispatch behind the next pass fills nothing new;
 *   1 RKR: the same, then the loan grown to the rung's share (as fol_arena_step does for a kept rung pass) -- the dispatch behind
 *     that pass fills the newly covered lent slots from the pooled units (the victims the entry dropped among them).
 * Both keep every unit's bytes (placement only), no two units share bytes, the body stays on the card, nothing is held past the
 * loan, and the leave restores the victims that are still pooled (under RKR at most as many as under RKL). */
TEST(lever_rkr_a_kept_rung_pass_grows_the_arena_loan_and_the_dispatch_behind_it_fills_the_new_slots) {
    CHECK(!rad::rkr_on(true, 0));
    CHECK(!rad::rkr_on(true, 2097152));            /* without RKL: nothing */
    CHECK(!rad::rkr_on(true, 1048576));            /* RKL alone */
    CHECK(rad::rkr_on(true, 1048576 + 2097152));
    CHECK(rad::rkr_on(true, 4167547));             /* milestone 6's 497531 + VHI + RKL + RKR */
    CHECK(rad::rkr_on(true, 3643259));             /* 497531 + RKL + RKR */
    CHECK(!rad::rkr_on(false, 4167547));           /* a leader ignores it */
    CHECK(!rad::rkr_on(true, 2070395));            /* rkv's X arm (no RKR) */
    /* milestone 7's follower arena (gpu03 mx165-m7-f): levels 4160 (the full plan) / 48 / 256 / 1024 / 2112 / 2560 / 3072 / 3584,
     * lends 0 / 2.99 / 2.47 / 2.20 / 1.81 / 1.65 / 1.47 / 1.28 GiB, RKL's ring region ~0.98 GiB, RUNGS_HIGH 2560,3072,3584 */
    const int64_t GiBv = 1ll << 30;
    const std::vector<int64_t> rows = { 4160, 48, 256, 1024, 2112, 2560, 3072, 3584 };
    const std::vector<int64_t> rungs = { 2560, 3072, 3584 };
    const std::vector<int64_t> lend = { 0, 299 * GiBv / 100, 247 * GiBv / 100, 220 * GiBv / 100, 181 * GiBv / 100,
                                        165 * GiBv / 100, 147 * GiBv / 100, 128 * GiBv / 100 };
    const int64_t ring = 98 * GiBv / 100;
    CHECK_EQ(rad::rkr_level(rows, rungs, lend, ring, 2849), 6);   /* 16k's last piece: the 3,072 rung */
    CHECK_EQ(rad::rkr_level(rows, rungs, lend, ring, 2688), 6);   /* 16k's n-1 */
    CHECK_EQ(rad::rkr_level(rows, rungs, lend, ring, 3200), 7);   /* 64k / 131k's n-1: 3,584 */
    CHECK_EQ(rad::rkr_level(rows, rungs, lend, ring, 3058), 6);
    CHECK_EQ(rad::rkr_level(rows, rungs, lend, ring, 2560), 5);   /* a rung's own rows fit it */
    CHECK_EQ(rad::rkr_level(rows, rungs, lend, ring, 2113), 5);   /* just above the span level */
    CHECK_EQ(rad::rkr_level(rows, rungs, lend, ring, 3585), 0);   /* above every rung: the full plan (RKL's ring alone) */
    CHECK_EQ(rad::rkr_level(rows, rungs, lend, ring, 4096), 0);   /* SSO's body chunks */
    CHECK_EQ(rad::rkr_level(rows, {}, lend, ring, 2849), 0);      /* no RUNGS_HIGH */
    CHECK_EQ(rad::rkr_level(rows, { 3584, 2560 }, lend, ring, 2849), 7);   /* the rungs' order does not matter: 3,072 not a rung here */
    CHECK_EQ(rad::rkr_level(rows, rungs, lend, 15 * GiBv / 10, 2849), 0);  /* the rung lends no more than the ring region */
    CHECK_EQ(rad::rkr_level(rows, rungs, lend, 147 * GiBv / 100, 2849), 0);
    CHECK_EQ(rad::rkr_level(rows, rungs, { 0, 1, 2 }, ring, 2849), 0);    /* no lend for the level */
    CHECK_EQ(rad::rkr_grow_to(ring, lend[6]), lend[6]);
    CHECK_EQ(rad::rkr_grow_to(lend[6], lend[7]), lend[6]);   /* never down (64k: the 3,584 rung after a grow at 3,072 keeps it) */
    CHECK_EQ(rad::rkr_grow_to(0, 0), (int64_t)0);

    size_t pooled_at_leave[2] = { 0, 0 };
    uint64_t behind_fills[2] = { 0, 0 };
    for (int mode = 0; mode < 2; ++mode) {
        PrbRig r;
        REQUIRE(r.plan.dynamic);
        CHECK_OK(r.build(true, true));
        REQUIRE(r.m.prb_keep());
        REQUIRE(r.m.flex_capacity() > 0);
        const int64_t ring_cap = Loan::kAll / 2, rung_cap = Loan::kAll;   /* the rig's 6 lent slots: ~half under RKL's region, all at the rung */
        /* the loan RKL keeps through the cold's full-plan passes, its slots filled (IFL behind the idle entry) */
        CHECK_OK(r.m.set_loan(Mover::kLendArena, ring_cap));
        for (Deadline dl; (r.m.loan_held(Mover::kLendArena) == 0 || any_busy(r.h, r.plan)) && !dl.passed();)
            CHECK_OK(r.m.idle_tick(&r.h));
        CHECK(r.m.loan_held(Mover::kLendArena) <= ring_cap);
        /* the entry: the body's pooled units in, as many non-body residents out (by hand, as prb_enter picks) */
        std::vector<int32_t> in, out;
        for (int32_t u : r.units) {
            const MoveUnit& mu = r.plan.units[(size_t)u];
            if (r.h.busy(u)) continue;
            if (mu.layer < PrbRig::kB && r.m.prb_pooled(u)) in.push_back(u);
        }
        for (int32_t u : r.units) {
            const MoveUnit& mu = r.plan.units[(size_t)u];
            if (r.h.busy(u) || mu.layer < PrbRig::kB || !r.m.prb_resident(u)) continue;
            if (out.size() < in.size()) out.push_back(u);
        }
        REQUIRE(!in.empty());
        REQUIRE(out.size() == in.size());
        int64_t placed = 0, bytes = 0;
        CHECK_OK(r.m.prompt_swap(in, out, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)in.size());
        std::vector<int32_t> prb_in, prb_out;
        for (int32_t u : in) if (r.m.prb_resident(u)) prb_in.push_back(u);
        for (int32_t u : out) if (r.m.prb_pooled(u)) prb_out.push_back(u);
        CHECK_EQ(prb_in.size(), in.size());
        r.m.hold_turnover(true);
        CHECK_OK(r.m.idle_tick(&r.h));   /* IFL's fill behind the entry's copies */
        /* a body pass at the full plan (the ring region kept), then the kept rung pass: under RKR its arena step grows the loan */
        int d = 0;
        r.work.run(r.compute);
        CHECK_OK(r.m.begin_dispatch(d++, &r.h));
        CHECK_OK(r.m.balance(&r.h, false));
        if (mode == 1) {
            const int64_t to = rad::rkr_grow_to(r.m.loan(Mover::kLendArena), rung_cap);
            CHECK_EQ(to, rung_cap);
            CHECK_OK(r.m.set_loan(Mover::kLendArena, to));
        }
        const uint64_t f1 = r.m.lent_stats().fills[Mover::kLendArena];
        r.work.run(r.compute);   /* the rung pass on the compute stream */
        CHECK_OK(r.m.begin_dispatch(d++, &r.h));
        CHECK_OK(r.m.balance(&r.h, false));   /* tiering_dispatch behind it */
        behind_fills[mode] = r.m.lent_stats().fills[Mover::kLendArena] - f1;
        for (Deadline dl; any_busy(r.h, r.plan) && !dl.passed();) CHECK_OK(r.m.idle_tick(&r.h));
        CHECK(!any_busy(r.h, r.plan));
        for (int32_t u : r.units)
            if (r.plan.units[(size_t)u].layer < PrbRig::kB) CHECK(r.h.tier(u) == Tier::VRAM);   /* the body on the card */
        CHECK(r.m.loan_held(Mover::kLendArena) <= (mode == 1 ? rung_cap : ring_cap));
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
        /* the leave: the victims still pooled back (lowest layer first), the body out */
        r.work.run(r.compute);
        std::vector<int32_t> back;
        for (int32_t u : prb_out) if (r.m.prb_pooled(u)) back.push_back(u);
        pooled_at_leave[mode] = back.size();
        std::stable_sort(back.begin(), back.end(), [&](int32_t a, int32_t c) {
            return r.plan.units[(size_t)a].layer < r.plan.units[(size_t)c].layer;
        });
        CHECK_OK(r.m.prompt_swap(back, prb_in, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)back.size());
        for (int32_t u : back) CHECK(r.m.prb_resident(u));      /* the restored victims on the card again */
        for (int32_t u : prb_out) CHECK(!r.m.prb_pooled(u));    /* every victim on the card (restored, or filled into a lent slot) */
        for (int32_t u : prb_in) CHECK(r.m.prb_pooled(u));      /* the body on its host copies */
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        r.m.prb_settle();
    }
    CHECK_EQ(behind_fills[0], (uint64_t)0);   /* RKL: the slots it keeps were filled before; nothing new behind the pass */
    CHECK(behind_fills[1] > 0);               /* RKR: the grown loan's slots fill behind the rung pass */
    CHECK(pooled_at_leave[1] <= pooled_at_leave[0]);
}

/* Lever FLIR (tp8 loop P165, PREFILL round 124; fn4 pp_prb_x + 4194304 on the follower): the switch rule (flir_on), then on a PRB rig
 * with an arena lender, the follower's FPIE idle entry after decode (the loan at the decode level, every lent slot filled from the
 * hottest pooled units -- body units among them) in two orders:
 *   0 IFL alone: the loan shrunk to the cap before the entry (ifl_act), the entry, IFL's fill -- the body units left in lent slots are
 *     neither PRB-resident nor PRB-pooled, so the entry leaves them there (where the cold's first full-plan pass recalls them);
 *   1 FLIR: the loan recalled to 0 first, then IFL's step grows it to the cap, the entry, the fill -- every body unit is PRB-resident
 *     (in a budgeted slot), none sits in a lent slot.
 * Both keep every unit's bytes (placement only) and no two units share bytes. */
/* tp8 loop P169 (lever RKG, PREFILL round 126; fn4 pp_prb_x + 8388608): RKR's growth only while the prompt has had no RKL fallback.
 * The rule (prb_pie.h rkg_on / rkr_grows) and its bits; the arena step that applies it (engine_node.cpp fol_arena_step's kept branch:
 * the rung level is set either way, only the Mover::set_loan growth is skipped and counted) is the RKR path above. */
TEST(lever_rkg_rkrs_growth_only_while_the_prompt_had_no_rkl_fallback) {
    CHECK(!rad::rkg_on(true, 0));
    CHECK(!rad::rkg_on(true, 8388608));                        /* RKG alone: nothing */
    CHECK(!rad::rkg_on(true, 8388608 + 1048576));              /* RKL + RKG without RKR: nothing */
    CHECK(!rad::rkg_on(true, 8388608 + 2097152));              /* RKR's bit without RKL's: RKR off, so RKG off */
    CHECK(rad::rkg_on(true, 8388608 + 2097152 + 1048576));
    CHECK(rad::rkg_on(true, 16750459));                        /* mx176-rkr's Z 8361851 + RKG */
    CHECK(rad::rkg_on(true, 16226171));                        /* H 5740411 (RKL + FLIR) + RKR + RKG */
    CHECK(!rad::rkg_on(false, 16750459));                      /* a leader ignores it */
    CHECK(!rad::rkg_on(true, 8361851));                        /* Z itself: RKR's rule as built */
    CHECK(rad::rkr_on(true, 16750459));                        /* RKG keeps RKR on */
    CHECK(rad::rkl_on(true, 16750459));
    CHECK(rad::flir_on(true, 16750459));
    CHECK(rad::vhi_on(true, 16750459));
    /* off: RKR grows at every kept rung pass, whatever the prompt's fallbacks (today's rule) */
    for (int64_t backs : { 0, 1, 3, 8 }) CHECK(rad::rkr_grows(false, backs));
    /* on: only while no RKL fallback of the prompt (mx176-rkr's Y / the straight cell: 3 backs -> no regrowth from 0; Z: 0 -> grows) */
    CHECK(rad::rkr_grows(true, 0));
    CHECK(!rad::rkr_grows(true, 1));
    CHECK(!rad::rkr_grows(true, 3));
    CHECK(!rad::rkr_grows(true, 8));
    /* the growth itself is RKR's (unchanged): from RKL's kept ring region to the rung's lend, never shrinking */
    const int64_t GiBv = 1ll << 30;
    CHECK_EQ(rad::rkr_grow_to(98 * GiBv / 100, 147 * GiBv / 100), 147 * GiBv / 100);
    CHECK_EQ(rad::rkr_grow_to(0, 147 * GiBv / 100), 147 * GiBv / 100);   /* the fallback's 0: what RKG holds */
    CHECK_EQ(rad::rkr_grow_to(2 * GiBv, 147 * GiBv / 100), 2 * GiBv);
}

/* Lever BVD (tp8 loop P170 step 2, PREFILL round 127): pp_prb_x + 16777216, the follower's -- on a tail band last pass (it ends at
 * t - j) FRL's partial leaves and FEL's leave restore the victims below the band only and hold, per slab class, as many dropped body
 * units as there are band victims still pooled; the leave behind the pass puts the band victims into those slots. The bit (a leader
 * ignores it, no FEL flag changes), bvd_hold's choice (per class, from the end of the part's drop list, an earlier part's holds
 * counted), and on a PRB rig (layers 0, 1 the body, 2 the cone, 3 the band) the whole sequence x10: the entry (victims from layers 3
 * and 2, alternating), the two body parts with compute in flight (the band victims stay pooled, the layer-2 victims come back, every
 * part's held units stay resident), then the leave behind the pass: the residency the entry found, every unit's bytes, no two units
 * sharing bytes; and the same entry under the leaves without the bit restores the band victims inside the parts (today's rule). */
TEST(lever_bvd_holds_the_band_victims_slots_and_the_leave_behind_the_pass_restores_them) {
    CHECK_EQ(rad::kPrbXBvd, 16777216);
    CHECK(!rad::bvd_on(true, 0));
    CHECK(!rad::bvd_on(true, -1));
    CHECK(!rad::bvd_on(true, 16777215));
    CHECK(!rad::bvd_on(true, 6264699));                      /* milestone 9's F: today's leaves */
    CHECK(rad::bvd_on(true, 16777216));
    CHECK(rad::bvd_on(true, 23041915));                      /* F + BVD */
    CHECK(!rad::bvd_on(false, 23041915));                    /* a leader ignores it */
    CHECK_EQ(rad::fel_mode(0, 23041915), rad::fel_mode(0, 6264699));   /* no FEL flag */
    CHECK(rad::vhi_on(true, 23041915));
    CHECK(rad::rkl_on(true, 23041915));
    CHECK(rad::flir_on(true, 23041915));
    CHECK(!rad::rkr_on(true, 23041915));
    {   /* bvd_hold: per class from the end of the drop list, in drop order */
        std::vector<int32_t> drop = { 10, 11, 12, 13, 14 }, held;
        CHECK_EQ(rad::bvd_hold(&drop, { 0, 0, 1, 0, 1 }, { { 0, 2 }, { 1, 1 } }, &held), 3);
        CHECK(held == (std::vector<int32_t>{ 11, 13, 14 }));
        CHECK(drop == (std::vector<int32_t>{ 10, 12 }));
        drop = { 10, 11, 12 };
        CHECK_EQ(rad::bvd_hold(&drop, { 0, 0, 0 }, { { 0, 5 } }, &held), 3);   /* owed more than the part has: all of it */
        CHECK(drop.empty());
        drop = { 10, 11, 12 };
        CHECK_EQ(rad::bvd_hold(&drop, { 0, 0, 0 }, {}, &held), 0);              /* nothing owed (no band victim) */
        CHECK(drop == (std::vector<int32_t>{ 10, 11, 12 }));
        CHECK(held.empty());
        CHECK_EQ(rad::bvd_hold(&drop, { 0, 0, 0 }, { { 0, -2 } }, &held), 0);   /* an earlier part holds more than owed */
        CHECK_EQ(rad::bvd_hold(&drop, { 1, 1, 1 }, { { 0, 2 } }, &held), 0);    /* another class owed */
        CHECK_EQ(rad::bvd_hold(&drop, { 0, 0 }, { { 0, 2 } }, &held), 0);       /* class list of another length: nothing */
        CHECK(drop == (std::vector<int32_t>{ 10, 11, 12 }));
    }
    constexpr int kBody = 2, kBand = 3;   /* layers 0, 1 = the body, 2 the cone, 3 the band layer (pass_t = 3) */
    for (int arm = 0; arm < 2; ++arm) {   /* 0: BVD, 1: today's leaves (the control) */
        for (int rep = 0; rep < (arm == 0 ? 10 : 3); ++rep) {
            PrbRig r;
            REQUIRE(r.plan.dynamic);
            CHECK_OK(r.build());
            REQUIRE(r.m.prb_keep());
            const std::vector<uint8_t> before = r.resident();
            std::vector<int32_t> byl[kBody], vic[2], in, out;
            for (int32_t u : r.units) {
                const MoveUnit& mu = r.plan.units[(size_t)u];
                if (mu.layer < kBody && r.m.prb_pooled(u)) byl[mu.layer].push_back(u);
                if (mu.layer >= kBody && r.m.prb_resident(u)) vic[mu.layer - kBody].push_back(u);
            }
            for (size_t i = 0; i < vic[0].size() || i < vic[1].size(); ++i)   /* the victims: band and cone alternating */
                for (int k : { 1, 0 })
                    if (i < vic[k].size()) out.push_back(vic[k][i]);
            for (size_t i = 0; in.size() < out.size() && (i < byl[0].size() || i < byl[1].size()); ++i)
                for (int l = 0; l < kBody; ++l)
                    if (i < byl[l].size() && in.size() < out.size()) in.push_back(byl[l][i]);
            out.resize(in.size());
            REQUIRE(in.size() >= 4);
            int64_t placed = 0, bytes = 0;
            CHECK_OK(r.m.prompt_swap(in, out, &r.h, &placed, &bytes));
            CHECK_EQ(placed, (int64_t)in.size());
            std::vector<int32_t> prb_in, prb_out, band;
            for (int32_t u : in) if (r.m.prb_resident(u)) prb_in.push_back(u);
            for (int32_t u : out) if (r.m.prb_pooled(u)) prb_out.push_back(u);
            for (int32_t u : prb_out) if (r.plan.units[(size_t)u].layer >= kBand) band.push_back(u);
            REQUIRE(!band.empty());
            REQUIRE(band.size() < prb_out.size());
            r.m.prb_settle();
            const int32_t bvd_t = arm == 0 ? kBand : INT32_MAX;
            int64_t held_all = 0;
            for (int l = 0; l < kBody; ++l) {   /* engine.cpp prb_leave_part with lever BVD's rule */
                r.work.run(r.compute);
                std::vector<int32_t> drop, keep;
                for (int32_t u : prb_in) (r.plan.units[(size_t)u].layer == l ? drop : keep).push_back(u);
                if (bvd_t != INT32_MAX) {
                    std::map<int32_t, int64_t> owed;
                    for (int32_t u : prb_out)
                        if (r.m.prb_pooled(u) && r.plan.units[(size_t)u].layer >= bvd_t) ++owed[r.plan.units[(size_t)u].slab_class];
                    for (int32_t u : keep)
                        if (r.plan.units[(size_t)u].layer < l && r.m.prb_resident(u)) --owed[r.plan.units[(size_t)u].slab_class];
                    std::vector<int32_t> kl, held;
                    for (int32_t u : drop) kl.push_back(r.plan.units[(size_t)u].slab_class);
                    held_all += rad::bvd_hold(&drop, kl, owed, &held);
                    for (int32_t u : held) keep.push_back(u);
                }
                std::vector<int32_t> back;
                for (int32_t u : prb_out)
                    if (r.m.prb_pooled(u) && r.plan.units[(size_t)u].layer < bvd_t) back.push_back(u);
                std::stable_sort(back.begin(), back.end(), [&](int32_t a, int32_t c) {
                    return r.plan.units[(size_t)a].layer < r.plan.units[(size_t)c].layer;
                });
                if (!drop.empty()) CHECK_OK(r.m.prompt_swap(back, drop, &r.h, &placed, &bytes));
                else placed = 0;
                for (int32_t u : drop) CHECK(r.m.prb_pooled(u));
                for (int32_t u : keep) CHECK(r.m.prb_resident(u));   /* later body layers and the held units stay on the card */
                if (arm == 0)
                    for (int32_t u : band) CHECK(r.m.prb_pooled(u));   /* the band victims wait */
                prb_in.swap(keep);
                std::vector<int32_t> left;
                for (int32_t u : prb_out) if (r.m.prb_pooled(u)) left.push_back(u);
                prb_out.swap(left);
                CHECK(r.bytes_ok());
                CHECK(r.disjoint());
                r.m.prb_settle();
            }
            if (arm == 0) {
                CHECK_EQ(held_all, (int64_t)band.size());   /* one held body unit a band victim (one class here) */
                CHECK_EQ(prb_in.size(), band.size());
                CHECK(prb_out == band);                     /* every victim below the band is back */
            } else {
                CHECK(prb_in.empty());
                CHECK(prb_out.empty());                     /* today: every victim back inside the parts */
                for (int32_t u : band) CHECK(r.m.prb_resident(u));
            }
            /* the leave behind the pass (engine_node.cpp: every segment issued, its copies gated behind them) */
            r.work.run(r.compute);
            std::sort(prb_out.begin(), prb_out.end(), [&](int32_t a, int32_t c) {
                return r.plan.units[(size_t)a].layer < r.plan.units[(size_t)c].layer;
            });
            CHECK_OK(r.m.prompt_swap(prb_out, prb_in, &r.h, &placed, &bytes));
            CHECK_EQ(placed, (int64_t)prb_out.size());
            for (int32_t u : band) CHECK(r.m.prb_resident(u));
            CHECK(r.bytes_ok());
            CHECK(r.disjoint());
            CHECK(r.resident() == before);   /* the residency the entry found */
        }
    }
}

/* Lever LRL (tp8 loop P163 (e), PREFILL round 128; prb_pie.h): the leader's PEL leave rolled under the prompt's last head -- the bit,
 * the cuts' parse, the parts' plan (units by layer, the op one past their last use), and on a PRB rig the mover's parts firing from
 * the run phase's hook (Residency::lrl_at_op) only at their op: a part's units leave by address, the victims come back lowest layer
 * first into their slots, every unit's bytes where its table says, the slots disjoint, and the leave behind the head restores the
 * residency the entry found (the same as one leave). */
TEST(lever_lrl_rolls_the_leaders_leave_under_its_last_head_at_the_first_op_past_each_parts_last_use) {
    CHECK_EQ(rad::kPrbXLrl, 33554432);
    CHECK(!rad::lrl_on(true, 0));
    CHECK(!rad::lrl_on(true, -1));
    CHECK(!rad::lrl_on(true, 33554431));
    CHECK(!rad::lrl_on(true, 23041915));                     /* milestone 10's prefill bits: today's leave */
    CHECK(rad::lrl_on(true, 33554432));
    CHECK(rad::lrl_on(true, 56596347));                      /* + LRL */
    CHECK(!rad::lrl_on(false, 56596347));                    /* a follower ignores it */
    CHECK(!rad::bvd_on(true, 33554432));                     /* no other lever's bit */
    CHECK_EQ(rad::fel_mode(0, 33554432), 0);
    CHECK(rad::lrl_cuts(nullptr, 10) == (std::vector<int32_t>{ 2, 5 }));   /* the default */
    CHECK(rad::lrl_cuts("", 10) == (std::vector<int32_t>{ 2, 5 }));
    CHECK(rad::lrl_cuts("3", 10) == (std::vector<int32_t>{ 3 }));
    CHECK(rad::lrl_cuts("7,3,3", 10) == (std::vector<int32_t>{ 3, 7 }));
    CHECK(rad::lrl_cuts("1,9,10,12", 10) == (std::vector<int32_t>{ 1, 9 }));   /* only inside (0, h) */
    CHECK(rad::lrl_cuts("2,5", 3) == (std::vector<int32_t>{ 2 }));
    CHECK(rad::lrl_cuts("2,5", 2).empty());
    CHECK(rad::lrl_cuts("2,5", 0).empty());
    CHECK(rad::lrl_cuts("0", 10).empty());                   /* a bad entry: no cut at all */
    CHECK(rad::lrl_cuts("2,x", 10).empty());
    CHECK(rad::lrl_cuts("2;5", 10).empty());
    CHECK(rad::lrl_cuts("256", 10).empty());
    {   /* lrl_plan: part k = layers [cut_{k-1}, cut_k), op = one past the part's last use, never below an earlier part's */
        const std::vector<rad::LrlUnit> du = { { 10, 0, 3 }, { 11, 1, 7 }, { 12, 1, 6 }, { 13, 2, 9 }, { 14, 4, 15 }, { 15, 5, 17 },
                                               { 16, 9, 30 }, { 17, 3, 12 } };
        const std::vector<rad::LrlPartPlan> p = rad::lrl_plan(du, { 2, 5 });
        REQUIRE(p.size() == 2);
        CHECK(p[0].units == (std::vector<int32_t>{ 10, 11, 12 }));
        CHECK_EQ(p[0].lo, 0);
        CHECK_EQ(p[0].cut, 2);
        CHECK_EQ(p[0].op, 8);
        CHECK(p[1].units == (std::vector<int32_t>{ 13, 14, 17 }));
        CHECK_EQ(p[1].lo, 2);
        CHECK_EQ(p[1].cut, 5);
        CHECK_EQ(p[1].op, 16);                               /* layers 5 and 9 stay for the leave behind the head */
        const std::vector<rad::LrlPartPlan> q = rad::lrl_plan(du, { 1, 2, 3, 4 });   /* an empty part (layer 3 has unit 17) */
        REQUIRE(q.size() == 4);
        CHECK(q[0].units == (std::vector<int32_t>{ 10 }));
        CHECK(q[1].units == (std::vector<int32_t>{ 11, 12 }));
        CHECK(q[2].units == (std::vector<int32_t>{ 13 }));
        CHECK(q[3].units == (std::vector<int32_t>{ 17 }));
        CHECK_EQ(q[2].op, 10);
        CHECK_EQ(q[3].op, 13);
        const std::vector<rad::LrlUnit> late = { { 20, 0, 40 }, { 21, 1, 5 } };   /* a later part never fires before an earlier one */
        const std::vector<rad::LrlPartPlan> o = rad::lrl_plan(late, { 1, 2 });
        REQUIRE(o.size() == 2);
        CHECK_EQ(o[0].op, 41);
        CHECK_EQ(o[1].op, 41);
        CHECK(rad::lrl_plan(du, {}).empty());
        CHECK(rad::lrl_plan({}, { 2, 5 }).empty());
        CHECK(rad::lrl_plan({ { 30, 7, 3 } }, { 2, 5 }).empty());   /* nothing below the cuts */
    }
    /* The mover on a PRB rig: layers 0-1 the body (h = 2, one cut at 1), 2-3 the tail; the entry swaps the body in against tail
     * victims; the last head's part drops layer 0's body units at the first op past their last use. */
    for (int rep = 0; rep < 6; ++rep) {
        PrbRig r;
        REQUIRE(r.plan.dynamic);
        CHECK_OK(r.build());
        REQUIRE(r.m.prb_keep());
        const std::vector<uint8_t> before = r.resident();
        std::vector<int32_t> body, vic;
        for (int32_t u : r.units) {
            const MoveUnit& mu = r.plan.units[(size_t)u];
            if (mu.layer < 2 && r.m.prb_pooled(u)) body.push_back(u);
            if (mu.layer >= 2 && r.m.prb_resident(u)) vic.push_back(u);
        }
        if (rep & 1) std::reverse(vic.begin(), vic.end());   /* victims in any order: the parts restore them by layer */
        const size_t n = std::min(body.size(), vic.size());
        REQUIRE(n >= 4);
        body.resize(n);
        vic.resize(n);
        int64_t placed = 0, bytes = 0;
        CHECK_OK(r.m.prompt_swap(body, vic, &r.h, &placed, &bytes));   /* PRB's entry */
        CHECK_EQ(placed, (int64_t)n);
        std::vector<int32_t> prb_in, prb_out;
        for (int32_t u : body) if (r.m.prb_resident(u)) prb_in.push_back(u);
        for (int32_t u : vic) if (r.m.prb_pooled(u)) prb_out.push_back(u);
        std::vector<rad::LrlUnit> du;
        int32_t l0 = 0;
        for (int32_t u : prb_in) {
            const MoveUnit& mu = r.plan.units[(size_t)u];
            du.push_back(rad::LrlUnit{ u, mu.layer, mu.last_use_op });
            if (mu.layer == 0) ++l0;
        }
        REQUIRE(l0 > 0);
        REQUIRE(l0 < (int32_t)prb_in.size());
        std::vector<rad::LrlPartPlan> pl = rad::lrl_plan(du, rad::lrl_cuts("1", 2));
        REQUIRE(pl.size() == 1);
        std::vector<Mover::LrlPart> mp(1);
        mp[0].cut = pl[0].cut;
        mp[0].op = pl[0].op;
        mp[0].drop = pl[0].units;
        const int32_t at = pl[0].op;
        for (int32_t u : mp[0].drop) CHECK(r.plan.units[(size_t)u].last_use_op < at);
        std::vector<int32_t> back = prb_out;
        std::stable_sort(back.begin(), back.end(), [&](int32_t a, int32_t c) {
            return r.plan.units[(size_t)a].layer < r.plan.units[(size_t)c].layer;
        });
        ResidencyTable* res = r.m.residency();
        CHECK(!res->lrl_armed());
        CHECK_EQ(res->lrl_next_op(), -1);
        CHECK_OK(r.m.lrl_arm(mp, back, &r.h));
        CHECK(res->lrl_armed());
        CHECK_EQ(res->lrl_next_op(), (int64_t)at);
        r.work.run(r.compute);   /* the head's layers before the part, on the compute stream */
        if (at > 0) CHECK_EQ(res->lrl_at_op((rad_op)(at - 1)), 0);   /* before its op: nothing */
        for (int32_t u : prb_in) CHECK(r.m.prb_resident(u));
        CHECK(res->lrl_armed());
        const bool trig = rep >= 3;   /* reps 3-5: the part may fire only at a later routed read, op at + 1 */
        if (trig) {
            std::vector<Mover::LrlPart> tp;
            r.m.lrl_disarm(&tp);
            REQUIRE(tp.size() == 1);
            CHECK(!tp[0].fired);
            mp[0].trig = { at + 1 };
            CHECK_OK(r.m.lrl_arm(mp, back, &r.h));
            CHECK_EQ(res->lrl_at_op((rad_op)at), 0);                  /* its op, but no later layer's read: nothing */
            CHECK(res->lrl_armed());
            for (int32_t u : prb_in) CHECK(r.m.prb_resident(u));
        }
        CHECK_EQ(res->lrl_at_op((rad_op)(trig ? at + 1 : at)), 1);   /* at its op (its trigger): the part fires */
        CHECK(!res->lrl_armed());
        CHECK_EQ(res->lrl_at_op((rad_op)(at + 2)), 0);               /* once */
        for (int32_t u : prb_in) CHECK(r.m.prb_pooled(u) == (r.plan.units[(size_t)u].layer == 0));
        std::vector<int32_t> left, still;
        for (int32_t u : back) (r.m.prb_resident(u) ? left : still).push_back(u);
        CHECK_EQ((int64_t)left.size(), (int64_t)l0);                 /* one victim back a slot the part freed (one class) */
        for (int32_t u : left)                                       /* the lowest layer first */
            for (int32_t w : still) CHECK(r.plan.units[(size_t)u].layer <= r.plan.units[(size_t)w].layer);
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        std::vector<Mover::LrlPart> got;
        r.m.lrl_disarm(&got);
        REQUIRE(got.size() == 1);
        CHECK(got[0].fired);
        CHECK_EQ(got[0].dropped, (int64_t)l0);
        CHECK_EQ(got[0].placed, (int64_t)l0);
        CHECK(got[0].bytes > 0);
        CHECK(!res->lrl_armed());
        /* the leave behind the head: the rest of the body out, the rest of the victims in */
        r.m.prb_settle();
        r.work.run(r.compute);
        std::vector<int32_t> rest_in;
        for (int32_t u : prb_in) if (!r.m.prb_pooled(u)) rest_in.push_back(u);
        CHECK_OK(r.m.prompt_swap(still, rest_in, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)still.size());
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        CHECK(r.resident() == before);   /* the residency the entry found, as after one leave */
        /* an armed plan disarmed without its op: nothing moved, the flag down */
        std::vector<Mover::LrlPart> mq(1);
        mq[0].cut = 1;
        mq[0].op = 1 << 20;
        mq[0].drop = prb_in;
        CHECK_OK(r.m.lrl_arm(mq, {}, &r.h));
        CHECK(res->lrl_armed());
        CHECK_EQ(res->lrl_at_op(5), 0);
        r.m.lrl_disarm(&got);
        CHECK(!got[0].fired);
        CHECK(!res->lrl_armed());
        CHECK(r.resident() == before);
        CHECK_OK(r.m.lrl_arm({}, {}, &r.h));                         /* no part: never armed */
        CHECK(!res->lrl_armed());
    }
}

TEST(lever_flir_the_followers_idle_entry_recalls_the_loan_first_so_no_body_unit_stays_in_a_lent_slot) {
    CHECK(!rad::flir_on(true, 0));
    CHECK(!rad::flir_on(true, 4194303));
    CHECK(!rad::flir_on(false, 4194304));        /* a leader ignores it (its own LIR is 262144) */
    CHECK(rad::flir_on(true, 4194304));
    CHECK(rad::flir_on(true, 8361851));          /* 4167547 (X + RKR) + FLIR */
    CHECK(!rad::lir_on(false, 4194304));         /* the follower's bit is not the leader's LIR */
    size_t lent_body[2] = { 0, 0 };
    for (int mode = 0; mode < 2; ++mode) {
        PrbRig r;
        REQUIRE(r.plan.dynamic);
        CHECK_OK(r.build(true, true));
        REQUIRE(r.m.prb_keep());
        const int64_t cap = Loan::kAll / 2;
        /* decode: the loan at the decode level, every lent slot filled */
        CHECK_OK(r.m.set_loan(Mover::kLendArena, Loan::kAll));
        for (Deadline dl; (r.m.loan_held(Mover::kLendArena) == 0 || any_busy(r.h, r.plan)) && !dl.passed();)
            CHECK_OK(r.m.idle_tick(&r.h));
        CHECK(r.m.loan_held(Mover::kLendArena) > cap);
        if (mode == 1) {   /* FLIR: lir_loan's recall to 0 */
            CHECK(rad::lir_recalls(r.m.loan(Mover::kLendArena), r.m.loan_held(Mover::kLendArena)));
            CHECK_OK(r.m.reclaim(Mover::kLendArena, 0, &r.h));
            CHECK_EQ(r.m.loan_held(Mover::kLendArena), (int64_t)0);
        }
        /* IFL's step */
        const rad::IflAct a = rad::ifl_act(r.m.loan(Mover::kLendArena), r.m.loan_held(Mover::kLendArena), cap);
        CHECK(a == (mode == 1 ? rad::IflAct::kGrow : rad::IflAct::kShrink));
        if (a == rad::IflAct::kShrink) CHECK_OK(r.m.reclaim(Mover::kLendArena, cap, &r.h));
        else CHECK_OK(r.m.set_loan(Mover::kLendArena, cap));
        /* the entry: the body's pooled units in, as many non-body residents out (by hand, as prb_enter picks) */
        std::vector<int32_t> in, out;
        for (int32_t u : r.units)
            if (!r.h.busy(u) && r.plan.units[(size_t)u].layer < PrbRig::kB && r.m.prb_pooled(u)) in.push_back(u);
        for (int32_t u : r.units) {
            if (r.h.busy(u) || r.plan.units[(size_t)u].layer < PrbRig::kB || !r.m.prb_resident(u)) continue;
            if (out.size() < in.size()) out.push_back(u);
        }
        int64_t placed = 0, bytes = 0;
        if (!in.empty()) CHECK_OK(r.m.prompt_swap(in, out, &r.h, &placed, &bytes));
        r.m.hold_turnover(true);
        CHECK_OK(r.m.idle_tick(&r.h));   /* IFL's fill behind the entry's copies */
        for (Deadline dl; any_busy(r.h, r.plan) && !dl.passed();) CHECK_OK(r.m.idle_tick(&r.h));
        r.m.prb_settle();
        for (int32_t u : r.units) {
            if (r.plan.units[(size_t)u].layer >= PrbRig::kB) continue;
            if (!r.m.prb_resident(u) && !r.m.prb_pooled(u) && r.h.tier(u) == Tier::VRAM) ++lent_body[mode];   /* in a lent slot */
        }
        if (mode == 1) {
            for (int32_t u : r.units)
                if (r.plan.units[(size_t)u].layer < PrbRig::kB && (size_t)placed == in.size()) CHECK(r.m.prb_resident(u) || r.m.prb_pooled(u));
        }
        CHECK(r.m.loan_held(Mover::kLendArena) <= cap);
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
    }
    CHECK_EQ(lent_body[1], (size_t)0);   /* FLIR: no body unit in a lent slot */
    fprintf(stderr, "    FLIR rig: body units in lent slots after the entry: IFL alone %zu, FLIR %zu\n", lent_body[0], lent_body[1]);
}

/* tp8 loop D203 (lever PLG, DECODE round 147; core/place/prb_pie.h): fn4 pp_prb_x + 67108864 x K bounds PRB's entry by the decoding requests
 * over the lanes (at most 2 x (K - 1)); + 1073741824 (PLG-L, with K) leaves a held body above that + 2. Off (K 0): every load enters, nothing
 * leaves (today); the low 26 bits (the PRB sub-levers) never change PLG's decision. */
TEST(lever_plg_bounds_prbs_entry_by_the_decoding_requests_and_plg_l_leaves_above_the_bound_plus_two) {
    /* off: today's rule at every load, no leave */
    for (int x : { 0, 6264699, 23041915, 56596347, 67108863 }) {
        CHECK_EQ(rad::plg_k(x), 0);
        CHECK_EQ(rad::plg_bound(x), (int64_t)-1);
        for (int64_t d : { 0, 1, 4, 16, 32, 1000 }) {
            CHECK(rad::plg_enters(x, d));
            CHECK(!rad::plg_leaves(x, d));
        }
        CHECK(rad::plg_bits_ok(x));
    }
    /* K 1: only an idle decode (a lone cold: the cells, a1 -- 0 decoding) enters; K 2: up to 2; K 15: up to 28 */
    CHECK_EQ(rad::plg_bound(67108864), (int64_t)0);
    CHECK(rad::plg_enters(67108864, 0));
    CHECK(!rad::plg_enters(67108864, 1));
    CHECK(!rad::plg_enters(67108864, 32));
    CHECK_EQ(rad::plg_bound(2 * 67108864), (int64_t)2);
    CHECK(rad::plg_enters(2 * 67108864, 2));
    CHECK(!rad::plg_enters(2 * 67108864, 3));
    CHECK_EQ(rad::plg_k(15 * 67108864), 15);
    CHECK_EQ(rad::plg_bound(15 * 67108864), (int64_t)28);
    CHECK(rad::plg_enters(15 * 67108864, 28));
    CHECK(!rad::plg_enters(15 * 67108864, 29));
    /* the PRB sub-levers' bits beside it do not move the bound (the AgentX form's F + BVD = 23041915) */
    CHECK_EQ(rad::plg_bound(23041915 + 67108864), (int64_t)0);
    CHECK_EQ(rad::plg_bound(56596347 + 3 * 67108864), (int64_t)4);
    /* without PLG-L a held body never leaves on load */
    for (int64_t d : { 0, 3, 32 }) CHECK(!rad::plg_leaves(23041915 + 67108864, d));
    /* PLG-L: leaves above the bound + 2 (K 1: 3 or more decoding; K 3: 7 or more) */
    const int l1 = 23041915 + 67108864 + rad::kPrbXPlgLeave, l3 = 3 * 67108864 + rad::kPrbXPlgLeave;
    CHECK(!rad::plg_leaves(l1, 0));
    CHECK(!rad::plg_leaves(l1, 2));
    CHECK(rad::plg_leaves(l1, 3));
    CHECK(rad::plg_leaves(l1, 32));
    CHECK(!rad::plg_leaves(l3, 6));
    CHECK(rad::plg_leaves(l3, 7));
    /* between the bound and bound + 2 the body neither enters nor leaves (no 25-GiB swap at every chunk of a load at the bound) */
    CHECK(!rad::plg_enters(l3, 5) && !rad::plg_leaves(l3, 5));
    /* the switch's rule: PLG-L only with K */
    CHECK(rad::plg_bits_ok(l1));
    CHECK(rad::plg_bits_ok(2147483647));
    CHECK(!rad::plg_bits_ok(rad::kPrbXPlgLeave));
    CHECK(!rad::plg_bits_ok(23041915 + rad::kPrbXPlgLeave));
    CHECK(!rad::plg_bits_ok(-1));
}

/* ---- dev1129 XPF (lever XKP, fn4 xpf_klist, 29.11.2026) ---------------------------------------------------------------------
 * The mover marks a copy list of a path RAD_COPY_KERNEL | RAD_COPY_KWG(W) only when the switch names the path (1 the prefill
 * stager, 2 PRB / FSB swaps, 4 heat moves; + 8 x (W - 1)), and RAD_COPY_YIELD exactly as before otherwise (unset = the base's
 * flags); the bytes, the units and the residency are the same either way (the host backend copies alike; the device side's kernel
 * is tests/r4d_emu/test_xkpcopy.cpp). The host backend records the flags it is handed (rad_host_list_flags_take). */
extern "C" int rad_host_list_flags_take(unsigned* out, int cap);
static std::vector<unsigned> xkp_take() {
    std::vector<unsigned> v(65536);
    const int n = rad_host_list_flags_take(v.data(), (int)v.size());
    v.resize((size_t)std::min(n, 65536));
    return v;
}
static bool xkp_set(int v) {
    static int step = 100000;
    std::string why;
    if (!fn4::request("xpf_klist", v, &why)) return false;
    int sw[fn4::kSwitches];
    (void)fn4::apply_pending(step++, sw);
    return fn4::xpf_klist() == v;
}
static unsigned xkp_want(int v, int path) {
    return (fn4::xpf_klist_paths(v) & path) ? (RAD_COPY_YIELD | RAD_COPY_KERNEL | RAD_COPY_KWG(fn4::xpf_klist_wg(v))) : RAD_COPY_YIELD;
}

TEST(lever_xkp_the_stagers_lists_are_kernel_lists_only_under_bit_1_and_stage_the_same_bytes) {
    REQUIRE(std::getenv("RADIANCE_XPF_KLIST") == nullptr);
    REQUIRE(fn4::xpf_klist() == 0);
    for (int v : { 0, 2, 4, 6, 8, 1, 1 + 8 * 3, 7 + 8 * 15 }) {
        REQUIRE(xkp_set(v));
        HeatFixture hf;
        Mover m;
        MoverConfig mc;
        CHECK_OK(m.init(hf.f.prog, hf.plan, mc));
        RadStream compute = nullptr;
        CHECK_OK(rad_stream_create(&compute, 0));
        CHECK_OK(m.bind_compute_stream(compute));
        std::vector<int32_t> units, pooled;
        for (int32_t u = 0; u < (int32_t)hf.plan.units.size(); ++u) {
            if (hf.plan.units[(size_t)u].expert < 0) continue;
            units.push_back(u);
            if (hf.plan.units[(size_t)u].tier == Tier::HostPinned) pooled.push_back(u);
        }
        REQUIRE(pooled.size() >= 2);
        std::vector<void*> before(hf.f.prog.weights.size(), nullptr);
        for (rad_weight w = 1; (size_t)w < hf.f.prog.weights.size(); ++w) before[w] = m.residency()->lookup(w)->ptr;
        const int64_t each = align_up(hf.plan.units[(size_t)pooled[0]].bytes, RAD_ALIGN_UNIT);
        const int64_t cap = each * (int64_t)pooled.size();
        std::vector<char> buf((size_t)cap);
        RadEvent done = nullptr;
        CHECK_OK(rad_event_create_local(&done));
        (void)xkp_take();
        std::vector<int32_t> staged;
        CHECK_OK(m.stage_units(units, buf.data(), cap, nullptr, done, &staged));
        CHECK_EQ(staged.size(), pooled.size());
        CHECK_OK(rad_stream_sync(m.transfer_stream()));
        const std::vector<unsigned> fl = xkp_take();
        CHECK_EQ(fl.size(), (size_t)1);   /* one list a staged layer */
        for (unsigned f : fl) CHECK_EQ(f, xkp_want(v, fn4::kXpfKlistStage));
        if (v == 0) CHECK_EQ(fl.empty() ? 0u : fl[0], RAD_COPY_YIELD);   /* unset: the base's flags exactly */
        const bool on = (fn4::xpf_klist_paths(v) & fn4::kXpfKlistStage) != 0;
        CHECK_EQ(m.xkp_lists(0), on ? (uint64_t)1 : (uint64_t)0);
        CHECK_EQ(m.xkp_bytes(0), on ? m.stats().staged_bytes : (uint64_t)0);
        CHECK_EQ(m.xkp_lists(1) + m.xkp_lists(2), (uint64_t)0);
        for (size_t k = 0; k < staged.size(); ++k) {   /* the same bytes at the same places whatever the flags */
            const MoveUnit& mu = hf.plan.units[(size_t)staged[k]];
            for (size_t i = 0; i < mu.weights.size(); ++i) {
                const WeightSlot* sl = m.residency()->lookup(mu.weights[i]);
                CHECK(sl->ptr == buf.data() + (int64_t)k * each + mu.offset[i]);
                CHECK(std::memcmp(sl->ptr, before[mu.weights[i]], (size_t)hf.f.prog.weights[mu.weights[i]].logical_bytes) == 0);
            }
        }
        const std::string rep = m.report();
        CHECK_EQ(rep.find("lever XKP") != std::string::npos, v != 0);   /* the stop lines only once set */
        CHECK_EQ(rep.find("prefill stager (lever XKP's reading): 1 layers") != std::string::npos, v != 0);
        m.unstage_units(staged);
        CHECK_OK(rad_stream_sync(m.transfer_stream()));
        rad_event_destroy(done);
        rad_stream_destroy(compute);
    }
    REQUIRE(xkp_set(0));
}

TEST(lever_xkp_prb_swaps_are_kernel_lists_only_under_bit_2_with_the_same_bytes_and_residency) {
    REQUIRE(xkp_set(0));
    for (int v : { 0, 1, 4, 2, 2 + 8 * 15, 7 }) {
        REQUIRE(xkp_set(v));
        PrbRig r;
        REQUIRE(r.plan.dynamic);
        CHECK_OK(r.build());
        REQUIRE(r.m.prb_keep());
        const std::vector<uint8_t> before = r.resident();
        std::vector<int32_t> body_pooled, other_res;
        for (int32_t u : r.units) {
            const MoveUnit& mu = r.plan.units[(size_t)u];
            if (mu.layer < PrbRig::kB && r.m.prb_pooled(u)) body_pooled.push_back(u);
            if (mu.layer >= PrbRig::kB && r.m.prb_resident(u)) other_res.push_back(u);
        }
        REQUIRE(body_pooled.size() >= 2);
        REQUIRE(other_res.size() >= body_pooled.size());
        std::vector<int32_t> out(other_res.begin(), other_res.begin() + (ptrdiff_t)body_pooled.size());
        rad_stream_sync(r.compute);
        rad_stream_sync(r.m.transfer_stream());
        (void)xkp_take();
        int64_t placed = 0, bytes = 0;
        CHECK_OK(r.m.prompt_swap(body_pooled, out, &r.h, &placed, &bytes));
        CHECK_EQ(placed, (int64_t)body_pooled.size());
        rad_stream_sync(r.compute);
        rad_stream_sync(r.m.transfer_stream());
        std::vector<unsigned> fl = xkp_take();
        CHECK(!fl.empty());
        for (unsigned f : fl) CHECK_EQ(f, xkp_want(v, fn4::kXpfKlistSwap));
        CHECK(r.bytes_ok());
        CHECK(r.disjoint());
        const bool on = (fn4::xpf_klist_paths(v) & fn4::kXpfKlistSwap) != 0;
        CHECK_EQ(r.m.xkp_lists(1), on ? (uint64_t)fl.size() : (uint64_t)0);
        CHECK_EQ(r.m.xkp_bytes(1) > 0, on);
        r.m.prb_settle();
        CHECK_OK(r.m.prompt_swap(out, body_pooled, &r.h, &placed, &bytes));   /* back: the victims return */
        rad_stream_sync(r.compute);
        rad_stream_sync(r.m.transfer_stream());
        fl = xkp_take();
        for (unsigned f : fl) CHECK_EQ(f, xkp_want(v, fn4::kXpfKlistSwap));
        CHECK(r.bytes_ok());
        r.m.prb_settle();
        CHECK(r.resident() == before);
    }
    REQUIRE(xkp_set(0));
}

/* Heat moves (flush_moves): the same promotions, demotions and link bytes, list for list, under 0 and under 4 + 8 (kernels, two
 * workgroups); only the flags differ. */
static void xkp_heat_run(int v, std::vector<unsigned>* flags, MoverStats* st, std::vector<int8_t>* where) {
    REQUIRE(xkp_set(v));
    HeatFixture hf(32, 24);
    HeatEngine h;
    HeatParams hp;
    CHECK_OK(h.init(hf.plan, hp));
    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(hf.f.prog, hf.plan, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(m.bind_compute_stream(compute));
    (void)xkp_take();
    const int32_t counts[4] = {10, 10, 10, 10};
    for (int d = 0; d < 120; ++d) {
        CHECK_OK(m.begin_dispatch(d, &h));
        const int32_t base = d < 60 ? 4 : 20;   /* two rounds of hot experts: promotions, then demotions of the first */
        const int32_t ids[4] = {base, base + 1, base + 2, base + 3};
        h.observe_ids(0, ids, counts, 4);
        std::vector<Swap> sw;
        CHECK_OK(h.step(&sw));
        for (const Swap& s : sw) m.issue(s, &h);
        CHECK_OK(rad_stream_sync(m.transfer_stream()));   /* every copy lands before the next round: the same moves in both runs */
        CHECK_OK(rad_stream_sync(compute));
    }
    for (int d = 120; d < 140; ++d) {
        CHECK_OK(m.begin_dispatch(d, &h));
        CHECK_OK(rad_stream_sync(m.transfer_stream()));
    }
    *flags = xkp_take();
    *st = m.stats();
    where->assign(hf.plan.units.size(), 0);
    for (int32_t u = 0; u < (int32_t)hf.plan.units.size(); ++u) (*where)[(size_t)u] = (int8_t)h.tier(u);
    rad_stream_destroy(compute);
}

TEST(lever_xkp_heat_moves_are_kernel_lists_only_under_bit_4_and_move_the_same_units) {
    std::vector<unsigned> f0, f1;
    MoverStats s0, s1;
    std::vector<int8_t> w0, w1;
    xkp_heat_run(0, &f0, &s0, &w0);
    xkp_heat_run(4 + 8, &f1, &s1, &w1);
    REQUIRE(xkp_set(0));
    CHECK(s0.promotions > 0);
    CHECK_EQ(s1.promotions, s0.promotions);
    CHECK_EQ(s1.demotions, s0.demotions);
    CHECK_EQ(s1.h2d_bytes, s0.h2d_bytes);
    CHECK_EQ(s1.d2h_bytes, s0.d2h_bytes);
    CHECK(w1 == w0);
    CHECK(!f0.empty());
    CHECK_EQ(f1.size(), f0.size());
    for (unsigned f : f0) CHECK_EQ(f, RAD_COPY_YIELD);
    for (unsigned f : f1) CHECK_EQ(f, RAD_COPY_YIELD | RAD_COPY_KERNEL | RAD_COPY_KWG(2));
}

RAD_TEST_MAIN()
