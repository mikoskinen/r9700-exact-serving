/* Lever FSB (tp8 loop D171, DECODE round 135, fn4 pp_xo_skip + 8 x K): which units a pipeline follower copies in behind a BG
 * newcomer body's segment, and which it drops for them.
 *
 * Measured premise (START 57's T1 miss logs, FINDINGS DECODE NOTE 11:40 + ADDENDA 11:53 / 11:54): a follower newcomer's MoE reads
 * ~5.8-6.3 GiB a rank in place (1,397 units, ~constant per newcomer: ~290 of 384 experts live a layer at any >= 800 rows), while the
 * link idles ~120 ms p50 between the body's segments (START 88's P22b lines, the card busy with other lanes' decode passes there).
 * FSB moves part of the next segment's in-place reads into those gaps: behind segment k (the rank parked), up to `budget` pooled
 * units of the next segment's layers [l0, l1), hottest first (layer order, then heat), go into the slots of as many resident units
 * of the layers the body has passed [h, done), coldest first (they are read in place by the passes after, if at all). The copy and
 * its publication are Mover::fsb_swap / fsb_publish's. Pure over the plan, the mover's and the heat engine's state, so the host
 * tests can drive it. */
#pragma once

#include "heat.h"
#include "mover.h"
#include "planner.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

namespace rad {

struct FsbPick {
    std::vector<int32_t> in, out;   /* the units to copy in (layer order, hottest first in a layer) and their victims (coldest first) */
    int64_t cand = 0;               /* pooled candidates in [l0, l1) before the budget */
    int64_t short_vic = 0;          /* in units with no victim of their class (left pooled) */
};

inline FsbPick fsb_pick(const Plan& P, const Mover& m, const HeatEngine& heat, int32_t h, int32_t done, int32_t l0, int32_t l1,
                        int64_t budget) {
    FsbPick r;
    if (budget <= 0 || l1 <= l0 || done <= h) return r;
    struct C { int32_t layer; float heat; int32_t u; };
    std::vector<C> cin;
    struct V { float heat; int32_t u; };
    std::vector<V> vic;
    for (int32_t u = 0; u < (int32_t)P.units.size(); ++u) {
        const MoveUnit& mu = P.units[(size_t)u];
        if (mu.expert < 0 || mu.draft_head || !mu.movable || mu.layer < 0) continue;
        if (heat.busy(u)) continue;
        if (mu.layer >= l0 && mu.layer < l1) {
            if (m.prb_pooled(u)) cin.push_back(C{ mu.layer, heat.heat(u), u });
        } else if (mu.layer >= h && mu.layer < done && !heat.pinned(u) && m.prb_resident(u)) {
            vic.push_back(V{ heat.heat(u), u });
        }
    }
    r.cand = (int64_t)cin.size();
    std::stable_sort(cin.begin(), cin.end(), [](const C& a, const C& c) {
        return a.layer != c.layer ? a.layer < c.layer : a.heat > c.heat;
    });
    std::stable_sort(vic.begin(), vic.end(), [](const V& a, const V& c) { return a.heat < c.heat; });
    std::map<int32_t, std::vector<int32_t>> by_class;   /* victims of each class, coldest first */
    for (const V& v : vic) by_class[P.units[(size_t)v.u].slab_class].push_back(v.u);
    std::map<int32_t, size_t> used;
    for (const C& c : cin) {
        if ((int64_t)r.in.size() >= budget) break;
        const int32_t k = P.units[(size_t)c.u].slab_class;
        auto it = by_class.find(k);
        size_t& n = used[k];
        if (it == by_class.end() || n >= it->second.size()) { ++r.short_vic; continue; }
        r.in.push_back(c.u);
        r.out.push_back(it->second[n++]);
    }
    return r;
}

}  /* namespace rad */
