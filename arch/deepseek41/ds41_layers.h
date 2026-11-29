/* ds41_layers.h -- a node's layer ranges in deepseek41 (tp8 plan, stage S3: RADIANCE_DS41_LAYERS), pure host arithmetic so
 * tests/ds41_layers_test.cpp checks it without a card.
 *
 * Two machines run one model as PP2 x TP4 (~/gpu/ds41/tp8/PLAN.md): each engine process declares, loads and runs only its own
 * layers. The node's layers are named by ranges of trunk layers, hi exclusive, ascending and disjoint:
 *
 *   RADIANCE_DS41_LAYERS=0:20          layers 0..19             (W(0,20)'s follower)
 *   RADIANCE_DS41_LAYERS=20:40         layers 20..39            (W(0,20)'s leader)
 *   RADIANCE_DS41_LAYERS=0:10,32:40    layers 0..9 and 32..39   (W(10,32)'s leader, the wrap-around split)
 *   RADIANCE_DS41_LAYERS=10:32         layers 10..31            (W(10,32)'s follower)
 *
 * Unset, empty, or ranges that cover every layer: the published single-machine engine (Spec::on false). The node that holds
 * the last trunk layer is the leader (the plan's roles): it holds the embedding, the final norm, the head and the DSpark
 * drafter (whose taps are the last layers).
 *
 * RADIANCE_DS41_LAYERS_MODE picks what the node declares besides its layers:
 *   proxy  (default)  the stage timing proxy: a node that runs alone, without the other machine. It declares the embedding,
 *                     the final norm and the head whatever its role (the engine samples from its logits), and its first
 *                     layer, when that is not layer 0, starts from the embedding as layer 0 does (the synthetic boundary
 *                     input: the token rows expanded over the hc streams, one-hot collapse gates); a gap between two of its
 *                     ranges passes the residual stream through (the next held layer's collapse reads the previous held
 *                     layer's output). Answers are not the model's; the step's work per layer is. Only a node whose layers
 *                     read nothing another node computes (needs() empty) runs: W(0,20)'s two nodes.
 *   strict            the node's own part only, as the two-node engine (S4) declares it: the embedding, the final norm, the
 *                     head and the drafter only on the leader, the Engram tables only where an Engram layer is held, and a
 *                     copy of every kv source a held layer reads that another node computes (the KV group bound at that
 *                     source layer: what S6's KV copies fill). Declare-only in this build (no node link): its step refuses.
 *
 * needs() lists what a node's layers read that another node computes: a kv source's compressed latent (attention), its
 * index keys (an index layer's scores), the selections of the last index layer (a compressing layer past it that is no index
 * layer itself), the candidate layer's keep words (an index layer past it), and the DSpark taps (the leader's drafter). Each
 * compressing layer reads the latest kv / index source at or below it (deepseek41.cpp read_cfg), so these are the only
 * cross-layer reads besides the residual stream. */
#ifndef RAD_ARCH_DS41_LAYERS_H
#define RAD_ARCH_DS41_LAYERS_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <tuple>
#include <vector>

namespace rad {
namespace arch {
namespace ds41layers {

constexpr int RAD_PP_MAX_NODES_DS = 4;   /* P3: a chain's nodes (abi/rad_pp.h RAD_PP_MAX_NODES) */

/* The model's per-layer facts the ranges are checked against (deepseek41's Cfg, derived in read_cfg). */
struct Geo {
    int n_layer = 0;
    std::vector<int64_t> ratio;      /* compress ratio a layer, 0: window only */
    std::vector<int> src_of, idx_of; /* the kv / index source a compressing layer reads, -1 none */
    std::vector<char> is_src, is_idx;
    int cand = -1;                   /* the indexer's candidate layer, -1 none */
    std::vector<int> ple;            /* the Engram layers */
    std::vector<int> taps;           /* the DSpark target layers (the drafter reads their input streams) */
};

struct Spec {
    bool on = false;                          /* ranges set that are not every layer */
    bool strict = false;                      /* RADIANCE_DS41_LAYERS_MODE=strict */
    std::vector<std::pair<int, int>> ranges;  /* [lo, hi), ascending, disjoint, adjacent ones merged */
    std::vector<char> own;                    /* a layer this node declares and runs */
    std::vector<int> next;                    /* the next held layer after l, -1 none (every layer's entry) */
    int first = -1, last = -1, n_own = 0;
    bool leader = false;                      /* holds the last trunk layer */
    std::string text;                         /* the ranges as parsed, e.g. "0:10,32:40" */
    bool held(int l) const { return !on || (l >= 0 && l < (int)own.size() && own[(size_t)l]); }
};

/* RADIANCE_DS41_LAYERS's value (`s`, null or empty: unset) and RADIANCE_DS41_LAYERS_MODE's (`mode`, null or empty: proxy)
 * against a model of n_layer trunk layers. 0, or -1 with the reason in *err. */
inline int parse(const char* s, const char* mode, int n_layer, Spec* out, std::string* err) {
    *out = Spec{};
    if (mode && *mode && std::string(mode) != "proxy" && std::string(mode) != "strict") {
        *err = "RADIANCE_DS41_LAYERS_MODE=" + std::string(mode) + " is not proxy or strict";
        return -1;
    }
    out->strict = mode && std::string(mode) == "strict";
    if (!s || !*s) return 0;
    if (n_layer <= 0) {
        *err = "the model has no trunk layers";
        return -1;
    }
    std::vector<std::pair<int, int>> rs;
    const char* p = s;
    while (*p) {
        char* e = nullptr;
        if (*p < '0' || *p > '9') break;
        const long lo = std::strtol(p, &e, 10);
        if (e == p || *e != ':') break;
        p = e + 1;
        if (*p < '0' || *p > '9') break;
        const long hi = std::strtol(p, &e, 10);
        if (e == p) break;
        p = e;
        if (lo < 0 || hi > n_layer || lo >= hi) {
            *err = "RADIANCE_DS41_LAYERS=" + std::string(s) + ": the range " + std::to_string(lo) + ":" + std::to_string(hi) +
                   " is not lo:hi with 0 <= lo < hi <= " + std::to_string(n_layer);
            return -1;
        }
        if (!rs.empty() && lo < rs.back().second) {
            *err = "RADIANCE_DS41_LAYERS=" + std::string(s) + ": the ranges are not ascending and disjoint";
            return -1;
        }
        if (!rs.empty() && lo == rs.back().second) rs.back().second = (int)hi;
        else rs.emplace_back((int)lo, (int)hi);
        if (*p == ',') {
            ++p;
            if (!*p) break;   /* a trailing comma: malformed */
            continue;
        }
        if (*p) break;
        p = nullptr;
        break;
    }
    if (p != nullptr || rs.empty()) {
        *err = "RADIANCE_DS41_LAYERS=" + std::string(s) + " is not lo:hi[,lo:hi...] (trunk layers, hi exclusive)";
        return -1;
    }
    Spec& o = *out;
    o.own.assign((size_t)n_layer, 0);
    for (const auto& r : rs)
        for (int l = r.first; l < r.second; ++l) o.own[(size_t)l] = 1;
    for (int l = 0; l < n_layer; ++l) o.n_own += o.own[(size_t)l];
    o.ranges = rs;
    for (size_t i = 0; i < rs.size(); ++i)
        o.text += (i ? "," : "") + std::to_string(rs[i].first) + ":" + std::to_string(rs[i].second);
    if (o.n_own == n_layer) {   /* every layer: the published engine */
        const bool strict = o.strict;
        const std::string t = o.text;
        o = Spec{};
        o.strict = strict;
        o.text = t;
        return 0;
    }
    o.on = true;
    o.first = rs.front().first;
    o.last = rs.back().second - 1;
    o.leader = o.own[(size_t)n_layer - 1] != 0;
    o.next.assign((size_t)n_layer, -1);
    int nx = -1;
    for (int l = n_layer - 1; l >= 0; --l) {
        o.next[(size_t)l] = nx;
        if (o.own[(size_t)l]) nx = l;
    }
    return 0;
}

enum class Need { Latent, IndexKeys, Sel, Keep, Tap };
inline const char* need_name(Need k) {
    switch (k) {
    case Need::Latent: return "compressed latent";
    case Need::IndexKeys: return "index keys";
    case Need::Sel: return "selections";
    case Need::Keep: return "keep words";
    case Need::Tap: return "DSpark tap";
    }
    return "?";
}
struct Dep {
    int layer = -1;   /* the held layer that reads it (for a tap: the leader's drafter, -1) */
    int from = -1;    /* the layer that computes it, on another node */
    Need kind = Need::Latent;
};

/* What the node's layers read that another node computes, in layer order. `drafter`: the node declares the drafter (the
 * leader, or a proxy that holds the taps). */
inline std::vector<Dep> needs(const Geo& g, const Spec& s, bool drafter) {
    std::vector<Dep> v;
    if (!s.on) return v;
    for (int l = 0; l < g.n_layer; ++l) {
        if (!s.own[(size_t)l] || g.ratio[(size_t)l] <= 0) continue;
        const int src = g.src_of[(size_t)l], idx = g.idx_of[(size_t)l];
        if (src >= 0 && !s.own[(size_t)src]) v.push_back({ l, src, Need::Latent });
        if (g.is_idx[(size_t)l]) {
            if (src >= 0 && !s.own[(size_t)src]) v.push_back({ l, src, Need::IndexKeys });
            if (g.cand >= 0 && g.cand < l && g.ratio[(size_t)g.cand] == g.ratio[(size_t)l] && !s.own[(size_t)g.cand])
                v.push_back({ l, g.cand, Need::Keep });
        } else if (idx >= 0 && !s.own[(size_t)idx]) {
            v.push_back({ l, idx, Need::Sel });
        }
    }
    if (drafter)
        for (int t : g.taps)
            if (t >= 0 && t < g.n_layer && !s.own[(size_t)t]) v.push_back({ -1, t, Need::Tap });
    return v;
}

/* The foreign kv sources whose caches a strict node holds a copy of (layer, latent, index keys): every source a Latent /
 * IndexKeys need names, ascending. */
struct Copy {
    int layer = -1;
    bool latent = false, index = false;
};
inline std::vector<Copy> copies(const std::vector<Dep>& deps) {
    std::vector<Copy> c;
    for (const Dep& d : deps) {
        if (d.kind != Need::Latent && d.kind != Need::IndexKeys) continue;
        size_t i = 0;
        while (i < c.size() && c[i].layer != d.from) ++i;
        if (i == c.size()) {
            size_t at = 0;
            while (at < c.size() && c[at].layer < d.from) ++at;
            c.insert(c.begin() + (std::ptrdiff_t)at, Copy{ d.from, false, false });
            i = at;
        }
        (d.kind == Need::Latent ? c[i].latent : c[i].index) = true;
    }
    return c;
}

/* ---------------------------------------------------------------- tp8 S6: the crossings of a general cut W(h, t)
 *
 * The leader holds [0, h) and [t, n), the follower [h, t). X1 (leader -> follower) enters the follower's layer h, X2
 * (follower -> leader) the leader's layer t. A crossing carries what the receiving node's layers read that the sending
 * node computed: the residual stream at the boundary (the inputs of the boundary op, as S4's X2; at h = 0 X1 carries the
 * embedding's output instead), and the receiver's needs() -- a kv source's new entries (the receiver keeps a copy of that
 * source's cache, written at the same pages with the same store op), the selections of the last index layer before the
 * boundary, the candidate layer's keep words. Each compressing layer reads the latest kv / index source at or below it, so
 * a crossing carries at most one source's entries, one layer's selections and one keep: the receiving layers past the
 * boundary read the latest ones below it until the receiver's own next source / index layer. The DSpark taps must be the
 * leader's own (t at or below the first tap): the drafter is the leader's. */
struct Crossing {
    int ring = 0;            /* 0 X1, 1 X2 */
    int at = -1;             /* the receiver's first layer after the crossing: h (X1) or t (X2) */
    bool residual = true;    /* the boundary op's inputs; false only for X1 at h == 0 (the embedding's output) */
    int sel = -1;            /* the index layer whose selections cross, -1 none */
    int keep = -1;           /* the candidate layer whose keep words cross, -1 none */
    int src = -1;            /* the kv source whose new entries cross (the receiver's copy), -1 none */
    bool latent = false;     /* ... its compressed latent */
    bool index = false;      /* ... its index keys */
};

/* The two crossings of W(h, t) on a model of g.n_layer layers; 0, or -1 with the reason in *err (a cut the geometry does
 * not allow: outside the model, the leader without the last layer, a tap on the follower, a crossing that would carry two
 * sources' entries / two layers' selections). */
inline int crossings(const Geo& g, int h, int t, Crossing out[2], std::string* err) {
    const int n = g.n_layer;
    if (h < 0 || t <= h || t >= n) {
        *err = "W(" + std::to_string(h) + "," + std::to_string(t) + ") is not 0 <= h < t < " + std::to_string(n) +
               " (the follower holds [h, t), the leader every other layer and the last one)";
        return -1;
    }
    Spec fol, lead;
    std::string e;
    const std::string fs = std::to_string(h) + ":" + std::to_string(t);
    const std::string ls = (h > 0 ? "0:" + std::to_string(h) + "," : std::string()) + std::to_string(t) + ":" + std::to_string(n);
    if (parse(fs.c_str(), "strict", n, &fol, &e) < 0 || parse(ls.c_str(), "strict", n, &lead, &e) < 0) {
        *err = e;
        return -1;
    }
    const std::vector<Dep> df = needs(g, fol, false), dl = needs(g, lead, true);
    for (int k = 0; k < 2; ++k) {
        Crossing& c = out[k];
        c = Crossing{};
        c.ring = k;
        c.at = k == 0 ? h : t;
        c.residual = !(k == 0 && h == 0);
        for (const Dep& d : k == 0 ? df : dl) {
            if (d.kind == Need::Tap) {
                *err = "the DSpark drafter reads layer " + std::to_string(d.from) + "'s input, which W(" + std::to_string(h) +
                       "," + std::to_string(t) + ") puts on the follower (the drafter is the leader's: t <= the first tap)";
                return -1;
            }
            int* slot = d.kind == Need::Sel ? &c.sel : d.kind == Need::Keep ? &c.keep : &c.src;
            if (*slot >= 0 && *slot != d.from) {
                *err = "X" + std::to_string(k + 1) + " of W(" + std::to_string(h) + "," + std::to_string(t) + ") would carry " +
                       need_name(d.kind) + " of layers " + std::to_string(*slot) + " and " + std::to_string(d.from);
                return -1;
            }
            *slot = d.from;
            if (d.kind == Need::Latent) c.latent = true;
            if (d.kind == Need::IndexKeys) c.index = true;
        }
        /* (review of S6) The crossing ships the sender's buffers as they are after its last layer before the boundary:
         * the latent / index-key / page planes hold the LAST kv source the sender computed, the selection plane its LAST
         * index layer's. So the source / index layer that crosses must be the sender's last one below the boundary, or
         * the receiver would store another source's entries into its copy (or read another layer's selections). True of
         * every cut on DeepSeek-V4.1-Flash (sources and index layers of one ratio are consecutive); refused by name on a
         * geometry where it is not. */
        const Spec& snd = k == 0 ? lead : fol;
        const auto last_below = [&](const std::vector<char>& is, int from) {
            for (int l = c.at - 1; l > from; --l)
                if (snd.held(l) && is[(size_t)l]) return l;
            return -1;
        };
        const int ls = c.src >= 0 ? last_below(g.is_src, c.src) : -1, li = c.sel >= 0 ? last_below(g.is_idx, c.sel) : -1;
        if ((c.src >= 0 && !snd.held(c.src)) || (c.sel >= 0 && !snd.held(c.sel)) || (c.keep >= 0 && !snd.held(c.keep)) ||
            ls >= 0 || li >= 0) {
            *err = "X" + std::to_string(k + 1) + " of W(" + std::to_string(h) + "," + std::to_string(t) + ") would carry " +
                   (ls >= 0 ? "kv source " + std::to_string(c.src) + "'s entries, but the sending node computes kv source " +
                                  std::to_string(ls) + " after it (its latent planes then hold " + std::to_string(ls) + "'s)"
                    : li >= 0 ? "index layer " + std::to_string(c.sel) + "'s selections, but the sending node runs index layer " +
                                    std::to_string(li) + " after it"
                              : std::string("a layer's entries the sending node does not hold"));
            return -1;
        }
    }
    return 0;
}

/* tp8 dev M4 (loop FINDINGS F12): a follower segment boundary s of W(h, t), h < s < t. The follower's pass runs [h, s), then
 * other lanes' passes, then [s, t) -- and those passes rewrite the step's activations. The segment before s saves (and the
 * one from s restores) on this node what is read at or after s of what [h, s) computed:
 *   - what a cut W(s, t)'s X1 would carry into layer s -- the residual (the boundary op's inputs), the selections, the keep
 *     words layers [s, t) read -- without its kv source: this node holds its caches and its copies;
 *   - what this pass's X2 (at t) ships that a layer below s computed: its kv source's new entries (the latent / index-key /
 *     page planes keep the last source the follower computed until X2's send: no source lies in [s, t) then), its
 *     selections and keep words when their layer is below s.
 * Missing the second half is F12: at W(10,32) X2 ships layer 20's entries, a decode pass between segments after 20 rewrote
 * the planes, and the leader's copy of source 20 took that pass's rows. 0 with *out, or -1 with the reason. */
inline int segment_crossing(const Geo& g, int h, int s, int t, Crossing* out, std::string* err) {
    if (s <= h || s >= t) {
        *err = "a segment boundary " + std::to_string(s) + " outside (" + std::to_string(h) + ", " + std::to_string(t) + ")";
        return -1;
    }
    Crossing whole[2], at_s[2];
    if (crossings(g, h, t, whole, err) < 0 || crossings(g, s, t, at_s, err) < 0) return -1;
    Crossing c = at_s[0];
    c.src = -1;
    c.latent = c.index = false;
    const Crossing& x2 = whole[1];
    if (x2.src >= 0 && x2.src < s) {
        c.src = x2.src;
        c.latent = x2.latent;
        c.index = x2.index;
    }
    for (const auto& [mine, theirs, what] : { std::tuple<int*, int, const char*>{ &c.sel, x2.sel, "selections" },
                                              std::tuple<int*, int, const char*>{ &c.keep, x2.keep, "keep words" } }) {
        if (theirs < 0 || theirs >= s) continue;
        if (*mine >= 0 && *mine != theirs) {   /* one plane holds the last one below s: both are it on every cut that parses */
            *err = "segment boundary " + std::to_string(s) + " of W(" + std::to_string(h) + "," + std::to_string(t) +
                   ") would save the " + what + " of layers " + std::to_string(*mine) + " and " + std::to_string(theirs);
            return -1;
        }
        *mine = theirs;
    }
    *out = c;
    return 0;
}

/* tp8 dev M9: a leader segment boundary s of W(h, t) -- in its head (0 < s < h) or its tail (t < s < n). The leader's part
 * runs [.., s), then other lanes' parts (which rewrite the step's activations), then [s, ..). The segment before s saves (and
 * the one from s restores) what is read at or after s of what this pass computed before it:
 *   - what the layers from s to the part's end read of the layers below s -- the residual (the boundary op's inputs), the
 *     selections and the keep words (needs() of [s, h) or [s, n)); no kv source: this node holds its caches and its copies;
 *   - a head boundary also what the head's X1 (at h) ships that a layer below s computed (its kv source's new entries: the
 *     latent / index-key / page planes keep the last source the leader computed until X1's send; its selections, its keep
 *     words), as segment_crossing does for the follower's X2.
 * A tail boundary past the first DSpark tap is refused (the drafter reads the taps after the tail: they must be the last
 * segment's). 0 with *out, or -1 with the reason. */
inline int lead_segment_crossing(const Geo& g, int h, int s, int t, Crossing* out, std::string* err) {
    const int n = g.n_layer;
    const bool head = s > 0 && s < h, tail = s > t && s < n;
    if (!head && !tail) {
        *err = "a leader segment boundary " + std::to_string(s) + " outside (0, " + std::to_string(h) + ") and (" +
               std::to_string(t) + ", " + std::to_string(n) + ")";
        return -1;
    }
    for (int tp : g.taps)
        if (tail && tp < s) {
            *err = "a tail boundary " + std::to_string(s) + " past the DSpark tap at layer " + std::to_string(tp) +
                   " (the drafter reads the taps after the tail)";
            return -1;
        }
    Spec rx;
    std::string e;
    const std::string rs = std::to_string(s) + ":" + std::to_string(head ? h : n);
    if (parse(rs.c_str(), "strict", n, &rx, &e) < 0) {
        *err = e;
        return -1;
    }
    Crossing c;
    c.ring = 0;
    c.at = s;
    c.residual = true;
    for (const Dep& d : needs(g, rx, false)) {
        if (d.kind == Need::Latent || d.kind == Need::IndexKeys || d.kind == Need::Tap) continue;
        int* slot = d.kind == Need::Sel ? &c.sel : &c.keep;
        if (*slot >= 0 && *slot != d.from) {
            *err = "leader segment boundary " + std::to_string(s) + " would save the " + need_name(d.kind) + " of layers " +
                   std::to_string(*slot) + " and " + std::to_string(d.from);
            return -1;
        }
        *slot = d.from;
    }
    if (head) {
        Crossing whole[2];
        if (crossings(g, h, t, whole, err) < 0) return -1;
        const Crossing& x1 = whole[0];
        if (x1.src >= 0 && x1.src < s) {
            c.src = x1.src;
            c.latent = x1.latent;
            c.index = x1.index;
        }
        for (const auto& [mine, theirs, what] : { std::tuple<int*, int, const char*>{ &c.sel, x1.sel, "selections" },
                                                  std::tuple<int*, int, const char*>{ &c.keep, x1.keep, "keep words" } }) {
            if (theirs < 0 || theirs >= s) continue;
            if (*mine >= 0 && *mine != theirs) {
                *err = "leader segment boundary " + std::to_string(s) + " of W(" + std::to_string(h) + "," + std::to_string(t) +
                       ") would save the " + what + " of layers " + std::to_string(*mine) + " and " + std::to_string(theirs);
                return -1;
            }
            *mine = theirs;
        }
    }
    *out = c;
    return 0;
}

/* tp8 loop P28 (the newcomer's own cut, the c32 direction): W(h, t) decodes as always, but a BAND pass -- a fresh prompt's
 * BG pass -- runs the leader's head over [0, h + k): the band [h, h + k) is held on both nodes (its decode owner stays the
 * follower), the follower runs [h + k, t), the leader's tail [t, n). The band pass's X1 enters layer h + k and carries
 *   - what X1 of a cut W(h + k, t) carries (`x1`: the residual, the selections / keep words / a source's new entries that
 *     [h + k, t) reads of the layers below h + k);
 *   - the source entries X1 of W(h, t) carries for the follower's copy (`copy_*`: W(10,32): source 8's latent), which the
 *     band layers' later decode passes on the follower attend over;
 *   - every band layer's new window keys (`window`), which the follower, their decode owner, would have stored.
 * Refused (this round's form): k < 1 or h + k >= t; an Engram layer or a DSpark tap in the band; a kv source in the band (its
 * compressed latent, index keys and compressor tail would cross too: a later round); two sources' entries in one crossing
 * (the latent planes hold the last source the sender computed); a band pass whose X2 would differ from W(h, t)'s (the tail
 * must read what it reads after a decode pass). 0 with *out, or -1 with the reason. */
struct Band {
    int h = -1, k = 0, at = -1, t = -1;   /* the band [h, h + k); its X1 enters `at` = h + k */
    Crossing x1;                          /* X1 of W(h + k, t) */
    int copy_src = -1;                    /* X1 of W(h, t)'s source for the follower's copy, -1 none */
    bool copy_latent = false, copy_index = false;
    std::vector<int> window;              /* the band layers whose window keys cross, ascending */
};
inline int band_crossing(const Geo& g, int h, int k, int t, Band* out, std::string* err) {
    const int n = g.n_layer;
    if (k < 1 || h < 0 || h + k >= t || t >= n) {
        *err = "a band of " + std::to_string(k) + " layer(s) over W(" + std::to_string(h) + "," + std::to_string(t) +
               ") is not 1 <= k < t - h (the follower must keep at least one layer of a band pass)";
        return -1;
    }
    const int a = h + k;
    for (int l = h; l < a; ++l) {
        const char* why = nullptr;
        for (int p : g.ple) if (p == l) why = "an Engram layer (its tables and token state would be held on both nodes)";
        for (int tp : g.taps) if (tp == l) why = "a DSpark tap (the drafter is the leader's)";
        if (g.is_src[(size_t)l] && g.ratio[(size_t)l] > 0)
            why = "a kv source (its compressed latent, index keys and compressor tail would cross too: not this round's form)";
        if (why) {
            *err = "band [" + std::to_string(h) + ", " + std::to_string(a) + ") of W(" + std::to_string(h) + "," +
                   std::to_string(t) + ") holds layer " + std::to_string(l) + ", " + why;
            return -1;
        }
    }
    Crossing base[2], at_a[2];
    if (crossings(g, h, t, base, err) < 0 || crossings(g, a, t, at_a, err) < 0) return -1;
    Band b;
    b.h = h;
    b.k = k;
    b.at = a;
    b.t = t;
    b.x1 = at_a[0];
    if (base[0].src >= 0) {
        b.copy_src = base[0].src;
        b.copy_latent = base[0].latent;
        b.copy_index = base[0].index;
        if (b.x1.src >= 0 && b.x1.src != b.copy_src) {
            *err = "a band pass's X1 at " + std::to_string(a) + " would carry kv source " + std::to_string(b.x1.src) +
                   "'s entries and the follower's copy of source " + std::to_string(b.copy_src) + "'s";
            return -1;
        }
    }
    const Crossing& x2b = at_a[1];
    const Crossing& x2 = base[1];
    if (x2b.src != x2.src || x2b.latent != x2.latent || x2b.index != x2.index || x2b.sel != x2.sel || x2b.keep != x2.keep) {
        *err = "a band pass's X2 of W(" + std::to_string(a) + "," + std::to_string(t) + ") differs from W(" + std::to_string(h) +
               "," + std::to_string(t) + ")'s (the leader's tail would read another form)";
        return -1;
    }
    for (int l = h; l < a; ++l) b.window.push_back(l);
    *out = b;
    return 0;
}

/* tp8 loop D39 (the TAIL band, QUEUE D39 design): a fresh BG newcomer's pass of W(h, t) whose follower stops at t - j -- X2 of
 * W(h, t - j) -- and whose leader's tail runs [t - j, n); decode passes stay W(h, t)'s, so the band layers' window keys belong
 * to the follower, which writes them itself: a window key of row p at layer l is the key chain of layer l's INPUT row p, and the
 * follower holds layer t - j's input rows (they are X2's residual). So this form takes j = 1 only (for j > 1 the follower holds
 * no input row of layer t - j + 1: a window cone, later). Refused: j != 1, t - j <= h (the follower must keep a layer), t >= n;
 * an Engram layer, a DSpark tap or a kv source in [t - j, t) (a source's compressed latent, index keys and compressor tail are
 * the leader's to copy, not the follower's to rewrite); an X2 of W(h, t - j) whose kv source entries differ from W(h, t)'s
 * (the leader's copy of the source is one plane set). Its selections / keep words may differ (at W(10,32) j 1 the band layer 31
 * reads index layer 28's selections, which W(10,32)'s X2 does not carry): the plugin declares the band's X2 as a second form,
 * as P28's band X1. 0 with *out, or -1 with the reason. */
struct TailBand {
    int h = -1, j = 0, at = -1, t = -1;   /* the band [t - j, t); X2 enters the leader at `at` = t - j */
    Crossing x2;                          /* X2 of W(h, t - j) */
    std::vector<int> window;              /* the band layers whose window keys the follower writes from its own rows */
};
inline int tail_band_crossing(const Geo& g, int h, int t, int j, TailBand* out, std::string* err) {
    const int n = g.n_layer;
    if (j != 1 || h < 0 || t - j <= h || t >= n) {
        *err = "a tail band of " + std::to_string(j) + " layer(s) over W(" + std::to_string(h) + "," + std::to_string(t) +
               ") is not j = 1 with t - 1 > h (this form: the follower writes the band layer's window keys from its own X2 rows)";
        return -1;
    }
    const int a = t - j;
    for (int l = a; l < t; ++l) {
        const char* why = nullptr;
        for (int p : g.ple) if (p == l) why = "an Engram layer (its tables and token state would be held on both nodes)";
        for (int tp : g.taps) if (tp == l) why = "a DSpark tap (the drafter is the leader's)";
        if (g.is_src[(size_t)l] && g.ratio[(size_t)l] > 0)
            why = "a kv source (its compressed latent, index keys and compressor tail are written once, by its decode owner)";
        if (why) {
            *err = "tail band [" + std::to_string(a) + ", " + std::to_string(t) + ") of W(" + std::to_string(h) + "," +
                   std::to_string(t) + ") holds layer " + std::to_string(l) + ", " + why;
            return -1;
        }
    }
    Crossing base[2], at_a[2];
    if (crossings(g, h, t, base, err) < 0 || crossings(g, h, a, at_a, err) < 0) return -1;
    const Crossing& x2b = at_a[1];
    const Crossing& x2 = base[1];
    if (x2b.src != x2.src || x2b.latent != x2.latent || x2b.index != x2.index) {
        *err = "a tail band pass's X2 of W(" + std::to_string(h) + "," + std::to_string(a) + ") carries another kv source's entries "
               "than W(" + std::to_string(h) + "," + std::to_string(t) + ")'s (the leader holds one copy)";
        return -1;
    }
    TailBand b;
    b.h = h;
    b.j = j;
    b.at = a;
    b.t = t;
    b.x2 = x2b;
    for (int l = a; l < t; ++l) b.window.push_back(l);
    *out = b;
    return 0;
}

/* tp8 loop P41 (QUEUE P41's form of 09:30 / 10:08): the HEAD band on the FOLLOWER -- at W(h, t) a lone cold prompt's body chunk
 * may run layer l = h - 1 on the follower (a REVERSE pass: the leader's head over [0, l) and layer l's key chain only, X1 of
 * W(l, t) = layer l's input rows), every other pass as W(h, t). Layer l's window keys stay whole on BOTH nodes: the leader writes
 * them in every pass (the whole layer, or in a reverse pass its key chain: a window key of row p at layer l is the key chain of
 * layer l's INPUT row p, which the leader computed), the follower in a reverse pass from X1's residual and in a normal PROMPT
 * pass from the keys a second X1 form carries -- W(h, t)'s X1 + layer l's window keys = P28's band X1 of the band [l, h)
 * (band_crossing(g, l, 1, t)). Decode passes stay W(h, t)'s without keys (the follower's copy lags there: the engine reverses
 * only chunks whose earlier rows all crossed in one of the two forms). Refused: h < 2 (the leader must keep a layer), l an
 * Engram layer, a DSpark tap or a kv source (band_crossing's rules: a source's latent / index keys / compressor tail are written
 * once, by the leader), an X1 of W(l, t) whose kv source / selections / keep differ from W(h, t)'s (the follower's copy of the
 * source is one plane set; layers [h, t) read the same selections either way), an X2 that differs. 0 with *out, or -1. */
struct RBand {
    int h = -1, t = -1, l = -1;   /* the band layer l = h - 1 */
    Crossing x1r;                 /* a reverse pass's X1: W(l, t)'s */
    Band x1k;                     /* a normal prompt pass's X1: W(h, t)'s + layer l's window keys (x1k.x1, x1k.window = {l}) */
};
inline int head_rband_crossing(const Geo& g, int h, int t, RBand* out, std::string* err) {
    if (h < 2) {
        *err = "a head band on the follower at W(" + std::to_string(h) + "," + std::to_string(t) +
               ") needs h >= 2 (the leader keeps layers [0, h - 1))";
        return -1;
    }
    const int l = h - 1;
    Band k;
    if (band_crossing(g, l, 1, t, &k, err) < 0) return -1;
    Crossing base[2], rev[2];
    if (crossings(g, h, t, base, err) < 0 || crossings(g, l, t, rev, err) < 0) return -1;
    const Crossing &a = rev[0], &b = base[0];
    if (a.src != b.src || a.latent != b.latent || a.index != b.index || a.sel != b.sel || a.keep != b.keep) {
        *err = "a reverse pass's X1 of W(" + std::to_string(l) + "," + std::to_string(t) + ") carries other entries / selections / "
               "keep words than W(" + std::to_string(h) + "," + std::to_string(t) + ")'s (the follower's copy is one plane set)";
        return -1;
    }
    const Crossing &a2 = rev[1], &b2 = base[1];
    if (a2.src != b2.src || a2.latent != b2.latent || a2.index != b2.index || a2.sel != b2.sel || a2.keep != b2.keep) {
        *err = "a reverse pass's X2 of W(" + std::to_string(l) + "," + std::to_string(t) + ") differs from W(" + std::to_string(h) +
               "," + std::to_string(t) + ")'s";
        return -1;
    }
    out->h = h;
    out->t = t;
    out->l = l;
    out->x1r = a;
    out->x1k = k;
    return 0;
}

/* tp8 S5 + S6: with lanes the leader issues a lane step's pass in two parts -- its head (layers [0, h), X1) and its tail
 * (X2, layers [t, n)) -- with other lanes' parts between them, which rewrite the step's activations. What its tail reads
 * of its head must then be kv / state (paged per sequence) or cross in X2: a layer >= t that reads the selections of an
 * index layer < h, or an index layer >= t that reads the keep words of a candidate layer < h, would read another lane's.
 * Those reads, in layer order (empty: lanes may run W(h, t)); at h = 0 there are none. */
inline std::vector<Dep> head_tail_reads(const Geo& g, int h, int t) {
    std::vector<Dep> v;
    if (h <= 0) return v;
    for (int l = std::max(t, 0); l < g.n_layer; ++l) {
        if (g.ratio[(size_t)l] <= 0) continue;
        if (g.is_idx[(size_t)l]) {
            if (g.cand >= 0 && g.cand < h && g.cand < l && g.ratio[(size_t)g.cand] == g.ratio[(size_t)l])
                v.push_back({ l, g.cand, Need::Keep });
        } else if (g.idx_of[(size_t)l] >= 0 && g.idx_of[(size_t)l] < h) {
            v.push_back({ l, g.idx_of[(size_t)l], Need::Sel });
        }
    }
    return v;
}

/* Which source layers a node binds to its compressed / index / tail groups (S6): a source it holds (its own stores), or
 * the source a crossing into it copies (the copy store, latent and / or index keys). A group none of the node's layers
 * reads is bound at its first source and zeroed (no pool carved: S4's rule). `bytes_*`: the bytes a token of one bound
 * layer (deepseek41: latent / index entry bytes over the ratio). */
struct Binds {
    std::vector<char> comp, index, tail;   /* per layer: bound */
    std::vector<char> comp_zero_r, index_zero_r;   /* per ratio (index = ratio): every bound layer of it is unread here */
};
inline Binds binds(const Geo& g, const Spec& s, const Crossing* into /* the crossing into this node, or null */) {
    const int n = g.n_layer;
    Binds b;
    b.comp.assign((size_t)n, 0);
    b.index.assign((size_t)n, 0);
    b.tail.assign((size_t)n, 0);
    int64_t rmax = 0;
    for (int l = 0; l < n; ++l) rmax = std::max<int64_t>(rmax, g.ratio[(size_t)l]);
    b.comp_zero_r.assign((size_t)rmax + 1, 1);
    b.index_zero_r.assign((size_t)rmax + 1, 1);
    for (int l = 0; l < n; ++l) {
        if (!g.is_src[(size_t)l] || g.ratio[(size_t)l] <= 0) continue;
        const bool own = s.held(l);
        const bool cpl = into && into->src == l && into->latent, cpi = into && into->src == l && into->index;
        b.comp[(size_t)l] = own || cpl;
        b.index[(size_t)l] = own || cpi;
        b.tail[(size_t)l] = own && g.ratio[(size_t)l] > 1;
    }
    /* a ratio's group is read here iff a held compressing layer of that ratio exists (every compressing layer reads its
     * source's latent; an index layer its source's index keys) */
    for (int l = 0; l < n; ++l) {
        if (!s.held(l) || g.ratio[(size_t)l] <= 0) continue;
        b.comp_zero_r[(size_t)g.ratio[(size_t)l]] = 0;
        /* read by a held index layer, or written by a held source's index-key store */
        if (g.is_idx[(size_t)l] || g.is_src[(size_t)l]) b.index_zero_r[(size_t)g.ratio[(size_t)l]] = 0;
    }
    return b;
}

/* ---------------------------------------------------------------- P3 (twelve cards, 26.11.2026): a CHAIN of hops (--pp-stages)
 *
 * A lane step's layers run as hops in layer order: hop 0 the leader's head [0, h), the last hop its tail [t, n), every hop
 * between a range of a follower stage (rank >= 1); a stage may hold several ranges (a "looped" stage, visited more than once
 * a step). Crossing j (1 .. hops - 1) enters hop j's first layer `at` from hop j - 1's node. Between two of a node's hops the
 * node runs other lanes' passes, which rewrite every activation plane (the residual, the selection / keep planes, the latent /
 * index-key / page planes of the last kv source the node computed): so what a later hop reads of an earlier one travels WITH
 * the step, crossing after crossing, until the last hop that reads it -- whichever node computed it:
 *   - the residual (the boundary op's inputs), always;
 *   - the selections of the last index layer x < at, while a non-index compressing layer >= at reads x's (idx_of);
 *   - the candidate layer's keep words (cand < at), while an index layer >= at of cand's ratio reads them;
 *   - a kv source s's new entries (latent and / or index keys, ratio > 1 its pages), from the crossing after s's hop up to
 *     the one into the last node that holds a COPY of s and has not had them (a node whose layers read s and that does not
 *     own it; its copy store runs at its first receipt after s; a crossing into s's owner, or into a node that stored them
 *     already, carries them on without a store).
 * Refused: a crossing that would carry two sources' entries, or a source whose entries a hop between would overwrite (the
 * planes hold the LAST source a node computed); the DSpark taps outside the leader's tail; a leader hop between the others; a
 * first / last crossing other than W(h, t)'s X1 / X2 (the leader runs the two-node leader's program). */
struct Hop { int node = 0, lo = 0, hi = 0; };
struct ChainX {
    int j = 0, at = 0, from = 0, to = 0;   /* crossing j: hop j - 1 (node `from`) -> hop j (node `to`), into layer `at` */
    Crossing cx;                           /* what it carries; cx.ring 1 into the leader's tail, 0 into a follower stage */
    bool store_lat = false, store_idx = false;   /* the receiver stores cx.src's entries into its copy (its first receipt) */
};
inline int chain_crossings(const Geo& g, const std::vector<Hop>& hops, std::vector<ChainX>* out, std::string* err) {
    const int n = g.n_layer, k = (int)hops.size();
    out->clear();
    if (k < 3 || hops.front().node != 0 || hops.back().node != 0 || hops.front().lo != 0 || hops.back().hi != n) {
        *err = "a chain is the leader's head (from layer 0), follower ranges, the leader's tail (to the last layer " +
               std::to_string(n - 1) + ")";
        return -1;
    }
    std::vector<int> owner((size_t)n, -1), hop_of((size_t)n, -1);
    for (int j = 0; j < k; ++j) {
        const Hop& h = hops[(size_t)j];
        if (h.lo >= h.hi || (j > 0 && h.lo != hops[(size_t)j - 1].hi) || (j > 0 && h.node == hops[(size_t)j - 1].node) ||
            (j > 0 && j + 1 < k && h.node == 0)) {
            *err = "hop " + std::to_string(j) + " [" + std::to_string(h.lo) + ", " + std::to_string(h.hi) + ") of node " +
                   std::to_string(h.node) + " does not follow the hop before it (contiguous ranges, another node, the leader only first "
                   "and last)";
            return -1;
        }
        for (int l = h.lo; l < h.hi; ++l) {
            owner[(size_t)l] = h.node;
            hop_of[(size_t)l] = j;
        }
    }
    for (int tp : g.taps)
        if (tp >= 0 && tp < n && tp < hops.back().lo) {
            *err = "the DSpark drafter reads layer " + std::to_string(tp) + "'s input, which is not in the leader's tail [" +
                   std::to_string(hops.back().lo) + ", " + std::to_string(n) + ") (the drafter is the leader's)";
            return -1;
        }
    std::vector<ChainX> v((size_t)k - 1);
    for (int j = 1; j < k; ++j) {
        ChainX& c = v[(size_t)j - 1];
        c.j = j;
        c.at = hops[(size_t)j].lo;
        c.from = hops[(size_t)j - 1].node;
        c.to = hops[(size_t)j].node;
        c.cx = Crossing{};
        c.cx.ring = c.to == 0 ? 1 : 0;
        c.cx.at = c.at;
        c.cx.residual = true;
        int x = -1;
        for (int l = 0; l < c.at; ++l)
            if (g.is_idx[(size_t)l]) x = l;
        for (int l = c.at; l < n && x >= 0; ++l)
            if (g.ratio[(size_t)l] > 0 && !g.is_idx[(size_t)l] && g.idx_of[(size_t)l] == x) { c.cx.sel = x; break; }
        const int cd = g.cand;
        if (cd >= 0 && cd < c.at)
            for (int l = std::max(c.at, cd + 1); l < n; ++l)
                if (g.is_idx[(size_t)l] && g.ratio[(size_t)l] > 0 && g.ratio[(size_t)l] == g.ratio[(size_t)cd]) { c.cx.keep = cd; break; }
    }
    /* each source's entries, from its hop to the last copy-holder's first receipt */
    for (int s = 0; s < n; ++s) {
        if (!g.is_src[(size_t)s] || g.ratio[(size_t)s] <= 0) continue;
        std::vector<char> lat((size_t)RAD_PP_MAX_NODES_DS + 1, 0), idx((size_t)RAD_PP_MAX_NODES_DS + 1, 0);
        int far = -1;
        std::vector<std::pair<int, int>> recv;   /* (node, crossing j of its first receipt) */
        for (int l = s; l < n; ++l) {
            if (g.ratio[(size_t)l] <= 0 || g.src_of[(size_t)l] != s) continue;
            const int r = owner[(size_t)l];
            if (r == owner[(size_t)s] || r < 0 || r > RAD_PP_MAX_NODES_DS) continue;
            lat[(size_t)r] = 1;
            if (g.is_idx[(size_t)l]) idx[(size_t)r] = 1;
        }
        for (int r = 0; r <= RAD_PP_MAX_NODES_DS; ++r) {
            if (!lat[(size_t)r]) continue;
            int jr = -1;
            for (int j = hop_of[(size_t)s] + 1; j < k && jr < 0; ++j)
                if (hops[(size_t)j].node == r) jr = j;
            if (jr < 0) {
                *err = "node " + std::to_string(r) + " reads kv source " + std::to_string(s) + " but no hop of it follows the source's";
                return -1;
            }
            recv.emplace_back(r, jr);
            far = std::max(far, jr);
        }
        for (int j = hop_of[(size_t)s] + 1; j <= far; ++j) {
            Crossing& cx = v[(size_t)j - 1].cx;
            if (cx.src >= 0 && cx.src != s) {
                *err = "crossing " + std::to_string(j) + " (into layer " + std::to_string(v[(size_t)j - 1].at) + ") would carry kv sources " +
                       std::to_string(cx.src) + " and " + std::to_string(s) + "'s entries";
                return -1;
            }
            /* the sender's hop must not compute another source after s (its planes would hold that one) */
            const Hop& sh = hops[(size_t)j - 1];
            for (int l = std::max(sh.lo, s + 1); l < sh.hi; ++l)
                if (g.is_src[(size_t)l] && g.ratio[(size_t)l] > 0) {
                    *err = "kv source " + std::to_string(s) + "'s entries would cross into layer " + std::to_string(v[(size_t)j - 1].at) +
                           ", but node " + std::to_string(sh.node) + " computes kv source " + std::to_string(l) + " in [" +
                           std::to_string(sh.lo) + ", " + std::to_string(sh.hi) + ") first (its planes then hold " + std::to_string(l) + "'s)";
                    return -1;
                }
            cx.src = s;
            for (const auto& [r, jr] : recv)
                if (jr >= j) {
                    cx.latent = cx.latent || lat[(size_t)r];
                    cx.index = cx.index || idx[(size_t)r];
                }
        }
        for (const auto& [r, jr] : recv) {
            ChainX& c = v[(size_t)jr - 1];
            c.store_lat = lat[(size_t)r] != 0;
            c.store_idx = idx[(size_t)r] != 0;
        }
    }
    /* the leader's two crossings are W(h, t)'s X1 / X2 (it runs the two-node leader's program) */
    Crossing w[2];
    const int h = hops.front().hi, t = hops.back().lo;
    if (crossings(g, h, t, w, err) < 0) return -1;
    const auto same = [](const Crossing& a, const Crossing& b) {
        return a.residual == b.residual && a.sel == b.sel && a.keep == b.keep && a.src == b.src && a.latent == b.latent && a.index == b.index;
    };
    if (!same(v.front().cx, w[0]) || !same(v.back().cx, w[1])) {
        *err = "the chain's " + std::string(!same(v.front().cx, w[0]) ? "first crossing (into layer " + std::to_string(h) + ")"
                                                                       : "last crossing (into layer " + std::to_string(t) + ")") +
               " carries other parts than W(" + std::to_string(h) + "," + std::to_string(t) + ")'s " +
               (!same(v.front().cx, w[0]) ? "X1" : "X2") + " (the leader's tail would read what its head computed, or a source "
               "it does not copy)";
        return -1;
    }
    *out = std::move(v);
    return 0;
}

/* P3: a segment boundary s inside a follower stage's hop [lo, hi) whose crossing out is `out`: the save before s / restore from
 * s carry what [s, hi) reads of the layers below s (X1 of W(s, hi) without a source: this node holds its copies) and what `out`
 * ships that is there before s (its source's entries, selections, keep words) -- segment_crossing's rule with the chain's out. */
inline int chain_segment_crossing(const Geo& g, int lo, int s, int hi, const Crossing& out, Crossing* res, std::string* err) {
    if (s <= lo || s >= hi) {
        *err = "a segment boundary " + std::to_string(s) + " outside (" + std::to_string(lo) + ", " + std::to_string(hi) + ")";
        return -1;
    }
    Crossing at_s[2];
    if (crossings(g, s, hi, at_s, err) < 0) return -1;
    Crossing c = at_s[0];
    c.src = -1;
    c.latent = c.index = false;
    if (out.src >= 0 && out.src < s) {
        c.src = out.src;
        c.latent = out.latent;
        c.index = out.index;
    }
    for (const auto& [mine, theirs, what] : { std::tuple<int*, int, const char*>{ &c.sel, out.sel, "selections" },
                                              std::tuple<int*, int, const char*>{ &c.keep, out.keep, "keep words" } }) {
        if (theirs < 0 || theirs >= s) continue;
        if (*mine >= 0 && *mine != theirs) {
            *err = "segment boundary " + std::to_string(s) + " of [" + std::to_string(lo) + ", " + std::to_string(hi) +
                   ") would save the " + what + " of layers " + std::to_string(*mine) + " and " + std::to_string(theirs);
            return -1;
        }
        *mine = theirs;
    }
    *res = c;
    return 0;
}

/* P3: which source layers a stage binds (binds() over every crossing into it that STORES a copy) */
inline Binds chain_binds(const Geo& g, const Spec& s, const std::vector<ChainX>& into) {
    Binds b = binds(g, s, nullptr);
    for (const ChainX& c : into) {
        const int l = c.cx.src;
        if (l < 0 || (!c.store_lat && !c.store_idx)) continue;
        if (c.store_lat) b.comp[(size_t)l] = 1;
        if (c.store_idx) b.index[(size_t)l] = 1;
    }
    return b;
}

/* "layers 10..13 read layer 8's compressed latent; ..." -- one clause a (kind, from) pair, in first-seen order, with the
 * span of the held layers that read it. */
inline std::string describe(const std::vector<Dep>& deps) {
    struct Group {
        Need kind;
        int from;
        std::vector<int> ls;   /* the reading layers, ascending (deps come in layer order) */
    };
    std::vector<Group> gs;
    for (const Dep& d : deps) {
        size_t i = 0;
        while (i < gs.size() && !(gs[i].kind == d.kind && gs[i].from == d.from)) ++i;
        if (i == gs.size()) gs.push_back({ d.kind, d.from, {} });
        gs[i].ls.push_back(d.layer);
    }
    std::string out;
    for (const Group& g : gs) {
        std::string who;
        if (g.kind == Need::Tap) {
            who = "the drafter reads";
        } else if (g.ls.size() == 1) {
            who = "layer " + std::to_string(g.ls[0]) + " reads";
        } else if (g.ls.back() - g.ls.front() + 1 == (int)g.ls.size()) {
            who = "layers " + std::to_string(g.ls.front()) + ".." + std::to_string(g.ls.back()) + " read";
        } else {
            who = "layers ";
            for (size_t k = 0; k < g.ls.size(); ++k) who += (k ? ", " : "") + std::to_string(g.ls[k]);
            who += " read";
        }
        out += (out.empty() ? "" : "; ") + who + " layer " + std::to_string(g.from) + "'s " + need_name(g.kind);
    }
    return out;
}

}  // namespace ds41layers
}  // namespace arch
}  // namespace rad

#endif  // RAD_ARCH_DS41_LAYERS_H
