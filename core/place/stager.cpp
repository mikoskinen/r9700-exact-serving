/* stager.cpp -- see stager.h. */
#include "place/stager.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rad {

namespace {

/* The units `take` accepts, grouped by layer, in first-op order. Sets `*clash` to the first layer
 * whose span starts inside the one before it, or 0 when no spans interleave. */
template <class Take>
std::vector<StagedLayer> routed_layers(const Plan& plan, Take take, size_t* clash) {
    std::map<int32_t, StagedLayer> by_layer;
    for (size_t u = 0; u < plan.units.size(); ++u) {
        const MoveUnit& mu = plan.units[u];
        if (mu.layer < 0 || mu.first_use_op < 0 || mu.last_use_op < 0 || !take(mu)) continue;
        StagedLayer& L = by_layer[mu.layer];
        L.layer = mu.layer;
        L.units.push_back((int32_t)u);
        L.first_op = L.first_op < 0 ? mu.first_use_op : std::min(L.first_op, mu.first_use_op);
        L.last_op = std::max(L.last_op, mu.last_use_op);
    }
    std::vector<StagedLayer> out;
    for (auto& kv : by_layer) out.push_back(std::move(kv.second));
    std::sort(out.begin(), out.end(),
              [](const StagedLayer& a, const StagedLayer& b) { return a.first_op < b.first_op; });
    *clash = 0;
    for (size_t i = 1; i < out.size() && *clash == 0; ++i)
        if (out[i].first_op <= out[i - 1].last_op) *clash = i;
    return out;
}

}  /* namespace */

PrefillStager::~PrefillStager() {
    for (Place& p : place_) {
        if (p.done) rad_event_destroy(p.done);
        if (p.free) rad_event_destroy(p.free);
    }
    for (RadEvent& g : gate_)
        if (g) rad_event_destroy(g);
    if (moved_t_) rad_event_destroy(moved_t_);
    if (moved_c_) rad_event_destroy(moved_c_);
    if (phs_c_) rad_event_destroy(phs_c_);   /* lever PHS (tp8 loop D179) */
    for (LinePend& p : line_pend_) line_give(p);
    for (RadEvent e : line_free_) rad_event_destroy(e);
}

/* ---- the stager line (tp8 loop R106; stager.h) ---------------------------------------------------- */

RadEvent PrefillStager::line_ev() {
    if (!line_free_.empty()) {
        RadEvent e = line_free_.back();
        line_free_.pop_back();
        return e;
    }
    RadEvent e = nullptr;
    if (line_made_ >= kLineEvents || rad_event_create_local(&e) < 0 || !e) return nullptr;
    ++line_made_;
    return e;
}

void PrefillStager::line_mark(std::vector<RadEvent>& v, RadStream s) {
    LinePend* c = line_cur();
    if (!c) return;
    RadEvent e = line_ev();
    if (!e || rad_event_record(e, s) < 0) {
        if (e) line_free_.push_back(e);
        c->lost = true;
        v.push_back(nullptr);
        return;
    }
    v.push_back(e);
}

void PrefillStager::line_give(LinePend& p) {
    auto give = [&](RadEvent& e) {
        if (e) line_free_.push_back(e);
        e = nullptr;
    };
    give(p.p0);
    give(p.p1);
    for (RadEvent& e : p.cp) give(e);
    for (RadEvent& e : p.wt) give(e);
    p.cp.clear();
    p.wt.clear();
    p.wt_layer.clear();
}

/* The open pass's mover deltas (end_pass's early layers for the next pass included); its events stay pending. */
void PrefillStager::line_close() {
    LinePend* c = line_cur();
    line_open_ = false;
    if (!c) return;
    const MoverStats ms = mover_->stats();
    c->r.bytes = (int64_t)(ms.staged_bytes - c->b0);
    c->r.copies = (int64_t)(ms.stage_copies - c->c0);
    c->r.overflow = (int64_t)(ms.stage_overflow - c->o0);
    c->r.layers = (int64_t)(ms.stage_layers - c->l0);
    c->r.lists = (int32_t)(c->cp.size() / 2);
    c->r.waits = (int32_t)(c->wt.size() / 2);
}

std::string PrefillStager::line_text(int rank, const LineRec& r) {
    const double gib = (double)r.bytes / (double)(1ll << 30);
    char rate[96] = "untimed";
    char wait[160] = "untimed";
    char pass[48] = "untimed";
    if (r.timed) {
        std::snprintf(pass, sizeof pass, "%.1f ms", r.pass_ms);
        if (r.copy_ms > 0.0f)
            std::snprintf(rate, sizeof rate, "%.1f ms = %.1f GB/s, %.0f %% of the pass", r.copy_ms,
                          (double)r.bytes / ((double)r.copy_ms * 1e6),
                          r.pass_ms > 0.0f ? 100.0 * r.copy_ms / r.pass_ms : 0.0);
        else
            std::snprintf(rate, sizeof rate, "%.1f ms", r.copy_ms);
        std::snprintf(wait, sizeof wait, "%.1f ms at %d of %d layer starts (longest %.1f ms, layer %d)", r.wait_ms, r.waited,
                      r.waits, r.wait_max_ms, r.wait_max_layer);
    }
    char buf[640];
    std::snprintf(buf, sizeof buf,
                  "prefill stager line (RADIANCE_STAGE_LINE, tp8 loop R106): rank %d pass %lld, %lld rows: %lld routed layers "
                  "staged (%lld past the layer end), %.3f GiB in %lld copies (%d lists), %lld units read in place over the "
                  "link; card: pass %s, copy lists %s; the compute stream waited %s",
                  rank, (long long)r.pass, (long long)r.rows, (long long)r.layers, (long long)r.past_end, gib,
                  (long long)r.copies, r.lists, (long long)r.overflow, pass, rate, wait);
    std::string out = buf;
    /* tp8 loop R107 (lever SNY): the pass's collectives by link hold, when it issued any */
    if (r.holds + r.holds_free > 0) {
        char h[160];
        std::snprintf(h, sizeof h, "; collectives %d holding the link, %d without (fn4 stage_noyield, tp8 loop R107)", r.holds,
                      r.holds_free);
        out += h;
    }
    return out;
}

void PrefillStager::note_link_hold(bool held) {
    if (held) ++holds_; else ++holds_free_;
    if (LinePend* lc = line_cur()) {
        if (held) ++lc->r.holds; else ++lc->r.holds_free;
    }
}

/* Every pass at the front whose events have all completed: read, print, give the events back. Never waits. */
void PrefillStager::line_poll() {
    while (!line_pend_.empty() && !(line_open_ && line_pend_.size() == 1)) {
        LinePend& p = line_pend_.front();
        auto done = [](RadEvent e) { return !e || rad_event_query(e) == 1; };
        bool all = done(p.p0) && done(p.p1);
        for (RadEvent e : p.cp) all = all && done(e);
        for (RadEvent e : p.wt) all = all && done(e);
        if (!all) break;
        if (p.lost || !p.p0 || !p.p1) {
            ++line_drop_;
        } else {
            LineRec& r = p.r;
            bool ok = true;
            auto el = [&](RadEvent a, RadEvent b) {
                float ms = 0.0f;
                if (!a || !b || rad_event_elapsed_ms(a, b, &ms) != 0) {
                    ok = false;
                    return 0.0f;
                }
                return ms < 0.0f ? 0.0f : ms;
            };
            r.pass_ms = el(p.p0, p.p1);
            r.copy_ms = 0.0f;
            for (size_t i = 0; i + 1 < p.cp.size(); i += 2) r.copy_ms += el(p.cp[i], p.cp[i + 1]);
            r.wait_ms = r.wait_max_ms = 0.0f;
            r.waited = 0;
            r.wait_max_layer = -1;
            for (size_t i = 0; i + 1 < p.wt.size(); i += 2) {
                const float w = el(p.wt[i], p.wt[i + 1]);
                r.wait_ms += w;
                if (w > 0.05f) ++r.waited;
                if (w > r.wait_max_ms) {
                    r.wait_max_ms = w;
                    r.wait_max_layer = p.wt_layer[i / 2];
                }
            }
            r.timed = ok;
            RAD_INFO("%s", line_text(line_rank_, r).c_str());
            line_last_ = r;
            ++line_lines_;
        }
        line_give(p);
        line_pend_.pop_front();
    }
}

int PrefillStager::init(const Program& prog, const Plan& plan, Mover* mover, char* region,
                        char* low, int64_t bytes, int64_t min_rows) {
    layers_.clear();
    {   /* prefill15 lever PXS */
        const char* e = std::getenv("RADIANCE_STAGE_FIRST_NOW");
        pxs_ = e && !std::strcmp(e, "1");
        static bool said = false;
        if (pxs_ && !said) {
            said = true;
            std::fprintf(stderr, "radiance: lever PXS (RADIANCE_STAGE_FIRST_NOW=1, prefill15): a pass's first layer with pooled units is staged at "
                                 "the pass's first op, ungated and with the whole ring (the follower's last pass: its first cone layer under "
                                 "the X1 wait and the body)\n");
        }
    }
    if (!mover || !region || bytes <= 0) return RAD_OK;

    /* A routed layer is its expert units; its op span is their declared uses. The first op must
     * find the copies; after the last (once the block's last pass of rows issued it) nothing reads
     * them. A draft head's layer, numbered past the trunk's, is excluded (see stager.h). */
    const int32_t trunk = prog.drafter.kind != RAD_DRAFT_NONE && prog.meta.n_layers > 0
                              ? (int32_t)prog.meta.n_layers : INT32_MAX;
    size_t c = 0;
    layers_ = routed_layers(
        plan, [&](const MoveUnit& mu) { return mu.expert >= 0 && mu.layer < trunk; }, &c);
    /* Two layers' spans must not overlap: a layer's copies are given back at the next layer's
     * first op, which must be past every op that reads them. */
    if (c > 0) {
        RAD_WARN("prefill staging: routed layers %d and %d are read by interleaved ops (%d..%d "
                 "and %d..%d); staging is off", layers_[c - 1].layer, layers_[c].layer,
                 layers_[c - 1].first_op, layers_[c - 1].last_op, layers_[c].first_op,
                 layers_[c].last_op);
        layers_.clear();
        return RAD_OK;
    }
    if (layers_.empty()) return RAD_OK;

    /* Lever SA: each layer's units by expert (the histogram's index, heat.cpp's position rule: the later of two
     * units naming one expert), and the stamps. */
    {
        int32_t top = 0;
        for (const Layer& L : layers_) top = std::max(top, L.layer + 1);
        layer_ix_.assign((size_t)top, -1);
        by_expert_.assign(layers_.size(), {});
        for (size_t i = 0; i < layers_.size(); ++i) {
            layer_ix_[(size_t)layers_[i].layer] = (int32_t)i;
            for (int32_t u : layers_[i].units) {
                const int32_t e = plan.units[(size_t)u].expert;
                if (e < 0) continue;
                std::vector<int32_t>& row = by_expert_[i];
                if ((size_t)e >= row.size()) row.resize((size_t)e + 1, -1);
                row[(size_t)e] = u;
            }
        }
        stamp_.assign(plan.units.size(), -1);
        recent_.clear();
        sa_ = SahbStats{};
        short_next_ = short_ = false;
        pick_next_ = pick_ = 0;
        full_next_ = full_ = sp_stream_next_ = false;   /* lever SP */
        fpick_next_ = 0;
        sp_ = SpStats{};
        one_.assign(1, -1);
    }

    first_of_.assign(prog.ops.size(), -1);
    last_of_.assign(prog.ops.size(), -1);
    for (size_t i = 0; i < layers_.size(); ++i) {
        if ((size_t)layers_[i].first_op < first_of_.size()) first_of_[(size_t)layers_[i].first_op] = (int32_t)i;
        if ((size_t)layers_[i].last_op < last_of_.size()) last_of_[(size_t)layers_[i].last_op] = (int32_t)i;
    }

    mover_ = mover;
    region_ = region;
    low_ = low ? low : region;
    base_ = region;
    want_ = nullptr;
    rebase_ = false;
    stale_ = false;   /* tp8 loop D157 */
    seg_first_next_ = seg_first_ = INT32_MIN;
    ring_ = bytes / 2 / RAD_ALIGN_UNIT * RAD_ALIGN_UNIT * 2;
    head_ = 0;
    min_rows_ = min_rows;
    n_early_ = 0;
    ring_order_.clear();
    spare_.clear();
    for (int i = kPlaces - 1; i >= 0; --i) {
        Place& p = place_[i];
        if (rad_event_create_local(&p.done) < 0 || rad_event_create_local(&p.free) < 0) {
            layers_.clear();
            return RAD_E_DEVICE;
        }
        spare_.push_back(i);
    }
    for (int i = 0; i < kGates; ++i) {
        if (rad_event_create_local(&gate_[i]) < 0) {
            layers_.clear();
            return RAD_E_DEVICE;
        }
        gate_li_[i] = -1;
    }
    /* The move's two waits, only where the ring has a second place to move to (rebase). */
    if (low_ != region_ &&
        ((!moved_t_ && rad_event_create_local(&moved_t_) < 0) ||
         (!moved_c_ && rad_event_create_local(&moved_c_) < 0))) {
        layers_.clear();
        return RAD_E_DEVICE;
    }
    /* An empty list makes the backend open the card's DMA queue now, at bring-up, rather than in
     * the first long prompt's first step. */
    return rad_memcpy_list_async(nullptr, 0, 0, mover_->transfer_stream());
}

/* Arms only for a trunk pass whose level has a ring and with at least min_rows tokens (see
 * stager.h). Layers the previous pass staged early are kept if it arms with the ring where they
 * are, and withdrawn if not. */
bool PrefillStager::begin_pass(const RadBatch* b) {
    if (!b || b->draft_pass != 0) return false;
    staged_any_ = false;   /* prefill15 lever PXS */
    if (line_on()) {   /* R106: a pass end_pass never closed is closed here; then whatever has completed is printed */
        if (line_open_) line_close();
        line_poll();
    }
    /* lever FSA (tp8 loop D154): a split pass's segment arms below the size rule too -- the engine set its ring where no level
     * of the pass lends it (Engine::fol_arena_step: lever SA's place, the loan cut below it) */
    armed_ = want_ != nullptr && enabled() && (b->n_tok >= min_rows_ || cont_id_next_ > 0);
    staged_ = armed_;
    /* Lever SA: the step's set_short applies to this trunk pass; a pass of the stager's size reports what the last
     * recorded step's routing would stream in place (armed or not). */
    short_ = armed_ && short_next_;
    /* Lever SP: an armed full-plan pass takes stage_full_pick (0 = every pooled unit, today); a stage_short pass is
     * never a full one. */
    full_ = armed_ && full_next_ && !short_;
    pick_ = short_ ? pick_next_ : full_ ? fpick_next_ : 0;
    if (enabled() && b->n_tok >= min_rows_) expect_now();
    if (short_) ++sa_.short_steps;
    if (full_) {
        ++sp_.full_steps;
        sp_.full_rows += b->n_tok;
    }
    /* Lever SP: a full-plan pass stage_full_min left unarmed (no ring) that the size rule would have armed. */
    if (!armed_ && sp_stream_next_ && enabled() && b->n_tok >= min_rows_) {
        ++sp_.stream_steps;
        sp_.stream_rows += b->n_tok;
    }
    /* Lever FSA (tp8 loop D154): this pass's set_cont; never beside EKP's early layers */
    cont_id_ = armed_ && keep_early_ == 0 && n_early_ == 0 ? cont_id_next_ : 0;
    cont_more_ = cont_id_ > 0 && cont_more_next_;
    resume_ = false;
    if (cont_id_ > 0) ++fs_.segs;
    /* tp8 loop D157: a segment's first model layer (set_seg_first), and whether the ring moves: to another place, or in place
     * behind a pass that wrote it unarmed (note_written) */
    seg_first_ = cont_id_ > 0 ? seg_first_next_ : INT32_MIN;
    const bool move = want_ != base_ || (armed_ && stale_);
    if (held_id_ > 0) {
        if (!armed_) {
            /* a pass between a split pass's segments: the held places stay hidden (their units at their pool slots), the
             * copies still landing; nothing this pass issues reads them */
            ++fs_.unarmed_between;
            return false;
        }
        if (cont_id_ == held_id_ && !move) {
            /* the split pass's next segment: its held places are published at their copies again before its tables are
             * written; the walk goes on where the last segment left it (before_op) */
            int64_t layers = 0, units = 0, slab = 0;
            for (int32_t i : ring_order_) {
                Place& p = place_[i];
                if (p.retired || !p.hidden) continue;
                const int64_t n = mover_->republish_staged(p.staged, p.dst);
                p.hidden = false;
                ++layers;
                units += n;
                slab += (int64_t)p.staged.size() - n;
            }
            ++fs_.resumed;
            fs_.resumed_layers += layers;
            fs_.resumed_units += units;
            fs_.slab_took += slab;
            held_id_ = 0;
            resume_ = true;
        } else {
            withdraw_held(move ? &fs_.drop_rebase : &fs_.drop_other);
        }
    }
    if (!armed_) {
        /* Lever EKP (tp8 loop D148): mode 1 publishes the early layers home and keeps their copies; lever PHS's (tp8 loop D179) are
         * kept the same way in every mode */
        if ((keep_early_ >= 1 || phs_) && n_early_ > 0) {
            hide_early();
            ++es_.kept;
            if (phs_) ++ps_.kept;
        } else {
            if (n_early_ > 0) ++es_.drop_unarmed;
            withdraw_early();
        }
        return false;
    }
    if (move) {
        if (n_early_ > 0) ++es_.drop_rebase;
        if (n_early_ > 0 && phs_) ++ps_.drop_rebase;   /* lever PHS: a head that arms at another place (a BRL rung, the full plan) */
        if (want_ == base_) ++fs_.stale_moves;   /* tp8 loop D157: in place, behind a noted write */
        withdraw_early();
        rebase_ = true;
    } else if (n_early_ > 0) {
        /* Lever EKP: kept early layers are published at their copies again before this pass's tables are written, as
         * today's are still published when the next armed pass begins; its first op adopts or withdraws them. */
        for (int32_t i : ring_order_) {
            Place& p = place_[i];
            if (p.retired || !p.hidden) continue;
            mover_->republish_staged(p.staged, p.dst);
            p.hidden = false;
        }
    }
    first_op_ = true;
    if (!resume_) {   /* lever FSA: a continuing segment keeps the walk's position, its first layer and the pace gates */
        next_ = 0;
        first_li_ = -1;
        for (int32_t& g : gate_li_) g = -1;
    }
    /* lever PSK design 2: the routed layers before the pass's layer end (all of them unless set) */
    lim_ = (int32_t)layers_.size();
    if (layer_end_ != INT32_MAX) {
        lim_ = 0;
        while ((size_t)lim_ < layers_.size() && layers_[(size_t)lim_].layer < layer_end_) ++lim_;
        if (!resume_) skipped_ += (int64_t)layers_.size() - lim_;
    }
    if (line_on()) {   /* R106: this pass's record (stager.h); none past kLinePend open ones */
        if (line_pend_.size() >= kLinePend) {
            ++line_drop_;
        } else {
            line_pend_.emplace_back();
            LinePend& p = line_pend_.back();
            p.r.pass = ++line_pass_;
            p.r.rows = b->n_tok;
            p.r.past_end = (int64_t)layers_.size() - lim_;
            const MoverStats ms = mover_->stats();
            p.b0 = ms.staged_bytes;
            p.c0 = ms.stage_copies;
            p.o0 = ms.stage_overflow;
            p.l0 = ms.stage_layers;
            line_open_ = true;
        }
    }
    return true;
}

/* Withdraw the early layers' copies. Nothing has read them, so there is no `free` to record. */
void PrefillStager::withdraw_early() {
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (!p.retired) retire(p);
    }
    n_early_ = 0;
    phs_ = false;   /* lever PHS (tp8 loop D179) */
}

/* Lever EKP: the early layers' units published at their pool slots; the copies stay where they are. */
void PrefillStager::hide_early() {
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (p.retired || p.hidden) continue;
        mover_->unstage_units(p.staged);
        p.hidden = true;
    }
}

int64_t PrefillStager::need_before_end() const {
    if (!mover_) return 0;
    int64_t need = 0;
    for (const Layer& L : layers_) {
        if (L.layer >= layer_end_) continue;
        need += mover_->stage_need(L.units);
    }
    return need;
}

void PrefillStager::drop_early() {
    if (n_early_ <= 0) return;
    ++es_.drop_loan;
    if (phs_) ++ps_.drop_loan;   /* lever PHS (tp8 loop D179) */
    withdraw_early();
}

/* ---- lever PHS (tp8 loop D179, DECODE round 145; stager.h) ---------------------------------------------------------------- */
void PrefillStager::drop_early_wait(RadStream s) {
    if (n_early_ <= 0) return;
    if (s)
        for (int32_t i : ring_order_) {
            const Place& p = place_[i];
            if (!p.retired && p.done) (void)rad_event_wait(s, p.done);
        }
    if (phs_) ++ps_.drop_level;
    withdraw_early();
}

int PrefillStager::prestage_early(char* place, RadStream s, int pick, int32_t layer_end, int32_t* layers) {
    if (layers) *layers = 0;
    if (!place || !s || !enabled() || armed_ || n_early_ > 0 || kept_n_ > 0 || held_id_ > 0) return RAD_OK;
    for (int32_t i : ring_order_)
        if (!place_[i].retired) return RAD_OK;   /* between passes every place is retired; anything else: leave it */
    const RadStream t = mover_->transfer_stream();
    if (!phs_c_ && rad_event_create_local(&phs_c_) < 0) return RAD_E_DEVICE;
    /* The move (rebase's second wait): the first copy into `place` waits for the compute work queued so far, which may have used the
     * memory. No compute-side wait: the ring's old places are all retired (their readers waited on their copies), and the pass being
     * released runs below `place` (the engine's rule). */
    RAD_TRY(rad_event_record(phs_c_, s));
    RAD_TRY(rad_event_wait(t, phs_c_));
    while (!ring_order_.empty()) RAD_TRY(recycle_front());
    head_ = 0;
    base_ = place;
    rebase_ = false;
    stale_ = false;
    /* lever SA's pick for these copies (stage_layer reads short_ / full_ / pick_, a pass's own; restored after) */
    const bool short0 = short_, full0 = full_;
    const int pick0 = pick_;
    short_ = true;
    full_ = false;
    pick_ = pick > 0 ? pick : 0;
    int rc = RAD_OK;
    int32_t n = 0;
    for (int32_t k = 0; (size_t)k < layers_.size() && layers_[(size_t)k].layer < layer_end; ++k) {
        int got = kLater;
        rc = stage_layer(k, /*now=*/k == 0, nullptr, &got);   /* the first layer as a pass's first op stages it: up to its need */
        if (rc < 0 || got == kLater) break;
        n = k + 1;
    }
    short_ = short0;
    full_ = full0;
    pick_ = pick0;
    n_early_ = n;
    if (rc < 0) {
        withdraw_early();
        return rc;
    }
    if (early_bytes() <= 0) {   /* nothing pooled in reach, or no room: no early layers */
        withdraw_early();
        ++ps_.none;
        return RAD_OK;
    }
    hide_early();   /* published home: nothing a pass before the head issues reads the copies */
    phs_ = true;
    ++ps_.made;
    ps_.layers += n;
    ps_.bytes += early_bytes();
    if (layers) *layers = n;
    return RAD_OK;
}

std::string PrefillStager::phs_text(int rank) const {
    const PhsStats& e = ps_;
    char buf[768];
    std::snprintf(buf, sizeof buf,
                  "lever PHS (tp8 loop D179; fn4 stage_noyield + 512): rank %d -- a held newcomer's head pre-staged %lld times "
                  "(%lld layers, %.2f GiB; %lld tries found nothing to stage); adopted by an armed pass %lld times (%lld layers); kept "
                  "across an unarmed pass %lld times, across an armed pass past them %lld times; withdrawn by an armed pass not at the "
                  "first routed layer %lld, by a ring move (a head at another place) %lld, before a loan growth %lld, for a pass's "
                  "level %lld",
                  rank, (long long)e.made, (long long)e.layers, (double)e.bytes / (1024.0 * 1024.0 * 1024.0), (long long)e.none,
                  (long long)e.adopted, (long long)e.adopted_layers, (long long)e.kept, (long long)e.kept_armed,
                  (long long)e.drop_armed, (long long)e.drop_rebase, (long long)e.drop_loan, (long long)e.drop_level);
    return buf;
}

/* Lever FSA: the held places leave the ring. Nothing read them (no `free` to record); their copies may still be landing, so
 * a writer of the region is ordered behind them by its caller (drop_held). */
void PrefillStager::withdraw_held(int64_t* counter) {
    if (held_id_ <= 0) return;
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (!p.retired) retire(p);
    }
    held_id_ = 0;
    if (counter) ++*counter;
}

void PrefillStager::drop_held(RadStream s, bool loan) {
    if (held_id_ <= 0) return;
    if (s)
        for (int32_t i : ring_order_) {
            const Place& p = place_[i];
            if (!p.retired && p.done) (void)rad_event_wait(s, p.done);
        }
    withdraw_held(loan ? &fs_.drop_loan : &fs_.drop_level);
}

std::string PrefillStager::fsa_text(int rank) const {
    const FsaStats& f = fs_;
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "prefill staging across segments (lever FSA, tp8 loop D154; fn4 stage_noyield + 8): rank %d -- %lld split-pass "
                  "segments armed; %lld segment ends held the layers staged ahead (%lld layers, %lld units), %lld passes ran "
                  "between them; %lld continuations published them again (%lld layers, %lld units at their copies, %lld the slab "
                  "took meanwhile); withdrawn by another armed pass %lld, a ring move %lld, a pass's level %lld, a loan %lld; "
                  "passed unread %lld; ring moved in place behind a pass that wrote it unarmed %lld; segments whose walk started at "
                  "their first layer, not their first op's %lld (tp8 loop D157)",
                  rank, (long long)f.segs, (long long)f.holds, (long long)f.held_layers, (long long)f.held_units,
                  (long long)f.unarmed_between, (long long)f.resumed, (long long)f.resumed_layers, (long long)f.resumed_units,
                  (long long)f.slab_took, (long long)f.drop_other, (long long)f.drop_rebase, (long long)f.drop_level,
                  (long long)f.drop_loan, (long long)f.passed, (long long)f.stale_moves, (long long)f.seg_starts);
    return buf;
}

int64_t PrefillStager::early_bytes() const {
    int64_t b = 0;
    for (int32_t i : ring_order_) {
        const Place& p = place_[i];
        if (p.retired) continue;
        for (int32_t u : p.staged) b += mover_->unit_bytes_of(u);
    }
    return b;
}

std::string PrefillStager::early_text(int rank) const {
    const EarlyStats& e = es_;
    char buf[768];
    std::snprintf(buf, sizeof buf,
                  "prefill staging, early layers (lever EKP, tp8 loop D148; RADIANCE_STAGE_KEEP_EARLY=%d): rank %d -- a pass's end "
                  "staged the next prompt pass's first layers %lld times (%lld layers, %.2f GiB); adopted by the next armed pass "
                  "%lld times (%lld layers); kept across an unarmed pass %lld times, across an armed pass past them %lld times; "
                  "withdrawn by an unarmed pass %lld, by an armed pass not at the first routed layer %lld, by a ring move %lld, "
                  "before a loan of the region %lld",
                  keep_early_, rank, (long long)e.made, (long long)e.made_layers,
                  (double)e.made_bytes / (1024.0 * 1024.0 * 1024.0), (long long)e.adopted, (long long)e.adopted_layers,
                  (long long)e.kept, (long long)e.kept_armed, (long long)e.drop_unarmed, (long long)e.drop_armed,
                  (long long)e.drop_rebase, (long long)e.drop_loan);
    return buf;
}

/* The host half of giving a place back: its units are published at their pool slots again, for
 * the next residency sync. The device half is `free`, which the copy that laps the place waits
 * on. */
void PrefillStager::retire(Place& p) {
    if (!p.hidden) mover_->unstage_units(p.staged);   /* lever EKP: a hidden place's units are home already */
    p.staged.clear();
    p.dst.clear();
    p.hidden = false;
    p.retired = true;
}

/* The oldest place leaves the ring; the mover's stream waits on its last reader, so later copies
 * into it are ordered behind that read. */
int PrefillStager::recycle_front() {
    const int32_t i = ring_order_.front();
    Place& p = place_[i];
    if (p.free_rec) RAD_TRY(rad_event_wait(mover_->transfer_stream(), p.free));
    p.li = -1;
    p.free_rec = p.read = p.retired = p.hidden = false;
    ring_order_.pop_front();
    spare_.push_back(i);
    return RAD_OK;
}

/* Moves the ring (see stager.h) at the first op of a pass whose ring is not where the last armed
 * pass left it. Nothing in it is published any more (begin_pass withdrew it), so it starts over,
 * empty, at its new place. Either place is the other level's buffers, hence two waits: the compute
 * stream does not reach the new step before the copies still going into the old place land, and
 * the first copy into the new place waits for the compute work already queued, which used it. */
int PrefillStager::rebase(RadStream s) {
    rebase_ = false;
    const RadStream t = mover_->transfer_stream();
    RAD_TRY(rad_event_record(moved_t_, t));
    RAD_TRY(rad_event_wait(s, moved_t_));
    RAD_TRY(rad_event_record(moved_c_, s));
    RAD_TRY(rad_event_wait(t, moved_c_));
    while (!ring_order_.empty()) RAD_TRY(recycle_front());
    head_ = 0;
    base_ = want_;
    stale_ = false;   /* tp8 loop D157: the move ordered the place behind every write queued before it */
    return RAD_OK;
}

/* A place of `want` bytes at the head of the ring or, with `partial`, all the room the head can
 * reach when `want` does not fit. The head may only overwrite retired places: it stays within one
 * ring of the oldest place still published. *out is -1 when nothing fits. */
int PrefillStager::take(int64_t want, bool partial, int32_t* out) {
    *out = -1;
    int64_t limit = head_ + ring_;
    for (int32_t i : ring_order_)
        if (!place_[i].retired) { limit = place_[i].beg + ring_; break; }
    int64_t len = std::min(want, limit - head_);
    if (len < want && !partial) return RAD_OK;
    if (len < RAD_ALIGN_UNIT) return RAD_OK;
    const int64_t end = head_ + len;
    /* Every place the new one laps leaves the ring first; then, if the table is full, the oldest
     * retired ones (their waits are on reads long finished). */
    while (!ring_order_.empty() && place_[ring_order_.front()].beg + ring_ < end)
        RAD_TRY(recycle_front());
    while (spare_.empty() && !ring_order_.empty() && place_[ring_order_.front()].retired)
        RAD_TRY(recycle_front());
    if (spare_.empty()) return RAD_OK;
    const int32_t i = spare_.back();
    spare_.pop_back();
    Place& p = place_[i];
    p.beg = head_;
    p.end = end;
    *out = i;
    return RAD_OK;
}

/* Stage one layer into the ring, behind `gate` when not null. The layer the run reaches next
 * (`now`) takes whatever room there is up to its need; any other goes only whole and within half
 * the ring, so the next layer always has at least half the ring. *got is kStaged, kNone when
 * nothing of the layer is pooled, or kLater when the ring has no room yet. */
int PrefillStager::stage_layer(int32_t li, bool now, RadEvent gate, int* got) {
    *got = kLater;
    const Layer& L = layers_[(size_t)li];
    /* Lever SA: a stage_short pass under stage_pick K copies only the units one of the last K recorded steps routed;
     * every other unit keeps its pool address (read in place). Lever SP: so does a full-plan pass under stage_full_pick
     * K (pick_ is set only for one of the two, begin_pass). */
    const std::vector<int32_t>* units = &L.units;
    int64_t dropped = 0, kept = 0;
    if ((short_ || full_) && pick_ > 0) {
        pick_buf_.clear();
        for (int32_t u : L.units) {
            one_[0] = u;
            const bool pooled = mover_->stage_need(one_) > 0;
            if (picked(u, pick_)) {
                pick_buf_.push_back(u);
                kept += pooled;
            } else {
                dropped += pooled;
            }
        }
        units = &pick_buf_;
    }
    int64_t unit = 0;
    const int64_t need = mover_->stage_need(*units, &unit);
    if (need <= 0) {
        if (short_) { sa_.pick_dropped += dropped; sa_.pick_kept += kept; }
        else if (full_) { sp_.full_pick_dropped += dropped; sp_.full_pick_kept += kept; }
        *got = kNone;
        return RAD_OK;
    }
    if (!now && need > ring_ / 2) return RAD_OK;
    /* A place that wraps past the region's end is two stretches, and the first may end with less
     * room than a unit, so it asks for one unit extra. */
    const int64_t want = head_ % ring_ + need > ring_ ? need + unit : need;
    int32_t i = -1;
    RAD_TRY(take(want, now, &i));
    if (i < 0) return RAD_OK;
    Place& p = place_[i];
    p.li = li;
    if (gate) RAD_TRY(rad_event_wait(mover_->transfer_stream(), gate));
    /* A wrapping place continues at the region's start. */
    const int64_t off = p.beg % ring_, len = p.end - p.beg;
    Mover::StageSpan sp[2] = { { base_ + off, std::min(len, ring_ - off) },
                               { base_, len - std::min(len, ring_ - off) } };
    /* R106: the list's own card time on the mover's stream (after the gate and lap waits above) */
    LinePend* const lc = line_cur();
    if (lc) line_mark(lc->cp, mover_->transfer_stream());
    p.hidden = false;
    RAD_TRY(mover_->stage_units(*units, sp, sp[1].cap > 0 ? 2 : 1, nullptr, p.done, &p.staged, &p.dst));
    if (lc) line_mark(lc->cp, mover_->transfer_stream());
    if (short_) { sa_.pick_dropped += dropped; sa_.pick_kept += kept; }
    else if (full_) { sp_.full_pick_dropped += dropped; sp_.full_pick_kept += kept; }
    if (p.staged.empty()) {
        p.li = -1;
        spare_.push_back(i);
        *got = kNone;
        return RAD_OK;
    }
    if (short_) {
        ++sa_.short_layers;
        sa_.short_units += (int64_t)p.staged.size();
        for (int32_t u : p.staged) sa_.short_bytes += mover_->unit_bytes_of(u);
    }
    if (full_) {   /* lever SP: the full plan's copies, every pick (an end_pass's early layers included) */
        ++sp_.full_layers;
        sp_.full_units += (int64_t)p.staged.size();
        for (int32_t u : p.staged) sp_.full_bytes += mover_->unit_bytes_of(u);
    }
    head_ = p.end;
    ring_order_.push_back(i);
    *got = kStaged;
    return RAD_OK;
}

/* Stage the layers after `cur` as far as the pace and the ring allow. A layer with nothing pooled
 * is skipped; one without room yet, or whose pace layer the run has not reached, stops the walk
 * until a later op. */
int PrefillStager::stage_ahead(int32_t cur, bool* resync) {
    while (next_ < lim_) {
        const int32_t g = next_ - kLead;
        RadEvent gate = nullptr;
        /* prefill15 lever PXS: the pass's first layer with something to stage goes at once, ungated, with the whole ring */
        const bool first_now = pxs_ && !staged_any_;
        if (first_now) {
            int got = kLater;
            RAD_TRY(stage_layer(next_, true, nullptr, &got));
            if (got == kLater) break;
            if (got == kStaged) staged_any_ = true;
            *resync = *resync || got == kStaged;
            ++next_;
            continue;
        }
        if (g >= first_li_) {
            /* tp8 loop D157: a walk with no first layer (first_li_ -1) reached g = -1: no gate of it was recorded, and
             * gate_li_[-1] was read past the array's start; the same stop without the read */
            if (g < 0 || gate_li_[g % kGates] != g) break;
            gate = gate_[g % kGates];
        }
        int got = kLater;
        RAD_TRY(stage_layer(next_, next_ <= cur + 1, gate, &got));
        if (got == kLater) break;
        *resync = *resync || got == kStaged;
        ++next_;
    }
    return RAD_OK;
}

int PrefillStager::before_op(rad_op h, RadStream s, bool* resync) {
    *resync = false;

    /* At the pass's first op of any kind, stage its first routed layer and the ones after it as
     * far as the pace and ring allow. Layers the previous pass staged early are adopted here. */
    if (first_op_) {
        first_op_ = false;
        if (LinePend* lc = line_cur(); lc && !lc->p0) {   /* R106: the pass's card time starts here */
            std::vector<RadEvent> one;
            line_mark(one, s);
            lc->p0 = one.empty() ? nullptr : one[0];
        }
        if (rebase_) RAD_TRY(rebase(s));
        auto it = std::lower_bound(layers_.begin(), layers_.end(), (int32_t)h,
                                   [](const Layer& L, int32_t op) { return L.first_op < op; });
        if (seg_first_ != INT32_MIN) {
            /* tp8 loop D157: a set_cont segment's walk starts at its own first routed layer (set_seg_first), whatever op it
             * issues first -- the follower's later segments begin with an op past their layers' (START 65: 0 layers staged) */
            const auto is = std::find_if(layers_.begin(), layers_.end(), [&](const Layer& L) { return L.layer >= seg_first_; });
            if (is != it) ++fs_.seg_starts;
            it = is;
        }
        if (resume_) {
            /* Lever FSA: a continuing segment -- the walk goes on from where the last one left it (at least this segment's
             * first routed layer); a republished place of a layer before that one will not be read: it leaves now. */
            resume_ = false;
            const int32_t at = it != layers_.end() ? (int32_t)(it - layers_.begin()) : lim_;
            for (int32_t i : ring_order_) {
                Place& p = place_[i];
                if (!p.retired && p.li < at && !p.read) {
                    retire(p);
                    ++fs_.passed;
                    *resync = true;
                }
            }
            next_ = std::max(next_, at);
            RAD_TRY(stage_ahead(at - 1, resync));
        } else if (it != layers_.end()) {
            next_ = (int32_t)(it - layers_.begin());
            first_li_ = next_;
            int32_t adopt_n = 0;
            if (n_early_ > 0 && next_ != 0) {
                /* lever PHS (tp8 loop D179): pre-staged early layers take mode 2's rule in every mode */
                if ((keep_early_ == 2 || phs_) && next_ >= n_early_) {
                    /* lever EKP mode 2: a pass past the early layers keeps them, published home, for the pass after it */
                    hide_early();
                    kept_n_ = n_early_;
                    ++es_.kept_armed;
                    if (phs_) ++ps_.kept_armed;
                } else {
                    ++es_.drop_armed;   /* lever EKP's counters */
                    if (phs_) ++ps_.drop_armed;
                    withdraw_early();
                }
                *resync = true;
            } else if (n_early_ > 0) {
                adopt_n = n_early_;
                ++es_.adopted;
                es_.adopted_layers += n_early_;
                if (phs_) {   /* lever PHS: the head (or another armed pass from the first routed layer) adopts them */
                    ++ps_.adopted;
                    ps_.adopted_layers += n_early_;
                    phs_ = false;
                }
                staged_any_ = true;   /* prefill15 lever PXS: the adopted layers are this pass's first staged ones */
            }
            next_ = std::max(next_, adopt_n);
            n_early_ = 0;
            RAD_TRY(stage_ahead(first_li_ - 1, resync));
        }
    }

    if ((size_t)h >= first_of_.size()) return RAD_OK;
    const int32_t li = first_of_[(size_t)h];
    if (li < 0) return RAD_OK;
    /* The run's arrival at this layer paces the copies kLead layers on. */
    RAD_TRY(rad_event_record(gate_[li % kGates], s));
    gate_li_[li % kGates] = li;
    /* This layer's copies were published when issued; this one wait orders its ops behind them. */
    LinePend* const lc = line_cur();   /* R106: the wait's card time, where the layer has copies */
    bool waits = false;
    if (lc)
        for (int32_t i : ring_order_)
            waits = waits || (!place_[i].retired && place_[i].li == li);
    if (lc && waits) {
        line_mark(lc->wt, s);
        lc->wt_layer.push_back(layers_[(size_t)li].layer);
    }
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (!p.retired && p.li == li) RAD_TRY(rad_event_wait(s, p.done));
    }
    if (lc && waits) line_mark(lc->wt, s);
    /* Earlier layers are done: every pass of rows issued their last op and recorded `free`, and
     * layers do not interleave. They are retired here, not at their last op, which may repeat for
     * another pass of rows. */
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (!p.retired && p.li < li && p.read) retire(p);
    }
    /* Stage further ahead into the freed room. */
    if (next_ <= li) next_ = li + 1;
    const bool was = *resync;
    RAD_TRY(stage_ahead(li, resync));
    *resync = *resync || was;
    return RAD_OK;
}

/* A layer's last op: record `free` behind it so a lapping copy can start as early as possible.
 * The op may repeat for another pass of rows, moving `free` again, which is why the copies are
 * retired only when the next layer starts. */
int PrefillStager::after_op(rad_op h, RadStream s) {
    if ((size_t)h >= last_of_.size()) return RAD_OK;
    const int32_t li = last_of_[(size_t)h];
    if (li < 0) return RAD_OK;
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (p.retired || p.li != li) continue;
        RAD_TRY(rad_event_record(p.free, s));
        p.free_rec = true;
        p.read = true;
    }
    return RAD_OK;
}

/* Retire everything this pass staged. Then, when the next step continues a prompt, stage its
 * trunk pass's first layers, layer k paced on this pass's layer n - kLead + k, as if the two
 * passes were one. */
int PrefillStager::end_pass(RadStream s) {
    if (!armed_) return RAD_OK;
    armed_ = false;
    if (LinePend* lc = line_cur(); lc && !lc->p1) {   /* R106: the pass's card time ends here */
        std::vector<RadEvent> one;
        line_mark(one, s);
        lc->p1 = one.empty() ? nullptr : one[0];
    }
    const int rc = end_pass_body(s);
    if (line_on()) line_close();
    return rc;
}

int PrefillStager::end_pass_body(RadStream s) {
    int rc = RAD_OK;
    if (cont_more_) {
        /* Lever FSA (tp8 loop D154): a segment with segments after it -- the layers it read leave behind its last op, as
         * below; the places of the layers it staged ahead are HELD: their units published at their pool slots (EKP's hide),
         * the copies kept, for the split pass's next segment (begin_pass). */
        cont_more_ = false;
        int64_t layers = 0, units = 0;
        for (int32_t i : ring_order_) {
            Place& p = place_[i];
            if (p.retired) continue;
            if (!p.read) {
                if (!p.hidden) {
                    mover_->unstage_units(p.staged);
                    p.hidden = true;
                }
                ++layers;
                units += (int64_t)p.staged.size();
                continue;
            }
            const int r = rad_event_record(p.free, s);
            if (r < 0 && rc >= 0) rc = r;
            p.free_rec = r >= 0 || p.free_rec;
            retire(p);
        }
        if (layers > 0) {
            held_id_ = cont_id_;
            ++fs_.holds;
            fs_.held_layers += layers;
            fs_.held_units += units;
        }
        return rc;
    }
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (p.retired || p.hidden) continue;   /* lever EKP mode 2: kept early layers stay */
        const int r = rad_event_record(p.free, s);
        if (r < 0 && rc >= 0) rc = r;
        p.free_rec = r >= 0 || p.free_rec;
        retire(p);
    }
    if (rc < 0) return rc;
    if (kept_n_ > 0) {   /* lever EKP mode 2: the kept layers are the next pass's first ones; none staged again */
        n_early_ = kept_n_;
        kept_n_ = 0;
        return RAD_OK;
    }
    if (!next_prefill_) return rc;
    const int32_t n = lim_;   /* the pass's last routed layers pace the next pass's first (lever PSK: its layer end) */
    for (int32_t k = 0; k < kLead && k < n; ++k) {
        const int32_t g = n - kLead + k;
        if (g < first_li_ || gate_li_[g % kGates] != g) break;
        int got = kLater;
        RAD_TRY(stage_layer(k, /*now=*/false, gate_[g % kGates], &got));
        if (got == kLater) break;
        n_early_ = k + 1;
    }
    if (n_early_ > 0) {   /* lever EKP's counters */
        ++es_.made;
        es_.made_layers += n_early_;
        es_.made_bytes += early_bytes();
    }
    return RAD_OK;
}

/* ---- lever SA: the recent routing ---------------------------------------------------------------- */
void PrefillStager::note_routed(int32_t layer, const int32_t* counts, int32_t n_expert, int32_t step, bool push, int hit_k) {
    if (!counts || layer < 0 || (size_t)layer >= layer_ix_.size() || step < 0) return;
    const int32_t li = layer_ix_[(size_t)layer];
    if (li < 0) return;
    if (push && (recent_.empty() || step > recent_.back())) {
        recent_.push_back(step);
        while ((int)recent_.size() > kRecent) recent_.pop_front();
        ++sa_.big_steps;
    }
    const std::vector<int32_t>& row = by_expert_[(size_t)li];
    const int32_t n = std::min<int32_t>(n_expert, (int32_t)row.size());
    for (int32_t e = 0; e < n; ++e)
        if (counts[e] > 0 && row[(size_t)e] >= 0) {
            const int32_t u = row[(size_t)e];
            if (hit_k > 0 && !push) {   /* lever FSK (D181, log only): a routed pooled unit of the body in flight, in its pick or not */
                one_.assign(1, u);
                if (mover_->stage_need(one_) > 0) {
                    ++fk_.routed;
                    if (picked(u, hit_k)) ++fk_.hit;
                }
            }
            int32_t& st = stamp_[(size_t)u];
            st = std::max(st, step);
        }
}

/* A unit's stamp is the last recorded step that routed it, so it was routed by one of the last k such steps exactly
 * when its stamp is at least the k-th newest. */
bool PrefillStager::picked(int32_t u, int k) const {
    if (u < 0 || (size_t)u >= stamp_.size() || k <= 0 || recent_.empty()) return false;
    const int32_t st = stamp_[(size_t)u];
    if (st < 0) return false;
    const size_t n = recent_.size();
    const int32_t bar = recent_[n - std::min<size_t>(n, (size_t)k)];
    return st >= bar;
}

/* What the last recorded step's routing would stream in place in this pass: the pooled units it routed. */
void PrefillStager::expect_now() {
    if (recent_.empty()) return;
    int64_t nu = 0, nb = 0;
    for (const Layer& L : layers_)
        for (int32_t u : L.units) {
            if (!picked(u, 1)) continue;
            one_[0] = u;
            const int64_t need = mover_->stage_need(one_);
            if (need <= 0) continue;
            ++nu;
            nb += mover_->unit_bytes_of(u);
        }
    sa_.expect_units = nu;
    sa_.expect_bytes = nb;
    sa_.expect_sum_units += nu;
    ++sa_.expect_n;
}

/* ================================================================== the file stager */
FileStager::~FileStager() {
    for (int b = 0; b < 2; ++b) {
        if (done_[b]) rad_event_destroy(done_[b]);
        if (free_[b]) rad_event_destroy(free_[b]);
    }
    if (scratch_) rad_dev_free(scratch_, RAD_MEM_HOST_PINNED);
}

int FileStager::init(const Program& prog, const Plan& plan, Mover* mover,
                     RouteCounts routes, void* routes_ud) {
    layers_.clear();
    if (!mover) return RAD_OK;

    /* Routing-aware reads. The source may still decline per layer (a layer that has not
     * reported yet is read whole). */
    routes_ = routes;
    routes_ud_ = routes_ud;
    scratch_ = nullptr;
    scratch_n_ = 0;
    if (routes_ && prog.meta.n_expert > 0) {
        scratch_n_ = prog.meta.n_expert;
        scratch_ = (int32_t*)rad_dev_alloc((size_t)scratch_n_ * sizeof(int32_t),
                                           RAD_MEM_HOST_PINNED);
        if (!scratch_) { scratch_n_ = 0; routes_ = nullptr; }
    }
    /* A pass's rows each route n_expert_used of the model's n_expert experts, so a pass of
     * kWholeRows * n_expert / n_expert_used rows routes kWholeRows to an expert on average, on
     * every rank: an expert-parallel rank holds fewer experts and gets their share of the rows. */
    whole_rows_ = routes_ && prog.meta.n_expert_used > 0
                      ? (kWholeRows * prog.meta.n_expert + prog.meta.n_expert_used - 1) /
                            prog.meta.n_expert_used
                      : 0;
    whole_ = false;

    /* The plan's file-tier units, and under a dynamic plan every movable routed unit of a class
     * that has some: a deposit can relabel those to the file tier (see stager.h, "which units").
     * A unit declared and never read has no op span and is left out. */
    auto on_file = [](const MoveUnit& mu) {
        return mu.tier == Tier::SSD && mu.access == RAD_ACCESS_CONDITIONAL;
    };
    std::vector<uint8_t> file_class(plan.classes.size(), 0);
    for (const MoveUnit& mu : plan.units)
        if (on_file(mu) && mu.slab_class >= 0 && (size_t)mu.slab_class < file_class.size())
            file_class[(size_t)mu.slab_class] = 1;
    auto may_be = [&](const MoveUnit& mu) {
        return on_file(mu) ||
               (plan.dynamic && mu.access == RAD_ACCESS_CONDITIONAL && mu.movable &&
                mu.expert >= 0 && mu.slab_class >= 0 && (size_t)mu.slab_class < file_class.size() &&
                file_class[(size_t)mu.slab_class]);
    };
    size_t c = 0;
    layers_ = routed_layers(plan, may_be, &c);
    bool wide = !layers_.empty();
    if (c > 0) {
        wide = false;
        layers_ = routed_layers(plan, on_file, &c);
    }
    if (layers_.empty()) return RAD_OK;
    /* A layer's copies stay published until the next one starts, so interleaved layers would need
     * a third buffer for the read-ahead; with no fallback address, such a plan is refused. */
    if (c > 0) {
        RAD_ERR("file stager: routed layers %d and %d are read by interleaved ops (%d..%d and "
                "%d..%d), and a routed layer read from the container is published one layer at a "
                "time", layers_[c - 1].layer, layers_[c].layer, layers_[c - 1].first_op,
                layers_[c - 1].last_op, layers_[c].first_op, layers_[c].last_op);
        layers_.clear();
        return RAD_E_UNSUPPORTED;
    }

    buf_[0] = mover->file_buffer(0);
    buf_[1] = mover->file_buffer(1);
    cap_ = mover->file_buffer_bytes();
    if (!buf_[0] || !buf_[1] || cap_ < plan.file_layer_max) {
        RAD_ERR("file stager: the plan reads %zu routed layers from the container and the mover "
                "holds no buffers for them", layers_.size());
        layers_.clear();
        return RAD_E_STATE;
    }
    first_of_.assign(prog.ops.size(), -1);
    for (size_t i = 0; i < layers_.size(); ++i)
        if ((size_t)layers_[i].first_op < first_of_.size())
            first_of_[(size_t)layers_[i].first_op] = (int32_t)i;
    mover_ = mover;
    if (wide) {
        std::vector<int32_t> more;
        for (const Layer& L : layers_)
            for (int32_t u : L.units)
                if (!on_file(plan.units[(size_t)u])) more.push_back(u);
        mover_->cover_file_units(more);
    }
    for (int b = 0; b < 2; ++b)
        if (rad_event_create_local(&done_[b]) < 0 || rad_event_create_local(&free_[b]) < 0) {
            layers_.clear();
            return RAD_E_DEVICE;
        }
    return RAD_OK;
}

/* Arms for every pass: a file-tier unit has no other address, so an unarmed pass would reach its
 * first routed layer with null expert pointers. */
bool FileStager::begin_pass(const RadBatch* b) {
    armed_ = enabled() && b;
    if (!armed_) return false;
    holds_[0] = holds_[1] = -1;
    cur_ = -1;
    first_op_ = true;
    pass_kind_ = b->draft_pass;
    last_issued_ = -1;
    whole_ = whole_rows_ > 0 && b->n_tok >= whole_rows_;
    return true;
}

bool FileStager::will_issue(int32_t li) const {
    const auto it = pass_last_.find(pass_kind_);
    return it == pass_last_.end() || layers_[(size_t)li].first_op <= it->second;
}

bool FileStager::counted(int32_t li) const {
    if (!routes_ || whole_) return false;
    int64_t n = 0;
    const int32_t* dev = routes_(routes_ud_, layers_[(size_t)li].layer, &n);
    return dev && n > 0 && n <= scratch_n_;
}

/* Called only at the layer's trigger or a repeat of it, so the router of the rows about to run
 * has been issued on `s` ahead of the copy. The drain costs far less than the read it decides. */
int FileStager::counts(int32_t li, RadStream s, const int32_t** ecnt, int32_t* n_expert) {
    *ecnt = nullptr;
    *n_expert = 0;
    if (!routes_) return RAD_OK;
    int64_t n = 0;
    const int32_t* dev = routes_(routes_ud_, layers_[(size_t)li].layer, &n);
    if (!dev || n <= 0 || n > scratch_n_) return RAD_OK;
    RAD_TRY(rad_memcpy_async(scratch_, dev, (size_t)n * sizeof(int32_t), s));
    RAD_TRY(rad_stream_sync(s));
    *ecnt = scratch_;
    *n_expert = (int32_t)n;
    return RAD_OK;
}

/* Read layer `li` into its buffer: with this pass's counts when the source has them (only at the
 * layer's trigger), whole otherwise. A layer with nothing on the file tier now is not held. */
int FileStager::start(int32_t li, RadStream s, bool* resync) {
    const int b = li & 1;
    if (holds_[b] >= 0) return RAD_E_STATE;     /* released before the next read, by construction */
    const Layer& L = layers_[(size_t)li];
    if (!mover_->on_file_tier(L.units)) return RAD_OK;
    const int32_t* ecnt = nullptr;
    int32_t n_expert = 0;
    if (counted(li)) RAD_TRY(counts(li, s, &ecnt, &n_expert));
    /* The layer read, the one held in the other buffer, and the one whose ops are being issued
     * (cur_: it may hold nothing on the file tier, and so be held by neither): their pooled units
     * must keep their addresses. */
    const int32_t protect[3] = { L.layer, holds_[b ^ 1] >= 0 ? layers_[(size_t)holds_[b ^ 1]].layer
                                                              : -1,
                                 cur_ >= 0 ? layers_[(size_t)cur_].layer : -1 };
    rd_[b].clear();
    holds_[b] = li;
    *resync = true;
    RAD_TRY(mover_->stage_file_units(L.units, buf_[b], cap_, free_rec_[b] ? free_[b] : nullptr,
                                     done_[b], &rd_[b], ecnt, n_expert, protect, 3));
    pending_[b] = rd_[b].copied;
    return RAD_OK;
}

/* Another slice of the current layer's rows: its router has rewritten the counts, and an expert
 * the earlier slices did not route is read now. The buffer is the layer's, and the new units are
 * packed after the ones already there, so nothing is waited on before the copies. */
int FileStager::top_up(int32_t li, RadStream s, bool* resync) {
    const int b = li & 1;
    if (holds_[b] != li || rd_[b].skipped.empty()) return RAD_OK;
    const int32_t* ecnt = nullptr;
    int32_t n_expert = 0;
    RAD_TRY(counts(li, s, &ecnt, &n_expert));
    /* The earlier slices were read with counts, so the source has them; were it to decline,
     * everything left is read. A slice that routes nothing new changes nothing. */
    if (!mover_->routes_any(rd_[b].skipped, ecnt, n_expert)) return RAD_OK;
    again_.swap(rd_[b].skipped);
    rd_[b].skipped.clear();
    rd_[b].copied = false;
    const int32_t protect[3] = { layers_[(size_t)li].layer,
                                 holds_[b ^ 1] >= 0 ? layers_[(size_t)holds_[b ^ 1]].layer : -1,
                                 cur_ >= 0 ? layers_[(size_t)cur_].layer : -1 };
    *resync = true;
    const int rc = mover_->stage_file_units(again_, buf_[b], cap_, nullptr, done_[b], &rd_[b],
                                            ecnt, n_expert, protect, 3);
    again_.clear();
    RAD_TRY(rc);
    if (rd_[b].copied) pending_[b] = true;
    return wait(b, s);
}

int FileStager::wait(int32_t b, RadStream s) {
    if (!pending_[b]) return RAD_OK;
    RAD_TRY(rad_event_wait(s, done_[b]));
    pending_[b] = false;
    ++waits_;
    return RAD_OK;
}

int FileStager::finish(int32_t b, RadStream s) {
    /* A read the pass never reached (a read-ahead past where it ended) still deposited into the
     * pool or admitted into the hot cache, whose publications outlive it: order the stream behind
     * those copies before anything later can read them. */
    RAD_TRY(wait(b, s));
    RAD_TRY(rad_event_record(free_[b], s));
    free_rec_[b] = true;
    mover_->unstage_units(rd_[b].staged);
    /* The skipped units' dummy publications go to null too. Hot-cache units are not unstaged:
     * their publications name their slots, which outlive the buffer. */
    mover_->unstage_units(rd_[b].skipped);
    rd_[b].clear();
    holds_[b] = -1;
    return RAD_OK;
}

int FileStager::before_op(rad_op h, RadStream s, bool* resync) {
    *resync = false;
    if ((int32_t)h > last_issued_) last_issued_ = (int32_t)h;

    /* Read the pass's first routed layer at its first op of any kind, when it is read whole.
     * A layer with a routing source is not read here: its router has not run, so the read would
     * take every expert. It is read at its own trigger, below, with the counts. */
    if (first_op_) {
        first_op_ = false;
        if (!routes_) {
            const auto it = std::lower_bound(layers_.begin(), layers_.end(), (int32_t)h,
                                             [](const Layer& L, int32_t op) { return L.first_op < op; });
            if (it != layers_.end()) {
                const int32_t li = (int32_t)(it - layers_.begin());
                if (will_issue(li) && !counted(li)) RAD_TRY(start(li, s, resync));
            }
        }
    }

    if ((size_t)h >= first_of_.size()) return RAD_OK;
    const int32_t li = first_of_[(size_t)h];
    if (li < 0) return RAD_OK;
    if (li == cur_) return top_up(li, s, resync);

    /* Entering layer `li`: the layer before is behind every op issued so far on this stream. */
    for (int b = 0; b < 2; ++b)
        if (holds_[b] >= 0 && holds_[b] != li) { RAD_TRY(finish(b, s)); *resync = true; }
    /* Read here unless read ahead: a counted layer always, a whole one the read-ahead skipped
     * (the learned bound said the pass ends before it). */
    if (holds_[li & 1] != li) RAD_TRY(start(li, s, resync));
    RAD_TRY(wait(li & 1, s));
    cur_ = li;

    const int32_t next = li + 1;
    /* Same rule: do not read the next layer ahead when its router has not run. That read is the
     * whole expert set, and it is what a short prompt was paying for. */
    if (!routes_ && (size_t)next < layers_.size() && will_issue(next) && !counted(next))
        RAD_TRY(start(next, s, resync));
    return RAD_OK;
}

int FileStager::end_pass(RadStream s) {
    if (!armed_) return RAD_OK;
    armed_ = false;
    pass_last_[pass_kind_] = last_issued_;
    int rc = RAD_OK;
    for (int b = 0; b < 2; ++b)
        if (holds_[b] >= 0) {
            const int r = finish(b, s);
            if (r < 0 && rc >= 0) rc = r;
        }
    cur_ = -1;
    return rc;
}

}  /* namespace rad */
