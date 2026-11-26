/* draft_conf.cpp -- see draft_conf.h. */
#include "draft_conf.h"

#include <cmath>
#include <cstdio>

namespace rad {
namespace dconf {

Policy policy_of(int v) {
    Policy p;
    if (v == 0) return p;
    if (v == 2) {
        p.mode = 2;
    } else if (v == 1 || (v >= 5 && v <= 95)) {
        p.mode = 1;
        p.thr = v == 1 ? 0.5 : v / 100.0;
    } else if (v == 101 || (v >= 105 && v <= 195)) {
        p.mode = 1;
        p.replace = false;
        p.thr = v == 101 ? 0.5 : (v - 100) / 100.0;
    } else if (v >= 300 && v <= 399) {   /* lever VLV form 2 (DRAFTER round 117) */
        p.mode = 3;
        p.replace = true;
        p.budget10 = v - 300;
    } else if (v >= 401 && v <= 499) {   /* lever VF1 (DRAFTER round 223): the cumulative cut at (v - 400) / 100 */
        p.mode = 4;
        p.replace = true;
        p.thr = (v - 400) / 100.0;
    } else {
        return Policy{};
    }
    p.logit = (float)std::log(p.thr / (1.0 - p.thr));
    return p;
}

/* lever VLH2 (DRAFTER round 128): the two-tier value 10^7 x N2 + 10^5 x (V2 - 300) + 1000 x N1 + V1 */
static bool split2_parts(int v, int* n2, int* v2, int* n1, int* v1) {
    if (v < 10000000) return false;
    const int a = v / 10000000, b = (v / 100000) % 100, c = (v / 1000) % 100, d = v % 1000;
    if (a < 3 || a > 64 || c < 2 || c >= a || d < 300 || d > 399) return false;
    if (n2) *n2 = a;
    if (v2) *v2 = 300 + b;
    if (n1) *n1 = c;
    if (v1) *v1 = d;
    return true;
}

bool split_ok(int v) {
    if (v >= 10000000) return split2_parts(v, nullptr, nullptr, nullptr, nullptr);
    if (v < 1000) return false;
    const int n = v / 1000, b = v % 1000;
    return n >= 2 && n <= 64 && b >= 300 && b <= 399;
}

int effective(int v, int decoded, bool* hi, int lo) {
    if (hi) *hi = false;
    if (!split_ok(v)) return v;
    int n2 = 0, v2 = 0, n1 = 0, v1 = 0;
    if (split2_parts(v, &n2, &v2, &n1, &v1)) {   /* lever VLH2: the upper tier first, then the lower, else the low side */
        if (decoded >= n2 || decoded >= n1) {
            if (hi) *hi = true;
            return decoded >= n2 ? v2 : v1;
        }
        return lo;
    }
    if (decoded >= v / 1000) {
        if (hi) *hi = true;
        return v % 1000;
    }
    return lo;   /* lever VF1L (round 237): 1 = the reference gate (today), 401..499 = VF1 */
}

bool rows_ok(int v) {   /* lever VF1L: N + 1000 x T, N 0..64, T 0..99 */
    if (v < 0) return false;
    const int n = v % kRowsLo, t = v / kRowsLo;
    return n <= 64 && t <= 99;
}

int prefix_len(const float* logits, int n, const Policy& p) {
    int k = 0;
    /* sigmoid(x) >= thr is x >= logit(thr); a NaN fails the comparison and stops the prefix. */
    while (k < n && logits[k] >= p.logit) ++k;
    return k;
}

static double sig(float x) { return 1.0 / (1.0 + std::exp(-(double)x)); }

int cum_prefix_len(const float* logits, int n, const Policy& p) {
    int k = 0;
    double P = 1.0;
    /* the budget's key: P_j in double, a NaN logit fails the comparison and ends the prefix */
    while (k < n) {
        P *= sig(logits[k]);
        if (!(P >= p.thr)) break;
        ++k;
    }
    return k;
}

static std::string fmt_num(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.4g", v);
    return b;
}

int budget_counts(const float* logits, int rows, int64_t pitch, int steps, int budget, int* k, double* pn,
                  const double* scale) {
    /* pn[i]: P of row i's next candidate (position k[i]) x scale[i] (lever VLR); -1 when the row has none left. */
    for (int i = 0; i < rows; ++i) {
        k[i] = 0;
        const float x = steps > 0 ? logits[(int64_t)i * pitch] : 0.0f;
        pn[i] = steps > 0 && !std::isnan(x) ? sig(x) * (scale ? scale[i] : 1.0) : -1.0;
    }
    int taken = 0;
    while (taken < budget) {
        int best = -1;
        for (int i = 0; i < rows; ++i) {
            if (pn[i] < 0.0) continue;
            if (best < 0 || pn[i] > pn[best] || (pn[i] == pn[best] && k[i] < k[best])) best = i;
        }
        if (best < 0) break;
        ++taken;
        const int j = ++k[best];
        if (j >= steps) {
            pn[best] = -1.0;
            continue;
        }
        const float x = logits[(int64_t)best * pitch + j];
        pn[best] = std::isnan(x) ? -1.0 : pn[best] * sig(x);
    }
    return taken;
}

int req_strip(int v, bool* req) {
    const bool f = v >= (int)kReq;
    if (req) *req = f;
    return f ? v - (int)kReq : v;
}

const double kReqEdges[kReqBins - 1] = { 0.70, 0.80, 0.88, 0.94, 0.98, 1.02, 1.06, 1.12, 1.20, 1.35 };

int req_bin(double rho) {
    int b = 0;
    while (b < kReqBins - 1 && rho >= kReqEdges[b]) ++b;
    return b;
}

VlMode vl_mode(int v) {
    VlMode m;
    if (v <= 0) return m;
    m.mxd = v / kMxdUnit;   /* lever MXD (DRAFTER round 225) */
    v %= kMxdUnit;
    m.vlp = (v % 100 & 1) != 0;
    m.vlx = (v % 100 & 2) != 0;
    m.rows_cap = m.vlx ? v / 100 : 0;
    return m;
}

double cal_key(const double* tab, double p) {
    if (!(p > 0.0)) return 0.0;
    const double n = (double)Tracker::kJointBins, m0 = 0.5 / n, mz = (n - 0.5) / n;
    double c;
    if (p <= m0) {
        c = tab[0] * p / m0;
    } else if (p >= mz) {
        c = tab[Tracker::kJointBins - 1];
    } else {
        int b = (int)(p * n - 0.5);
        if (b > Tracker::kJointBins - 2) b = Tracker::kJointBins - 2;
        const double t = p * n - 0.5 - (double)b;
        c = tab[b] + t * (tab[b + 1] - tab[b]);
    }
    return c + kVlTie * p;
}

void budget_keys(const float* logits, int rows, int64_t pitch, int steps, const double* scale, const double* cal,
                 double* keys) {
    for (int i = 0; i < rows; ++i) {
        double* kr = keys + (int64_t)i * steps;
        double pj = 1.0;
        bool live = true;
        for (int j = 0; j < steps; ++j) {
            const float x = logits[(int64_t)i * pitch + j];
            if (!live || std::isnan(x)) {
                live = false;
                kr[j] = -1.0;
                continue;
            }
            if (!cal) {
                /* budget_counts' own products, in its order: sig(l_0) x scale, then x sig(l_j) */
                kr[j] = j == 0 ? sig(x) * (scale ? scale[i] : 1.0) : kr[j - 1] * sig(x);
            } else {
                pj = j == 0 ? sig(x) : pj * sig(x);
                const double c = cal_key(cal + (int64_t)j * Tracker::kJointBins, pj) * (scale ? scale[i] : 1.0);
                kr[j] = j == 0 || c < kr[j - 1] ? c : kr[j - 1];
            }
        }
    }
}

int budget_counts_keys(const double* keys, int rows, int steps, int budget, int* k, double* pn) {
    for (int i = 0; i < rows; ++i) {
        k[i] = 0;
        pn[i] = steps > 0 && keys[(int64_t)i * steps] >= 0.0 ? keys[(int64_t)i * steps] : -1.0;
    }
    int taken = 0;
    while (taken < budget) {
        int best = -1;
        for (int i = 0; i < rows; ++i) {
            if (pn[i] < 0.0) continue;
            if (best < 0 || pn[i] > pn[best] || (pn[i] == pn[best] && k[i] < k[best])) best = i;
        }
        if (best < 0) break;
        ++taken;
        const int j = ++k[best];
        pn[best] = j >= steps || keys[(int64_t)best * steps + j] < 0.0 ? -1.0 : keys[(int64_t)best * steps + j];
    }
    return taken;
}

/* lever VLP: position j's table = (taken + prior x midpoint) / (verified + prior) by twentieth, pooled adjacent violators
 * (weights verified + prior) so it never falls with P_j */
static void vlp_fill(const double (*ver)[Tracker::kJointBins], const double (*hit)[Tracker::kJointBins], int steps,
                     double* out) {
    const int nb = Tracker::kJointBins;
    for (int j = 0; j < steps; ++j) {
        double y[Tracker::kJointBins], w[Tracker::kJointBins];
        int len[Tracker::kJointBins], nblk = 0;
        for (int b = 0; b < nb; ++b) {
            const double mid = ((double)b + 0.5) / nb;
            const double vv = j < Tracker::kMaxLen ? ver[j][b] : 0.0, hh = j < Tracker::kMaxLen ? hit[j][b] : 0.0;
            y[nblk] = (hh + (double)kVlpPrior * mid) / (vv + (double)kVlpPrior);
            w[nblk] = vv + (double)kVlpPrior;
            len[nblk] = 1;
            ++nblk;
            while (nblk > 1 && y[nblk - 2] > y[nblk - 1]) {
                const double ww = w[nblk - 2] + w[nblk - 1];
                y[nblk - 2] = (y[nblk - 2] * w[nblk - 2] + y[nblk - 1] * w[nblk - 1]) / ww;
                w[nblk - 2] = ww;
                len[nblk - 2] += len[nblk - 1];
                --nblk;
            }
        }
        int b = 0;
        for (int q = 0; q < nblk; ++q)
            for (int r = 0; r < len[q]; ++r) out[(int64_t)j * nb + b++] = y[q];
    }
}

int fac_strip(int v, bool* fac) {
    const bool f = v >= (int)kFac;
    if (fac) *fac = f;
    return f ? v - (int)kFac : v;
}

void fac_logits(const double* m, int steps, float* out) {
    /* sigmoid(l_j) = g_{j+1} / g_j (g_0 = 1), held inside [1e-6, 1 - 1e-6] so the cumulative key never rises and
     * stays finite: a table that is not concave there (g_{j+1} >= g_j) keeps the key flat, one that stops growing
     * (g <= 0) ranks the position after every other. */
    double prev = 1.0, mj = 0.0;
    for (int j = 0; j < steps; ++j) {
        const double g = m[j + 1] - mj;
        mj = m[j + 1];
        double r = prev > 0.0 ? g / prev : 0.0;
        r = r < 1e-6 ? 1e-6 : r > 1.0 - 1e-6 ? 1.0 - 1e-6 : r;
        out[j] = (float)std::log(r / (1.0 - r));
        prev = g > 0.0 ? g : 0.0;
    }
}

bool fac_even(const int* k, int rows) {
    int lo = 0, hi = 0;
    for (int i = 0; i < rows; ++i) {
        if (i == 0 || k[i] < lo) lo = k[i];
        if (i == 0 || k[i] > hi) hi = k[i];
    }
    return hi - lo <= 1;
}

int fac_spread(const int* w, int rows, int* k) {
    int64_t sum = 0;
    int n = 0;
    for (int i = 0; i < rows; ++i)
        if (w[i] >= 0) { sum += w[i]; ++n; }
    int moved = 0, j = 0;
    for (int i = 0; i < rows; ++i) {
        if (w[i] < 0) { k[i] = -1; continue; }
        k[i] = (int)(sum / n) + (j < (int)(sum % n) ? 1 : 0);
        ++j;
        moved += k[i] != w[i];
    }
    return moved;
}

static int decile(float logit) {
    const double s = 1.0 / (1.0 + std::exp(-(double)logit));
    int d = (int)(s * 10.0);
    return d < 0 ? 0 : d > 9 ? 9 : d;
}

/* joint: a cumulative confidence in [0, 1] in twentieths (NaN counts in the lowest). */
static int twentieth(double p) {
    if (!(p >= 0.0)) return 0;
    const int b = (int)(p * (double)Tracker::kJointBins);
    return b > Tracker::kJointBins - 1 ? Tracker::kJointBins - 1 : b;
}

void Tracker::proposed(uint64_t seq, int step, const float* logits, int n_logits, const int32_t* alt, int n_alt,
                       int len, int cut) {
    std::lock_guard<std::mutex> lk(mu_);
    Rec& r = recs_[seq];
    r.step = step;
    r.pending = true;
    r.has_logits = logits != nullptr && n_logits > 0;
    r.n_logits = r.has_logits ? (n_logits < kMaxLen ? n_logits : (int)kMaxLen) : 0;
    for (int j = 0; j < r.n_logits; ++j) r.logits[j] = logits[j];
    r.n_alt = alt && n_alt > 0 && len > 0 ? (n_alt < kMaxAlt ? n_alt : (int)kMaxAlt) : 0;
    r.len = r.n_alt ? (len < kMaxLen ? len : (int)kMaxLen) : 0;
    for (int a = 0; a < r.n_alt; ++a)
        for (int l = 0; l < r.len; ++l) r.alt[a * kMaxLen + l] = alt[a * len + l];
    r.cut = cut;
    if (r.n_alt > sh_n_alt_) sh_n_alt_ = r.n_alt;
    if (r.len > sh_len_) sh_len_ = r.len;
    if (cut >= 0) {
        ++cuts_;
        ++cut_hist_[cut < kMaxLen ? cut : (int)kMaxLen];
        if (cut >= n_logits && n_logits > 0) ++cut_full_;
    }
}

void Tracker::close(const Open& o) {
    for (int na = o.a + 1; na <= sh_n_alt_ && na <= kMaxAlt; ++na)
        for (int L = 1; L <= o.len && L <= kMaxLen; ++L) sh_gain_[na - 1][L - 1] += o.matched < L ? o.matched : L;
}

void Tracker::verified(uint64_t seq, int step, int drafted, int accepted, const int32_t* emitted, int n_emitted) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = recs_.find(seq);
    if (it == recs_.end()) return;
    Rec& r = it->second;
    r.step = step;
    /* Branches opened by earlier verifies take this verify's tokens first: they come after theirs. */
    for (size_t i = 0; i < r.open.size();) {
        Open& o = r.open[i];
        bool done = o.matched >= o.len;
        for (int k = 0; k < n_emitted && !done; ++k) {
            if (emitted[k] == o.want[o.matched]) ++o.matched;
            else done = true;
            if (o.matched >= o.len) done = true;
        }
        if (done) {
            close(o);
            r.open.erase(r.open.begin() + (long)i);
        } else {
            ++i;
        }
    }
    if (!r.pending) return;
    r.pending = false;
    if (accepted > drafted) accepted = drafted;
    if (r.cut >= 0) cut_drafts_ += drafted;
    /* Calibration: positions 0..accepted are reached (the last rejected unless every draft was taken). */
    if (r.has_logits)
        for (int j = 0; j < drafted && j < r.n_logits && j <= accepted; ++j) {
            const int d = decile(r.logits[j]);
            ++reached_[j][d];
            if (j < accepted) ++hit_[j][d];
        }
    /* Joint (round 116): every proposed position by P_j -- verified ones (taken or not), then the
     * ones this verify did not carry. */
    if (r.has_logits) {
        /* lever VLR's instrument (round 217): the same positions by the sequence's ratio class BEFORE this verify
         * (what a VLR budget would have ranked it by), then this verify's drafts fold into the decayed sums */
        const int rb = req_bin((r.rq_t + kReqPrior) / (r.rq_p + kReqPrior));
        double pj = 1.0, sp = 0.0;
        int nt = 0;
        for (int j = 0; j < r.n_logits; ++j) {
            pj *= 1.0 / (1.0 + std::exp(-(double)r.logits[j]));
            const int b = twentieth(pj);
            if (j < drafted) {
                ++jver_[j][b];
                ++rver_[rb][b];
                vp_ver_[j][b] += 1.0;   /* lever VLP's running counts (round 218) */
                vp_add_ += 1.0;
                sp += pj;
                if (j < accepted) {
                    ++jhit_[j][b];
                    ++rhit_[rb][b];
                    vp_hit_[j][b] += 1.0;
                    ++nt;
                }
            } else {
                ++jsup_[j][b];
                ++rsup_[rb][b];
            }
        }
        if (drafted > 0) {
            r.rq_t = kReqDecay * r.rq_t + (double)nt;
            r.rq_p = kReqDecay * r.rq_p + sp;
        }
        if (vp_add_ >= kVlpHalf) {   /* lever VLP: the counts' memory -- halved every kVlpHalf verified positions */
            for (int j = 0; j < kMaxLen; ++j)
                for (int b = 0; b < kJointBins; ++b) {
                    vp_ver_[j][b] *= 0.5;
                    vp_hit_[j][b] *= 0.5;
                }
            vp_add_ = 0.0;
            ++vp_halvings_;
        }
    }
    if (r.n_alt <= 0) return;
    if (drafted <= 0) {
        ++sh_zero_;
        return;
    }
    ++sh_verifies_;
    sh_chain_acc_ += accepted;
    if (accepted != 0 || n_emitted < 1) return;
    ++sh_p1_miss_;
    const int32_t t1 = emitted[0];
    for (int a = 0; a < r.n_alt; ++a) {
        if (t1 < 0 || r.alt[a * kMaxLen] != t1) continue;
        ++sh_hit_[a];
        Open o;
        o.a = a;
        o.len = r.len;
        o.matched = 1;
        for (int l = 0; l < r.len; ++l) o.want[l] = r.alt[a * kMaxLen + l];
        if (o.matched >= o.len) close(o);
        else r.open.push_back(o);
        break;   /* the branches' first tokens differ */
    }
}

void Tracker::purge(int step, int age) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = recs_.begin(); it != recs_.end();) {
        if (it->second.step < step - age) {
            for (const Open& o : it->second.open) close(o);
            it = recs_.erase(it);
        } else {
            ++it;
        }
    }
}

void Tracker::load_gate(bool bounded, bool gated) {
    if (!bounded) return;
    std::lock_guard<std::mutex> lk(mu_);
    ++lg_bounded_;
    if (gated) ++lg_gated_;
}

void Tracker::load_split(bool split, bool hi, bool lo_vf1) {
    if (!split) return;
    std::lock_guard<std::mutex> lk(mu_);
    ++ls_split_;
    if (hi) ++ls_hi_;
    if (!hi && lo_vf1) ++ls_vf1_;
}

void Tracker::req_ratios(const uint64_t* seqs, int n, double* out) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (int i = 0; i < n; ++i) {
        auto it = recs_.find(seqs[i]);
        double rho = 1.0;
        if (it != recs_.end()) rho = (it->second.rq_t + kReqPrior) / (it->second.rq_p + kReqPrior);
        out[i] = rho < kReqLo ? kReqLo : rho > kReqHi ? kReqHi : rho;
    }
}

void Tracker::req_cycle(int64_t moved) {
    std::lock_guard<std::mutex> lk(mu_);
    ++req_cycles_;
    req_moved_ += moved;
}

void Tracker::vlp_table(int steps, double* out) const {
    std::lock_guard<std::mutex> lk(mu_);
    vlp_fill(vp_ver_, vp_hit_, steps, out);
}

static int vx_bin(double key) {
    int b = (int)(key / kVlxKeyMax * (double)kVlxBins);
    return b < 0 ? 0 : b >= kVlxBins ? kVlxBins - 1 : b;
}

int Tracker::vlx_budget(const double* keys, int rows, int steps, double v, int cap, int plain) {
    std::lock_guard<std::mutex> lk(mu_);
    int budget;
    double t = -1.0;
    const int n = rows * steps;
    if (vx_rows_ < kVlxWarm) {
        budget = plain < cap ? plain : cap;
        ++vx_warm_;
    } else {
        /* the pooled threshold: Bt drafts a row above it over the pooled cycles; Bt = V + the integral of V - each cycle's
         * drafts a row (a cap that binds in some cycles leaves the pooled count above what they take: the integral closes it) */
        double bt = v + vx_i_;
        bt = bt < 0.0 ? 0.0 : bt > (double)steps ? (double)steps : bt;
        const double q = bt * vx_rows_, w = kVlxKeyMax / (double)kVlxBins;
        double cum = 0.0;
        int b = kVlxBins - 1;
        for (; b >= 0; --b) {
            if (cum + vx_h_[b] >= q) break;
            cum += vx_h_[b];
        }
        t = b < 0 ? 0.0 : ((double)b + 1.0 - (vx_h_[b] > 0.0 ? (q - cum) / vx_h_[b] : 0.0)) * w;
        int c = 0;
        for (int e = 0; e < n; ++e)
            if (keys[e] >= 0.0 && keys[e] >= t) ++c;
        budget = c < cap ? c : cap;
        if (c > cap) ++vx_capped_;
        vx_i_ += kVlxGain * (v - (double)budget / (double)(rows > 0 ? rows : 1));
        vx_i_ = vx_i_ < -v ? -v : vx_i_ > (double)steps ? (double)steps : vx_i_;
    }
    vx_t_ = t;
    for (int b = 0; b < kVlxBins; ++b) vx_h_[b] *= kVlxDecay;
    vx_rows_ = kVlxDecay * vx_rows_ + (double)rows;
    for (int e = 0; e < n; ++e)
        if (keys[e] >= 0.0) vx_h_[vx_bin(keys[e])] += 1.0;
    ++vx_cycles_;
    vx_rows_sum_ += rows;
    vx_drafts_sum_ += budget;
    vx_plain_sum_ += plain;
    return budget;
}

void Tracker::mxd_add(int k, int64_t v) {   /* lever MXD (DRAFTER round 225) */
    if (k < 0 || k >= kMxdN) return;
    std::lock_guard<std::mutex> lk(mu_);
    mx_[k] += v;
}

void Tracker::vl_cycle(bool vlp, bool vlx, int64_t moved, int64_t drafts, int64_t plain) {
    std::lock_guard<std::mutex> lk(mu_);
    if (vlp) ++vl_cycles_[0];
    if (vlx) {
        ++vl_cycles_[1];
        int64_t d = drafts - plain;
        d = d < -8 ? -8 : d > 8 ? 8 : d;
        ++vx_dhist_[d + 8];
    }
    vl_moved_ += moved;
    vl_drafts_ += drafts;
    vl_plain_ += plain;
}

std::string Tracker::json() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string o = "{\"conf\": {\"rows_bounded\": " + std::to_string(lg_bounded_) + ", \"rows_gated\": " +
                    std::to_string(lg_gated_) + ", \"split_cycles\": " + std::to_string(ls_split_) +
                    ", \"split_hi\": " + std::to_string(ls_hi_) + ", \"split_vf1\": " + std::to_string(ls_vf1_) + ", \"cuts\": " + std::to_string(cuts_) + ", \"cut_drafts\": " +
                    std::to_string(cut_drafts_) + ", \"cut_full\": " + std::to_string(cut_full_) + ", \"cut_hist\": [";
    int top = 0;
    for (int k = 0; k <= kMaxLen; ++k)
        if (cut_hist_[k]) top = k + 1;
    for (int k = 0; k < top; ++k) o += (k ? ", " : "") + std::to_string(cut_hist_[k]);
    o += "], \"calib\": [";
    int deep = 0;
    for (int j = 0; j < kMaxLen; ++j)
        for (int d = 0; d < kDeciles; ++d)
            if (reached_[j][d]) deep = j + 1;
    for (int j = 0; j < deep; ++j) {
        o += j ? ", [" : "[";
        for (int d = 0; d < kDeciles; ++d)
            o += (d ? ", [" : "[") + std::to_string(reached_[j][d]) + ", " + std::to_string(hit_[j][d]) + "]";
        o += "]";
    }
    /* joint: [position][twentieth] = [verified, taken, proposed unverified] */
    o += "], \"joint\": [";
    int jdeep = 0;
    for (int j = 0; j < kMaxLen; ++j)
        for (int b = 0; b < kJointBins; ++b)
            if (jver_[j][b] || jsup_[j][b]) jdeep = j + 1;
    for (int j = 0; j < jdeep; ++j) {
        o += j ? ", [" : "[";
        for (int b = 0; b < kJointBins; ++b)
            o += (b ? ", [" : "[") + std::to_string(jver_[j][b]) + ", " + std::to_string(jhit_[j][b]) + ", " +
                 std::to_string(jsup_[j][b]) + "]";
        o += "]";
    }
    /* lever VLR (round 217): jreq [ratio class][twentieth] = [verified, taken, proposed unverified], positions pooled */
    o += "], \"jreq\": {\"decay\": " + fmt_num(kReqDecay) + ", \"prior\": " + fmt_num(kReqPrior) + ", \"lo\": " +
         fmt_num(kReqLo) + ", \"hi\": " + fmt_num(kReqHi) + ", \"cycles\": " + std::to_string(req_cycles_) +
         ", \"moved\": " + std::to_string(req_moved_) + ", \"edges\": [";
    for (int e = 0; e < kReqBins - 1; ++e) o += (e ? ", " : "") + fmt_num(kReqEdges[e]);
    o += "], \"c\": [";
    for (int c = 0; c < kReqBins; ++c) {
        o += c ? ", [" : "[";
        for (int b = 0; b < kJointBins; ++b)
            o += (b ? ", [" : "[") + std::to_string(rver_[c][b]) + ", " + std::to_string(rhit_[c][b]) + ", " +
                 std::to_string(rsup_[c][b]) + "]";
        o += "]";
    }
    o += "]}";
    /* levers VLP / VLX (round 218): the VLP table (positions with counts), the cycles that ran them, VLX's pool */
    {
        int vdeep = 0;
        for (int j = 0; j < kMaxLen; ++j)
            for (int b = 0; b < kJointBins; ++b)
                if (vp_ver_[j][b] > 0.0) vdeep = j + 1;
        std::vector<double> tab((size_t)(vdeep * kJointBins) + 1);
        vlp_fill(vp_ver_, vp_hit_, vdeep, tab.data());
        o += ", \"vl\": {\"prior\": " + std::to_string((int)kVlpPrior) + ", \"half\": " + std::to_string((int64_t)kVlpHalf) +
             ", \"halvings\": " + std::to_string(vp_halvings_) + ", \"ver\": [";
        for (int j = 0; j < vdeep; ++j) {
            double v = 0.0;
            for (int b = 0; b < kJointBins; ++b) v += vp_ver_[j][b];
            o += (j ? ", " : "") + fmt_num(v);
        }
        o += "], \"table\": [";
        for (int j = 0; j < vdeep; ++j) {
            o += j ? ", [" : "[";
            for (int b = 0; b < kJointBins; ++b) o += (b ? ", " : "") + fmt_num(tab[(size_t)(j * kJointBins + b)]);
            o += "]";
        }
        o += "], \"vlp_cycles\": " + std::to_string(vl_cycles_[0]) + ", \"vlx_cycles\": " + std::to_string(vl_cycles_[1]) +
             ", \"moved\": " + std::to_string(vl_moved_) + ", \"drafts\": " + std::to_string(vl_drafts_) +
             ", \"plain\": " + std::to_string(vl_plain_) + ", \"vlx\": {\"decay\": " + fmt_num(kVlxDecay) +
             ", \"bins\": " + std::to_string((int)kVlxBins) + ", \"cycles\": " + std::to_string(vx_cycles_) +
             ", \"warm\": " + std::to_string(vx_warm_) + ", \"capped\": " + std::to_string(vx_capped_) + ", \"rows\": " +
             std::to_string(vx_rows_sum_) + ", \"drafts\": " + std::to_string(vx_drafts_sum_) + ", \"plain\": " +
             std::to_string(vx_plain_sum_) + ", \"t_last\": " + fmt_num(vx_t_) + ", \"bias\": " + fmt_num(vx_i_) + ", \"pooled_rows\": " + fmt_num(vx_rows_) +
             ", \"dhist\": [";
        for (int d = 0; d < 17; ++d) o += (d ? ", " : "") + std::to_string(vx_dhist_[d]);
        o += "]}, \"mxd\": {\"cycles\": " + std::to_string(mx_[kMxdCycles]) + ", \"rows\": " + std::to_string(mx_[kMxdRows]) +
             ", \"drafts\": " + std::to_string(mx_[kMxdDrafts]) + ", \"budget\": " + std::to_string(mx_[kMxdBudget]) +
             ", \"full\": " + std::to_string(mx_[kMxdFull]) + ", \"miss\": " + std::to_string(mx_[kMxdMiss]) +
             ", \"cap_kept\": " + std::to_string(mx_[kMxdCapKept]) + "}}";
    }
    o += "}, \"shadow\": {\"n_alt\": " + std::to_string(sh_n_alt_) + ", \"len\": " + std::to_string(sh_len_) +
         ", \"verifies\": " + std::to_string(sh_verifies_) + ", \"chain_accepted\": " + std::to_string(sh_chain_acc_) +
         ", \"p1_miss\": " + std::to_string(sh_p1_miss_) + ", \"zero_draft\": " + std::to_string(sh_zero_) +
         ", \"alt_hit\": [";
    for (int a = 0; a < sh_n_alt_; ++a) o += (a ? ", " : "") + std::to_string(sh_hit_[a]);
    o += "], \"gain\": [";
    for (int a = 0; a < sh_n_alt_; ++a) {
        o += a ? ", [" : "[";
        for (int L = 0; L < sh_len_; ++L) o += (L ? ", " : "") + std::to_string(sh_gain_[a][L]);
        o += "]";
    }
    o += "]}}";
    return o;
}

Tracker& tracker() {
    static Tracker* t = new Tracker();
    return *t;
}

}  // namespace dconf
}  // namespace rad
