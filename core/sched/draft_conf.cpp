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

int budget_counts(const float* logits, int rows, int64_t pitch, int steps, int budget, int* k, double* pn) {
    /* pn[i]: P of row i's next candidate (position k[i]); -1 when the row has none left. */
    for (int i = 0; i < rows; ++i) {
        k[i] = 0;
        const float x = steps > 0 ? logits[(int64_t)i * pitch] : 0.0f;
        pn[i] = steps > 0 && !std::isnan(x) ? sig(x) : -1.0;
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
        double pj = 1.0;
        for (int j = 0; j < r.n_logits; ++j) {
            pj *= 1.0 / (1.0 + std::exp(-(double)r.logits[j]));
            const int b = twentieth(pj);
            if (j < drafted) {
                ++jver_[j][b];
                if (j < accepted) ++jhit_[j][b];
            } else {
                ++jsup_[j][b];
            }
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
    o += "]}, \"shadow\": {\"n_alt\": " + std::to_string(sh_n_alt_) + ", \"len\": " + std::to_string(sh_len_) +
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
