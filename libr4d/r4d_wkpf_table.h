/* r4d_wkpf_table.h -- lever WMK's prefill rows (the part-order dense forms, r4d_ds41_wmk.hip r4d_gg_wkpf_run): the env table
 * RADIANCE_DS41_WKPF_TABLE that overrides the shipped (type, N, K) -> form table at load (tp8 loop A5c, audit DECISION item 5's
 * serving half: a bench winner is A/B'd in serving on one image). Plain C++, no device code: r4d_ds41_wmk.hip reads it, and the
 * host emulator suite (tests/r4d_emu/test_ds41pf.cpp) checks the parse and the pick.
 *
 * Entries, comma-separated (no spaces):
 *   type:NxK=form          the shape's launches at every row count
 *   type:NxK@LO-HI=form    the shape's launches of LO <= M <= HI rows
 *   type=form              every shape of the type
 *   type@LO-HI=form        every shape of the type, LO <= M <= HI rows
 * type: q5_K / q6_K / q8_0 (gg_gemm's GG_* codes 1 / 2 / 0); form: a code the caller's `known` takes (r4d_ds41_wmk.hip: 0 = the
 * stock kernel with the part fold, a WKPF_FORMS code, a gg_wq code >= 9000). A malformed entry or an unknown form is skipped and
 * named. A launch takes, in this order: the first entry of its shape whose range holds M, its shape's first plain entry, the
 * type's first ranged entry that holds M, the type's first plain entry; none -> the shipped table. Every form computes the part
 * order's operations for every output, so the table moves time, never bytes. */
#ifndef R4D_WKPF_TABLE_H
#define R4D_WKPF_TABLE_H

#include <string>
#include <vector>

namespace r4d_wkpf {

struct Ent {
    int ty = -1;          /* GG_Q8_0 0, GG_Q5_K 1, GG_Q6_K 2 */
    long long N = 0, K = 0;   /* N 0: every shape of the type */
    long long lo = 0, hi = 0; /* hi 0: every M */
    int form = 0;
    std::string text;     /* the entry as written (the first-use line names it) */
};

inline int type_code(const std::string& t) {
    if (t == "q8_0") return 0;
    if (t == "q5_K") return 1;
    if (t == "q6_K") return 2;
    return -1;
}
inline const char* type_name(int ty) { return ty == 0 ? "q8_0" : ty == 1 ? "q5_K" : ty == 2 ? "q6_K" : "?"; }

/* a whole non-negative decimal number of s[a, b), else -1 */
inline long long num(const std::string& s, size_t a, size_t b) {
    if (a >= b || b > s.size()) return -1;
    long long v = 0;
    for (size_t i = a; i < b; ++i) {
        if (s[i] < '0' || s[i] > '9') return -1;
        v = v * 10 + (s[i] - '0');
        if (v > 0x7fffffffLL) return -1;
    }
    return v;
}

/* One entry; false (and `why`) when it is not one of the four forms or its form is unknown. */
template <class Known>
bool parse_one(const std::string& e, Known known, Ent* out, std::string* why) {
    const size_t eq = e.rfind('=');
    if (eq == std::string::npos || eq == 0) { *why = "no '=form'"; return false; }
    const long long form = num(e, eq + 1, e.size());
    if (form < 0) { *why = "the form is not a number"; return false; }
    if (!known((int)form)) { *why = "no such part-order form"; return false; }
    const std::string lhs = e.substr(0, eq);
    const size_t at = lhs.find('@');
    const std::string sh = lhs.substr(0, at);
    Ent r;
    r.form = (int)form;
    r.text = e;
    if (at != std::string::npos) {
        const size_t dash = lhs.find('-', at + 1);
        if (dash == std::string::npos) { *why = "the row range is not LO-HI"; return false; }
        r.lo = num(lhs, at + 1, dash);
        r.hi = num(lhs, dash + 1, lhs.size());
        if (r.lo < 1 || r.hi < r.lo) { *why = "the row range is not 1 <= LO <= HI"; return false; }
    }
    const size_t colon = sh.find(':');
    r.ty = type_code(sh.substr(0, colon));
    if (r.ty < 0) { *why = "the type is not q5_K / q6_K / q8_0"; return false; }
    if (colon != std::string::npos) {
        const size_t x = sh.find('x', colon + 1);
        if (x == std::string::npos) { *why = "the shape is not NxK"; return false; }
        r.N = num(sh, colon + 1, x);
        r.K = num(sh, x + 1, sh.size());
        if (r.N < 1 || r.K < 1) { *why = "the shape is not NxK with N, K >= 1"; return false; }
    }
    *out = r;
    return true;
}

/* The table of `v` (null / empty: none); each skipped entry appended to `skipped` as "entry (why)". */
template <class Known>
std::vector<Ent> parse(const char* v, Known known, std::vector<std::string>* skipped) {
    std::vector<Ent> t;
    if (!v || !*v) return t;
    const std::string s(v);
    size_t p = 0;
    while (p <= s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        const std::string e = s.substr(p, q - p);
        p = q + 1;
        if (e.empty()) {
            if (q == s.size()) break;
            if (skipped) skipped->push_back("'' (an empty entry)");
            continue;
        }
        Ent r;
        std::string why;
        if (parse_one(e, known, &r, &why)) t.push_back(r);
        else if (skipped) skipped->push_back("'" + e + "' (" + why + ")");
        if (q == s.size()) break;
    }
    return t;
}

/* The entry a launch of M rows of (ty, N, K) takes: its index in `t`, or -1 (the shipped table). */
inline int pick(const std::vector<Ent>& t, int ty, long long N, long long K, long long M) {
    auto in = [&](const Ent& e) { return e.hi == 0 || (M >= e.lo && M <= e.hi); };
    for (int pass = 0; pass < 4; ++pass) {
        const bool shape = pass < 2, ranged = (pass & 1) == 0;
        for (size_t i = 0; i < t.size(); ++i) {
            const Ent& e = t[i];
            if (e.ty != ty || (e.hi > 0) != ranged || (shape ? (e.N != N || e.K != K) : e.N != 0)) continue;
            if (in(e)) return (int)i;
        }
    }
    return -1;
}

}  // namespace r4d_wkpf

#endif  /* R4D_WKPF_TABLE_H */
