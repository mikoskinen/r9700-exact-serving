/* rad-sidecar -- a weight sidecar: some of a container's plain weights, quantised, in a small container of their own
 * (lever DLW, ds41-dlw, 11.11.2026).
 *
 * usage: rad-sidecar <model.rad> -o <sidecar.rad> (--recipe FILE | --quant RULE)... [--home DIR] [--plan-only] [-v]
 *
 * Every entry of <model.rad> the recipe's first matching rule decides -- rad-convert's rules, the same spellings
 * (core/format/recipe.h) -- is read as f32 from its plain planes (bf16, f16 or f32) and quantised by that rule's
 * quantiser through the loop rad-convert writes containers by (core/format/quantise.h), so the sidecar holds the
 * numbers rad-convert would have written from the same values. The engine serves it with RADIANCE_WEIGHT_SIDECAR=FILE:
 * each sidecar entry stands in for the container's entry of the same name and logical shape (core/engine_bringup.cpp,
 * Engine::open_weight_sidecar). The container is only read.
 *
 * Refused: a matched entry that is a routed expert's (the container's expert directory addresses those at a fixed
 * stride), or one whose planes are not plain floats (a quantised weight is not quantised again here). A rule its
 * quantiser declines (a norm under a matrix glob) leaves that entry in the container, as rad-convert keeps it.
 * The sidecar records the container's size and entry count (sidecar.container_bytes / sidecar.container_entries),
 * which the engine checks, and the recipe as written.
 */
#include "iface.h"
#include "format/encoding.h"
#include "format/quantise.h"
#include "format/recipe.h"
#include "plugin/registry.h"
#include "rad_quant.h"

#include <fnmatch.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace rad;

namespace {

void usage() {
    std::printf(
        "rad-sidecar -- some of a container's plain weights, quantised, as a sidecar the engine serves in their place\n"
        "\n"
        "usage: rad-sidecar <model.rad> -o <sidecar.rad> (--recipe FILE | --quant RULE)... [options]\n"
        "\n"
        "  -o, --out FILE     the sidecar to write\n"
        "      --recipe FILE  rules as rad-convert reads them: PATTERN  QUANTISER  key=value ...; the first rule\n"
        "                     whose glob matches an entry's name decides it; an entry no rule matches is left out\n"
        "      --quant RULE   'PATTERN=QUANTISER:key=value,...', ahead of the recipe file's rules. Repeatable\n"
        "      --home DIR     $RADIANCE_HOME (its quantizers/)\n"
        "      --plan-only    print what each matched entry becomes, write nothing\n"
        "      --requant      a matched entry stored quantised (plain or affine planes, e.g. a GGUF block) is decoded\n"
        "                     to f32 and quantised again by its rule, not refused; rel errors are against those values\n"
        "      --keep FILE    a sidecar rad-sidecar wrote from the same container: its entries are copied into the\n"
        "                     output as they are (encoding and planes byte for byte), beside the rules' new ones --\n"
        "                     the engine opens one sidecar, so a second set of entries joins the first this way\n"
        "                     Repeatable: several sidecars join (an entry kept once); with --keep alone no rule is needed\n"
        "      --keep-only GLOB  narrows the --keep before it to the entries whose name matches GLOB (fnmatch;\n"
        "                     repeatable, any match keeps it) -- e.g. a block-FP8 sidecar without its shared expert\n"
        "      --twin GLOB    an entry written here (made or kept) whose name matches GLOB is written as '<name>#pf': a\n"
        "                     TWIN the engine serves BESIDE the container's <name> (both resident) instead of in its\n"
        "                     place; an architecture that knows twins issues it for some rows (deepseek41: prompt rows,\n"
        "                     RADIANCE_DS41_TWIN). Repeatable, any match twins it; a name already ending '#pf' stays\n"
        "      --slice GLOB:A:N  every CONTAINER entry, and every kept entry by its written name, that GLOB matches is also\n"
        "                     written as N equal SLICES '<name>@s<k>of<N><A>' (a twin's '<base>@s<k>of<N><A>#pf'): rows of\n"
        "                     shape[0] (A = r) or columns of shape[1] (A = c, rank 2), its planes byte for byte at whole\n"
        "                     blocks; the engine serves each BESIDE the container's <name> (deepseek41: another rank's shard,\n"
        "                     tp8 loop P108). Repeatable; made (quantised here) entries are not sliced\n"
        "  -v, --verbose\n"
        "  -h, --help\n"
        "\n"
        "Serve with RADIANCE_WEIGHT_SIDECAR=<sidecar.rad> beside --model <model.rad>.\n");
}

std::string basename_of(const std::string& p) {
    const size_t s = p.find_last_of('/');
    return s == std::string::npos ? p : p.substr(s + 1);
}

std::string enc_text(const RadEncoding& e) {
    char b[200];
    rad_enc_format(&e, b, sizeof b);
    return b;
}

/* tp8 loop P108 (lever SLC): --slice GLOB:A:N */
struct SliceSpec { std::string glob; char axis = 0; int n = 0; };
bool parse_slice(const std::string& v, SliceSpec* o) {
    const size_t b = v.rfind(':');
    if (b == std::string::npos || b == 0) return false;
    const size_t a = v.rfind(':', b - 1);
    if (a == std::string::npos || a == 0 || b != a + 2) return false;
    const std::string ns = v.substr(b + 1);
    char* end = nullptr;
    const long n = std::strtol(ns.c_str(), &end, 10);
    if (ns.empty() || !end || *end || n < 2 || n > 64) return false;
    const char ax = v[a + 1];
    if (ax != 'r' && ax != 'c') return false;
    o->glob = v.substr(0, a);
    o->axis = ax;
    o->n = (int)n;
    return true;
}
int64_t want_bytes_of(const RadWriter& w, int64_t idx, int n_planes) {
    int64_t b = 0;
    for (int k = 0; k < n_planes; ++k) b += w.plane_bytes(idx, k);
    return b;
}
/* '<base>@s<k>of<n><a>', before a twin's '#pf' */
std::string slice_name(const std::string& n, int k, int of, char a) {
    static const std::string kSfx = "#pf";
    const std::string sfx = "@s" + std::to_string(k) + "of" + std::to_string(of) + std::string(1, a);
    if (n.size() > kSfx.size() && n.compare(n.size() - kSfx.size(), kSfx.size(), kSfx) == 0)
        return n.substr(0, n.size() - kSfx.size()) + sfx + kSfx;
    return n + sfx;
}

struct Job {
    const RadFileEntry* e = nullptr;
    std::string         name;
    const CompiledRule* rule = nullptr;
    RadQuantWeight      qw{};
    RadEncoding         enc{};
    int64_t             idx = -1;
    int64_t             bytes = 0;
    double              err = -1;
};

}  /* namespace */

int main(int argc, char** argv) {
    std::string in, out, home = rad_home();
    std::vector<std::string> recipe_files, quant_flags;
    bool plan_only = false, verbose = false;
    /* tp8 loop P30 (b): --requant -- a matched entry the container holds quantised (a GGUF block's planes, any scheme the core
     * decodes: plain or affine) is decoded to f32 and quantised again by the rule, instead of refused (e.g. the 2.25 file's q6_K /
     * q5_K / q8_0 dense weights as int8 codes with a bf16 scale a [1 x 128]); the reported rel error is against the decoded values */
    bool requant = false;
    /* tp8 loop P30 (b): --keep FILE -- the engine opens ONE sidecar (RADIANCE_WEIGHT_SIDECAR), and the pair already serves the
     * drafter's DLW sidecar there; a new set of entries joins it here: FILE's entries are copied verbatim (encoding, provenance,
     * planes) into the output beside the rules' jobs, so the served bytes of the kept entries do not change */
    /* tp8 loop P30o: --keep is repeatable (the official block-FP8 entries and the drafter's DLW, both verbatim), and each
     * --keep-only GLOB narrows the --keep given before it (none = every entry of that file) */
    struct KeepSpec { std::string path; std::vector<std::string> only; };
    std::vector<KeepSpec> keeps;
    /* tp8 loop P30t: --twin GLOB -- the written name of a matching entry is '<name>#pf' (open_weight_sidecar serves it beside
     * the container's <name>); the source entry, the rule and the planes are the same */
    std::vector<std::string> twins;
    std::vector<SliceSpec> slice_specs;   /* tp8 loop P108: --slice */
    const auto out_name = [&twins](const std::string& n) {
        static const std::string kSfx = "#pf";
        if (n.size() > kSfx.size() && n.compare(n.size() - kSfx.size(), kSfx.size(), kSfx) == 0) return n;
        for (const std::string& g : twins)
            if (fnmatch(g.c_str(), n.c_str(), 0) == 0) return n + kSfx;
        return n;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "rad-sidecar: %s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (a == "-o" || a == "--out") out = next("--out");
        else if (a == "--recipe") recipe_files.push_back(next("--recipe"));
        else if (a == "--quant") quant_flags.push_back(next("--quant"));
        else if (a == "--home") home = next("--home");
        else if (a == "--plan-only") plan_only = true;
        else if (a == "--requant") requant = true;
        else if (a == "--keep") keeps.push_back({ next("--keep"), {} });
        else if (a == "--keep-only") {   /* tp8 loop P30o */
            const char* g = next("--keep-only");
            if (keeps.empty()) {
                std::fprintf(stderr, "rad-sidecar: --keep-only without --keep (it narrows the --keep before it)\n");
                return 2;
            }
            keeps.back().only.push_back(g);
        }
        else if (a == "--twin") twins.push_back(next("--twin"));   /* tp8 loop P30t */
        else if (a == "--slice") {   /* tp8 loop P108 */
            SliceSpec sp;
            const char* v = next("--slice");
            if (!parse_slice(v, &sp)) {
                std::fprintf(stderr, "rad-sidecar: --slice %s: want GLOB:A:N with A r or c and 2 <= N <= 64\n", v);
                return 2;
            }
            slice_specs.push_back(sp);
        }
        else if (a == "-v" || a == "--verbose") { verbose = true; log_set_level(Log::Debug); }
        else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "rad-sidecar: unrecognised argument '%s'. Try --help.\n", a.c_str());
            return 2;
        } else if (in.empty()) in = a;
        else { std::fprintf(stderr, "rad-sidecar: more than one input given\n"); return 2; }
    }
    if (in.empty() || (out.empty() && !plan_only) ||
        (recipe_files.empty() && quant_flags.empty() && keeps.empty() && slice_specs.empty())) {
        usage();
        return 2;
    }

    /* ---- the rules, typed by the quantisers' own option tables */
    Recipe recipe;
    for (const std::string& q : quant_flags) {
        std::string why;
        if (recipe.add_flag(q, &why) < 0) { RAD_ERR("--quant %s: %s", q.c_str(), why.c_str()); return 2; }
    }
    for (const std::string& f : recipe_files) {
        std::ifstream is(f);
        if (!is) { RAD_ERR("--recipe %s cannot be read", f.c_str()); return 2; }
        std::stringstream ss;
        ss << is.rdbuf();
        std::string why;
        if (recipe.add_text(ss.str(), f, &why) < 0) { RAD_ERR("%s", why.c_str()); return 2; }
    }
    Registry& reg = rad_tools_registry();
    std::vector<std::string> qdirs;
    for (const std::string& d : rad_home_dirs(home)) {
        struct stat st {};
        if (stat((d + "/quantizers").c_str(), &st) == 0 && S_ISDIR(st.st_mode)) qdirs.push_back(d + "/quantizers");
    }
    if (qdirs.empty()) qdirs.push_back(rad_home_dirs(home).front() + "/quantizers");
    if (reg.load_dirs(qdirs, {}) < 0) return 1;
    std::deque<CompiledRule> compiled;
    std::map<const RecipeRule*, const CompiledRule*> by_rule;
    for (const RecipeRule& r : recipe.rules()) {
        compiled.emplace_back();
        std::string why;
        if (compiled.back().build(r, reg, &why) < 0) { RAD_ERR("%s", why.c_str()); return 2; }
        by_rule[&r] = &compiled.back();
    }

    /* ---- the plan: every matched entry, its encoding as the quantiser answers it */
    RadFile f;
    RAD_TRY(f.open(in.c_str()));
    std::vector<Job> jobs;
    int64_t src_bytes = 0, declined = 0;
    for (int64_t i = 0; i < f.entry_count(); ++i) {
        const RadFileEntry& e = f.entry(i);
        const std::string name = f.str(e.name);
        const RecipeRule* r = recipe.match(name);
        if (!r) continue;
        const RadEncoding& se = f.encoding(e);
        if (e.expert >= 0) {
            RAD_ERR("%s (%s) matches '%s', a routed expert's weight: the container's expert directory addresses "
                    "those at a fixed stride, so a sidecar does not replace them", r->origin.c_str(),
                    r->pattern.c_str(), name.c_str());
            return 2;
        }
        const uint32_t dt = se.n_planes == 1 ? se.plane[0].dtype : (uint32_t)RAD_DT_INVALID;
        const bool plain_float = rad_enc_is(&se, "plain") && se.n_planes == 1 && (dt == RAD_BF16 || dt == RAD_F16 || dt == RAD_F32);
        if (requant && !plain_float && !rad_enc_is(&se, "affine") && !rad_enc_is(&se, "plain")) {
            RAD_ERR("%s (%s) matches '%s', which the container holds as %s: --requant decodes plain and affine planes only",
                    r->origin.c_str(), r->pattern.c_str(), name.c_str(), enc_text(se).c_str());
            return 2;
        }
        if (!requant && !plain_float) {
            RAD_ERR("%s (%s) matches '%s', which the container holds as %s: only plain bf16 / f16 / f32 weights are "
                    "quantised here, not a quantised one again", r->origin.c_str(), r->pattern.c_str(), name.c_str(),
                    enc_text(se).c_str());
            return 2;
        }
        Job j;
        j.e = &e;
        j.name = name;
        j.rule = by_rule[r];
        j.qw.name = nullptr;
        j.qw.rank = e.rank;
        for (uint32_t k = 0; k < RAD_MAX_RANK; ++k) j.qw.shape[k] = e.shape[k];
        const int64_t cols = e.rank ? e.shape[e.rank - 1] : 1;
        int64_t rows = 1;
        for (uint32_t k = 0; k + 1 < e.rank; ++k) rows *= e.shape[k];
        j.qw.rows = rows;
        j.qw.cols = cols;
        j.qw.layer = e.layer;
        j.qw.expert = -1;
        j.qw.importance = nullptr;
        jobs.push_back(std::move(j));
    }
    /* names point into the jobs' own strings once the vector stops moving */
    for (Job& j : jobs) j.qw.name = j.name.c_str();
    std::vector<Job> keep;
    for (Job& j : jobs) {
        const CompiledRule& c = *j.rule;
        const int st = c.q->encoding(c.params.data(), (int)c.params.size(), &j.qw, &j.enc);
        if (st == RAD_E_UNSUPPORTED) {
            ++declined;
            if (verbose) RAD_DEBUG("  %-52s declined by %s: stays in the container", j.name.c_str(), c.q->name);
            continue;
        }
        if (st != RAD_OK || !rad_enc_valid(&j.enc)) {
            RAD_ERR("%s (%s) refuses '%s': %s", c.rule->origin.c_str(), c.rule->quantizer.c_str(), j.name.c_str(),
                    st != RAD_OK ? rad_strerror(st) : "a malformed encoding");
            return 2;
        }
        keep.push_back(std::move(j));
    }
    jobs.swap(keep);
    for (Job& j : jobs) j.qw.name = j.name.c_str();
    /* --keep: the kept sidecar must come from this container (the engine checks the same two facts at open), and no entry may
     * be both kept and made here */
    std::deque<RadFile> kfs;
    struct KeptE { const RadFileEntry* e; RadFile* f; const std::string* path; };
    std::vector<KeptE> kept;
    std::string kept_names;   /* the kept files' basenames, comma-separated (sidecar.kept) */
    for (const KeepSpec& ks : keeps) {
        const std::string& keep_path = ks.path;
        const std::vector<std::string>& keep_only = ks.only;
        RadFile& kf = kfs.emplace_back();
        kept_names += (kept_names.empty() ? "" : ",") + basename_of(keep_path);
        RAD_TRY(kf.open(keep_path.c_str()));
        int64_t of_bytes = -1;
        if (!kf.get_i("sidecar.container_bytes", &of_bytes) || of_bytes != f.size()) {
            RAD_ERR("--keep %s: it was written from a container of %lld bytes, and %s holds %lld: a kept sidecar must "
                    "come from the container read here", keep_path.c_str(), (long long)of_bytes, in.c_str(), (long long)f.size());
            return 2;
        }
        if (std::strcmp(kf.str(kf.header().arch_id), f.str(f.header().arch_id)) != 0) {
            RAD_ERR("--keep %s: its architecture is '%s', the container's '%s'", keep_path.c_str(), kf.str(kf.header().arch_id),
                    f.str(f.header().arch_id));
            return 2;
        }
        for (int64_t i = 0; i < kf.entry_count(); ++i) {
            const RadFileEntry& e = kf.entry(i);
            const std::string name = kf.str(e.name);
            if (!keep_only.empty()) {
                bool any = false;
                for (const std::string& g : keep_only) any = any || fnmatch(g.c_str(), name.c_str(), 0) == 0;
                if (!any) continue;
            }
            for (const Job& j : jobs)
                if (out_name(j.name) == out_name(name)) {
                    RAD_ERR("--keep %s holds '%s', which a rule here makes too: an entry is kept or made, not both",
                            keep_path.c_str(), name.c_str());
                    return 2;
                }
            for (const KeptE& k : kept)
                if (out_name(name) == out_name(k.f->str(k.e->name))) {
                    RAD_ERR("--keep %s holds '%s', which --keep %s holds too: an entry is kept once", keep_path.c_str(),
                            name.c_str(), k.path->c_str());
                    return 2;
                }
            kept.push_back({ &e, &kf, &ks.path });
        }
    }
    /* tp8 loop P108 (lever SLC): the slices -- of the container's entries and of the kept ones (by written name) GLOB matches */
    struct SliceE { const RadFileEntry* e; RadFile* f; std::string name; int k; int n; char axis; int64_t idx; };
    std::vector<SliceE> slices;
    {
        std::map<std::string, int> seen;
        const auto add = [&](const RadFileEntry& e, RadFile& sf, const std::string& wname) -> bool {
            for (const SliceSpec& sp : slice_specs) {
                if (fnmatch(sp.glob.c_str(), wname.c_str(), 0) != 0) continue;
                const uint32_t d = sp.axis == 'c' ? 1u : 0u;
                if (e.expert >= 0 || e.rank < 1 || e.rank > RAD_MAX_RANK || e.rank <= d || (sp.axis == 'c' && e.rank != 2) ||
                    e.shape[d] % sp.n) {
                    RAD_ERR("--slice %s:%c:%d: '%s' (rank %u%s) has no %d equal %s slices", sp.glob.c_str(), sp.axis, sp.n,
                            wname.c_str(), (unsigned)e.rank, e.expert >= 0 ? ", a routed expert's" : "", sp.n,
                            sp.axis == 'c' ? "column" : "row");
                    return false;
                }
                if (sf.encoding(e).transform[0]) {
                    RAD_ERR("--slice: '%s' carries a transform (%s): a slice of its planes is not a slice of the weight",
                            wname.c_str(), sf.encoding(e).transform);
                    return false;
                }
                for (int k = 0; k < sp.n; ++k) {
                    const std::string sn = slice_name(wname, k, sp.n, sp.axis);
                    if (seen[sn]++) {
                        RAD_ERR("--slice: '%s' would be written twice", sn.c_str());
                        return false;
                    }
                    slices.push_back({ &e, &sf, sn, k, sp.n, sp.axis, -1 });
                }
                break;   /* the first matching spec slices it */
            }
            return true;
        };
        if (!slice_specs.empty()) {
            for (int64_t i = 0; i < f.entry_count(); ++i)
                if (!add(f.entry(i), f, f.str(f.entry(i).name))) return 2;
            for (const KeptE& k : kept)
                if (!add(*k.e, *k.f, out_name(k.f->str(k.e->name)))) return 2;
            if (slices.empty()) {
                RAD_ERR("--slice: no entry of %s or of the kept files is matched", in.c_str());
                return 2;
            }
        }
    }
    if (jobs.empty() && kept.empty() && slices.empty()) {
        RAD_ERR("no entry of %s is matched by a rule its quantiser takes (%lld declined): nothing to write", in.c_str(),
                (long long)declined);
        return 2;
    }
    /* movement-unit order, as rad-convert writes: model-level weights, then each layer's */
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) {
        return std::make_tuple(a.e->layer < 0 ? -1 : a.e->layer, a.name) <
               std::make_tuple(b.e->layer < 0 ? -1 : b.e->layer, b.name);
    });
    for (Job& j : jobs) j.qw.name = j.name.c_str();
    for (const Job& j : jobs) src_bytes += (int64_t)j.e->bytes;
    if (plan_only) {
        int64_t nb = 0;
        for (const Job& j : jobs) {
            int64_t b = 0;
            for (int k = 0; k < j.enc.n_planes; ++k) b += rad_enc_plane_bytes(&j.enc.plane[k], j.qw.rows, j.qw.cols);
            nb += b;
            std::printf("%-52s %-24s -> %-48s %12lld -> %12lld bytes (%s)\n", out_name(j.name).c_str(),
                        enc_text(f.encoding(*j.e)).c_str(), enc_text(j.enc).c_str(), (long long)j.e->bytes,
                        (long long)b, j.rule->q->name);
        }
        int64_t kb = 0;
        for (const KeptE& k : kept) {
            std::printf("%-52s %-24s kept from %s, %12lld bytes\n", out_name(k.f->str(k.e->name)).c_str(), enc_text(k.f->encoding(*k.e)).c_str(),
                        basename_of(*k.path).c_str(), (long long)k.e->bytes);
            kb += (int64_t)k.e->bytes;
        }
        for (const SliceE& sl : slices)
            std::printf("%-52s %-24s slice %d of %d (%s) of %s\n", sl.name.c_str(), enc_text(sl.f->encoding(*sl.e)).c_str(), sl.k,
                        sl.n, sl.axis == 'c' ? "columns" : "rows", sl.f->str(sl.e->name));
        std::printf("plan: %zu entries, %lld -> %lld bytes (%.3f); %lld declined; %zu kept (%lld bytes)\n", jobs.size(),
                    (long long)src_bytes, (long long)nb, src_bytes ? (double)nb / (double)src_bytes : 0.0,
                    (long long)declined, kept.size(), (long long)kb);
        return 0;
    }

    /* ---- the sidecar */
    RadWriter w;
    RAD_TRY(w.begin(out.c_str()));
    w.set_arch(f.str(f.header().arch_id));
    w.set_model_name(std::string(f.str(f.header().model_name)) + " (weight sidecar)");
    w.set_quant("sidecar");
    {
        std::string rt;
        for (size_t i = 0; i < keeps.size(); ++i) {
            int64_t n = 0;
            for (const KeptE& k : kept) n += k.f == &kfs[i] ? 1 : 0;
            rt += std::string(kfs[i].str(kfs[i].header().recipe)) + "\n# --keep " + basename_of(keeps[i].path) + ": " +
                  std::to_string(n) + " entries copied as they are\n";
        }
        w.set_recipe(kept.empty() ? recipe.text() : rt + recipe.text());
    }
    w.set_created_by("rad-sidecar");
    w.meta_i("sidecar.container_bytes", f.size());
    w.meta_i("sidecar.container_entries", f.entry_count());
    w.meta_s("sidecar.container", basename_of(in));
    if (!kept.empty()) w.meta_s("sidecar.kept", kept_names);
    if (!slice_specs.empty()) {   /* tp8 loop P108 */
        std::string sg;
        for (const SliceSpec& sp : slice_specs) sg += (sg.empty() ? "" : ",") + sp.glob + ":" + sp.axis + ":" + std::to_string(sp.n);
        w.meta_s("sidecar.slice", sg);
    }
    if (!twins.empty()) {   /* tp8 loop P30t */
        std::string tg;
        for (const std::string& g : twins) tg += (tg.empty() ? "" : ",") + g;
        w.meta_s("sidecar.twin", tg);
    }
    /* the jobs and the kept entries in one movement-unit order (model-level weights, then each layer's, by name) */
    struct Item { int32_t layer; std::string name; Job* j; const KeptE* k; SliceE* sl; };
    std::vector<Item> items;
    for (Job& j : jobs) items.push_back({ j.e->layer < 0 ? -1 : j.e->layer, out_name(j.name), &j, nullptr, nullptr });
    for (const KeptE& k : kept)
        items.push_back({ k.e->layer < 0 ? -1 : k.e->layer, out_name(k.f->str(k.e->name)), nullptr, &k, nullptr });
    for (SliceE& sl : slices) items.push_back({ sl.e->layer < 0 ? -1 : sl.e->layer, sl.name, nullptr, nullptr, &sl });   /* P108 */
    {
        std::map<std::string, int> names;
        for (const Item& it : items)
            if (names[it.name]++) {
                RAD_ERR("'%s' would be written twice (made, kept or sliced)", it.name.c_str());
                w.abort();
                return 2;
            }
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        return std::tie(a.layer, a.name) < std::tie(b.layer, b.name);
    });
    std::vector<std::pair<const KeptE*, int64_t>> kept_idx;
    for (Item& it : items) {
        RadWriter::Weight ww;
        ww.name = it.name;
        if (it.j) {
            Job& j = *it.j;
            ww.quantizer = j.rule->rule->quantizer;
            ww.options = j.rule->rule->options_text();
            ww.enc = j.enc;
            ww.rank = j.e->rank;
            for (uint32_t k = 0; k < RAD_MAX_RANK; ++k) ww.shape[k] = j.e->shape[k];
            ww.layer = j.e->layer;
            ww.expert = -1;
            ww.slot = 0;
            j.idx = w.add_weight(ww);
            if (j.idx < 0) { w.abort(); return 1; }
            continue;
        }
        if (it.sl) {   /* tp8 loop P108: a slice -- the source's encoding and provenance, the sliced extent */
            const RadFileEntry& e = *it.sl->e;
            RadFile& sf = *it.sl->f;
            ww.quantizer = sf.str(e.quantizer);
            ww.options = sf.str(e.options);
            ww.enc = sf.encoding(e);
            ww.rank = e.rank;
            for (uint32_t k = 0; k < RAD_MAX_RANK; ++k) ww.shape[k] = e.shape[k];
            ww.shape[it.sl->axis == 'c' ? 1 : 0] /= it.sl->n;
            ww.layer = e.layer;
            ww.expert = -1;
            ww.slot = e.slot;
            it.sl->idx = w.add_weight(ww);
            if (it.sl->idx < 0) { w.abort(); return 1; }
            continue;
        }
        const RadFileEntry& e = *it.k->e;
        RadFile& kf = *it.k->f;
        ww.quantizer = kf.str(e.quantizer);
        ww.options = kf.str(e.options);
        ww.enc = kf.encoding(e);
        ww.rank = e.rank;
        for (uint32_t k = 0; k < RAD_MAX_RANK; ++k) ww.shape[k] = e.shape[k];
        ww.layer = e.layer;
        ww.expert = -1;
        ww.slot = e.slot;
        const int64_t idx = w.add_weight(ww);
        if (idx < 0) { w.abort(); return 1; }
        kept_idx.push_back({ it.k, idx });
    }
    if (w.seal() < 0) { w.abort(); return 1; }
    int64_t written = 0, kept_bytes = 0;
    /* the kept entries' planes, byte for byte */
    for (const auto& [kk, idx] : kept_idx) {
        const RadFileEntry* e = kk->e;
        RadFile& kf = *kk->f;
        const std::string& keep_path = *kk->path;
        const RadEncoding& ke = kf.encoding(*e);
        for (int k = 0; k < ke.n_planes; ++k) {
            const RadFilePlane& p = kf.plane(*e, k);
            if (w.plane_bytes(idx, k) != (int64_t)p.bytes) {
                RAD_ERR("--keep %s: '%s' plane %d holds %lld bytes, and its encoding here %lld", keep_path.c_str(), kf.str(e->name),
                        k, (long long)p.bytes, (long long)w.plane_bytes(idx, k));
                w.abort();
                return 1;
            }
            if (w.write_plane(idx, k, 0, kf.data(p), (int64_t)p.bytes) < 0) { w.abort(); return 1; }
            kept_bytes += (int64_t)p.bytes;
        }
        std::printf("  %-52s %-22s kept from %s, %11lld bytes\n", out_name(kf.str(e->name)).c_str(), enc_text(ke).c_str(),
                    basename_of(keep_path).c_str(), (long long)e->bytes);
    }
    /* tp8 loop P108 (lever SLC): the slices' planes, byte for byte -- a row slice is one run of each plane's rows, a column
     * slice each plane row's run of whole elements; both must cut whole blocks on whole bytes, else refused */
    int64_t slice_bytes = 0;
    for (const SliceE& sl : slices) {
        const RadFileEntry& e = *sl.e;
        RadFile& sf = *sl.f;
        const RadEncoding& se = sf.encoding(e);
        int64_t R = 0, C = 0;
        rad_enc_view(e.rank, e.shape, &R, &C);
        /* the view axis cut: rows of the [R, C] view for 'r' at rank >= 2; its columns for 'c' and for a rank-1 entry */
        const bool cols = sl.axis == 'c' || e.rank == 1;
        const int64_t X = cols ? C : R, x0 = X / sl.n * sl.k, x1 = X / sl.n * (sl.k + 1);
        std::vector<uint8_t> buf;
        for (int k = 0; k < se.n_planes; ++k) {
            const RadEncPlane& pl = se.plane[k];
            const RadFilePlane& p = sf.plane(e, k);
            const uint8_t* src = static_cast<const uint8_t*>(sf.data(p));
            const int64_t want = w.plane_bytes(sl.idx, k);
            int64_t pr = 0, pc = 0;
            rad_enc_plane_dims(&pl, R, C, &pr, &pc);
            const int64_t rb = rad_enc_row_bytes(pl.dtype, pc);
            const char* why = nullptr;
            buf.clear();
            if (pl.kind == RAD_PLANE_TABLE) {
                if ((int64_t)p.bytes != want) why = "a table plane of another size";
                else buf.assign(src, src + p.bytes);
            } else if (!cols) {
                const int64_t b = pl.block[0] > 0 ? pl.block[0] : R;
                if (x0 % b || x1 % b) why = "a row cut inside a block";
                else if ((x1 - x0) / b * rb != want) why = "a row run of another size";
                else buf.assign(src + x0 / b * rb, src + x1 / b * rb);
            } else {
                const int64_t b = pl.block[1] > 0 ? pl.block[1] : C;
                const int64_t bits = (int64_t)rad_dtype_bits(pl.dtype);
                const int64_t c0 = x0 / b, c1 = x1 / b;
                const int64_t ob = c0 * bits / 8, sb = rad_enc_row_bytes(pl.dtype, c1 - c0);
                if (x0 % b || x1 % b) why = "a column cut inside a block";
                else if ((c0 * bits) % 8 || ((c1 - c0) * bits) % 8 || sb * 8 != (c1 - c0) * bits) why = "a column cut off a byte";
                else if (pr * sb != want) why = "a column run of another size";
                else {
                    buf.resize((size_t)(pr * sb));
                    for (int64_t r = 0; r < pr; ++r) std::memcpy(buf.data() + r * sb, src + r * rb + ob, (size_t)sb);
                }
            }
            if (why) {
                RAD_ERR("--slice: '%s' plane %d ('%s'): %s", sl.name.c_str(), k, pl.role, why);
                w.abort();
                return 1;
            }
            if (w.write_plane(sl.idx, k, 0, buf.data(), (int64_t)buf.size()) < 0) { w.abort(); return 1; }
            slice_bytes += (int64_t)buf.size();
        }
        std::printf("  %-52s %-22s slice %d of %d (%s) of %s, %11lld bytes\n", sl.name.c_str(), enc_text(se).c_str(), sl.k, sl.n,
                    cols ? "columns" : "rows", sf.str(e.name), (long long)want_bytes_of(w, sl.idx, se.n_planes));
    }
    for (Job& j : jobs) {
        const CompiledRule& c = *j.rule;
        const RadEncoding& se = f.encoding(*j.e);
        /* every plane of the source (one for a plain float; a quantised entry's codes / scales under --requant) */
        const void* sd[RAD_ENC_MAX_PLANES] = {};
        for (int k = 0; k < se.n_planes && k < RAD_ENC_MAX_PLANES; ++k) sd[k] = f.data(f.plane(*j.e, k));
        EncodedView sv;
        enc_view(se, j.qw.rows, j.qw.cols, sd, &sv);
        const int64_t C = j.qw.cols;
        double num = 0, den = 0;
        bool decodes = true;
        std::vector<float> dec;
        QuantIo io;
        io.read = [&](int64_t r0, int64_t n, float* o, std::string* why) {
            return enc_decode_rows(sv, r0, n, o, why);
        };
        io.write = [&](int k, int64_t off, const void* data, int64_t bytes) {
            return w.write_plane(j.idx, k, off, data, bytes);
        };
        io.band = [&](int64_t, int64_t n, const float* ref, const void* const* pd) {
            if (!decodes) return;
            EncodedView v;
            std::string why;
            enc_view(j.enc, n, C, pd, &v);
            dec.resize((size_t)(n * C));
            if (enc_decode_rows(v, 0, n, dec.data(), &why) != RAD_OK) {
                RAD_WARN("'%s': nothing decodes what %s wrote (%s); its error is not reported", j.name.c_str(),
                         c.q->name, why.c_str());
                decodes = false;
                return;
            }
            for (int64_t i = 0; i < n * C; ++i) {
                const double d = (double)ref[(size_t)i] - dec[(size_t)i], x = ref[(size_t)i];
                num += d * d;
                den += x * x;
            }
        };
        std::string why;
        const int st = quantise_weight(*c.q, c.params.data(), (int)c.params.size(), j.qw, j.enc, kQuantBandBytes, io,
                                       &why);
        if (st != RAD_OK) {
            RAD_ERR("'%s': %s", j.name.c_str(), why.c_str());
            w.abort();
            return 1;
        }
        j.err = decodes && den > 0 ? std::sqrt(num / den) : -1;
        j.bytes = 0;
        for (int k = 0; k < j.enc.n_planes; ++k) j.bytes += w.plane_bytes(j.idx, k);
        written += j.bytes;
        std::printf("  %-52s %-22s -> %-40s %11lld -> %11lld bytes  rel %.3e  (%s)\n", out_name(j.name).c_str(),
                    enc_text(se).c_str(), enc_text(j.enc).c_str(), (long long)j.e->bytes, (long long)j.bytes, j.err,
                    c.q->name);
    }
    if (w.finish() < 0) return 1;
    double worst = 0;
    for (const Job& j : jobs) worst = std::max(worst, j.err);
    std::printf("rad-sidecar: %s: %zu entries of %s, %lld -> %lld bytes of planes (%.3f), worst rel error %.3e; "
                "%lld declined (left in the container)%s\n", out.c_str(), jobs.size(), basename_of(in).c_str(),
                (long long)src_bytes, (long long)written, src_bytes ? (double)written / (double)src_bytes : 0.0, worst,
                (long long)declined,
                (kept.empty() ? std::string() : fmt("; %zu entries kept from %s (%lld bytes of planes)", kept.size(),
                                                     kept_names.c_str(), (long long)kept_bytes)).c_str());
    if (!slices.empty())
        std::printf("rad-sidecar: %zu slice(s) '<name>@s<k>of<n><r|c>' beside the container's entries, %lld bytes of planes "
                    "(tp8 loop P108)\n", slices.size(), (long long)slice_bytes);
    return 0;
}
