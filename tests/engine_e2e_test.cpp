/* engine_e2e_test.cpp -- the engine end to end on the CPU: the radiance binary serving tiny
 * synthetic checkpoints (tests/tiny_model.h) on the host backend.
 *
 * libref computes every row on its own, with no reduction whose order depends on how many rows a
 * step carries. On it, how a request is scheduled must not change one bit of its logits: the
 * chunks its prompt is split into, the sequences batched beside it, a preemption that recomputes
 * it, a prefix-cache hit that resumes it from a linear-state checkpoint, or the speculative window
 * its tokens are verified in. A card cannot offer that (split-K depends on M), so these invariants
 * are only checkable here. The one path difference is a gated delta net's: its decode recurrence
 * and its chunked prefill round differently, so a decoded token replayed by prefill (preemption
 * mid-decode) agrees within rounding, not to the bit.
 *
 * Two instruments, both through the real binary in a child process:
 *   - KL mode (core/kld.h). `--kld-record` writes every scored position's log-probabilities, and
 *     two recordings of one corpus are compared byte for byte. `--kld-ref` scores a run whose
 *     arithmetic legitimately differs (two ranks, libavx) against a tolerance.
 *   - HTTP on loopback. The server binds port 0 and the test reads the bound port from its log;
 *     requests go to llama-server's native /completion with token-id prompts and return_tokens.
 *
 * Every child gets ROCR_VISIBLE_DEVICES=99, so a machine with a card still runs the host backend.
 */
#include "rad_test.h"
#include "tiny_golden.h"
#include "tiny_model.h"

#include "mm/media.h"
#include "server/oai.h"
#include "format/radfile.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

using json = nlohmann::json;

namespace {

/* ------------------------------------------------------------------ the children */

/* The host backend with a fixed device size, and OpenMP that sleeps between parallel regions, so
 * concurrent test binaries do not starve each other. */
std::vector<std::string> engine_env(const std::vector<std::string>& more = {}) {
    std::vector<std::string> e = { "ROCR_VISIBLE_DEVICES=99", "RADIANCE_HOST_VRAM_MIB=512",
                                   "OMP_WAIT_POLICY=passive", "OMP_NUM_THREADS=2",
                                   std::string("RADIANCE_HOME=") + RAD_E2E_HOME,
                                   /* VRAM audit 26.11. (74e4dc2b, lever VEF): a KV token cap below --max-model-len stops the start
                                    * unless this is set; the pool-size searches here (small_device) start capped on purpose --
                                    * pp_e2e's harness took it in 5ca3432e (tp8 loop D151, DECODE round 122) */
                                   "RADIANCE_KV_CAP_SHORT_OK=1" };
    e.insert(e.end(), more.begin(), more.end());
    return e;
}

/* libref alone unless the arguments name other libraries. An op resolving to a reference library
 * is refused without the debug flag, so it is passed whenever libref is loaded; a list without
 * libref runs as a deployment does, and the gate holds it to that. */
std::vector<std::string> engine_argv(const std::string& model,
                                     const std::vector<std::string>& args) {
    std::vector<std::string> a = { RAD_E2E_SERVER, "--model", model };
    bool kernels = false, ref = true;
    for (size_t i = 0; i < args.size(); ++i)
        if (args[i] == "--kernels") {
            kernels = true;
            ref = i + 1 < args.size() && args[i + 1].find("libref") != std::string::npos;
        }
    if (!kernels) { a.push_back("--kernels"); a.push_back("libref"); }
    if (ref) a.push_back("--debug-accept-reference-kernels");
    a.insert(a.end(), args.begin(), args.end());
    return a;
}

/* As a deployment runs: the arguments as given, so a reference library serves nothing. */
std::vector<std::string> serving_argv(const std::string& model,
                                      const std::vector<std::string>& args) {
    std::vector<std::string> a = { RAD_E2E_SERVER, "--model", model };
    a.insert(a.end(), args.begin(), args.end());
    return a;
}

/* The shape the preemption cases run in: four sequences of at most 512 tokens, 256 a step. Their
 * small KV pool comes from a small device, whose size small_device() finds. --prefill-interleave 0
 * pins the schedule these cases are sized for: the bring-up default auto:1 follows measured step
 * times, so on a loaded host the four sequences may never overlap enough to preempt. */
std::vector<std::string> small_pool_args() {
    return { "--max-num-seqs", "4", "--max-num-batched-tokens", "256", "--max-model-len", "512",
             "--prefill-interleave", "0" };
}
std::vector<std::string> device_env(int device_mib) {
    return { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(device_mib) };
}

/* The KV pool a startup report states ("kv cache ... a card: N tokens"), or -1. */
int64_t pool_tokens(const std::string& log) {
    static const std::string kTag = " a card: ";
    const size_t at = log.rfind(kTag);
    return at == std::string::npos ? -1 : std::atoll(log.c_str() + at + kTag.size());
}

/* A device size, in MiB, whose KV pool lies in [lo, hi): at least the longest request, fewer
 * tokens than the requests reach together. `probe(mib)` starts the engine on a device of that size
 * and returns its pool, or -1 when it does not start; bisection finds the smallest size with a
 * pool of at least `lo`, or, with `largest`, the largest with fewer than `hi`. The largest suits
 * decoding, where a smaller pool preempts again and again and each preemption recomputes a whole
 * request; a prefill-only run finishes its documents quickly and needs the smallest to preempt at
 * all. Found rather than fixed because the budget's reserves and rounding decide what a size leaves
 * the cache; a change to them then fails here, by name, instead of quietly running a case that no
 * longer preempts. 0, with `why`, when no size gives such a pool. */
int small_device(const std::function<int64_t(int)>& probe, int64_t lo, int64_t hi, bool largest,
                 int64_t* pool, std::string* why) {
    std::map<int, int64_t> seen;
    auto pool_at = [&](int mib) {
        auto it = seen.find(mib);
        return it != seen.end() ? it->second : (seen[mib] = probe(mib));
    };
    const int64_t edge = largest ? hi : lo;
    int a = 64, b = 1024;            /* pool_at(a) < edge <= pool_at(b) */
    if (pool_at(b) < edge || pool_at(a) >= edge) {
        *why = "pools of " + std::to_string(pool_at(a)) + " and " + std::to_string(pool_at(b)) +
               " tokens at " + std::to_string(a) + " and " + std::to_string(b) +
               " MiB do not bracket " + std::to_string(edge);
        return 0;
    }
    while (b - a > 1) {
        const int m = (a + b) / 2;
        if (pool_at(m) >= edge) b = m; else a = m;
    }
    const int mib = largest ? a : b;
    *pool = pool_at(mib);
    if (*pool < lo || *pool >= hi) {
        *why = "the pool steps from " + std::to_string(pool_at(a)) + " tokens at " +
               std::to_string(a) + " MiB to " + std::to_string(pool_at(b)) + " at " +
               std::to_string(b) + ", past the window [" + std::to_string(lo) + ", " +
               std::to_string(hi) + "): the cache's share grows in steps too coarse for this model";
        return 0;
    }
    return mib;
}

struct Ran {
    int status = -1;
    std::string log;
};

Ran radiance(const std::string& model, const std::vector<std::string>& args,
             const std::vector<std::string>& env = {}, int timeout_s = 0) {
    Ran r;
    r.status = tiny::run(engine_argv(model, args), engine_env(env), &r.log, timeout_s);
    return r;
}

uint64_t fnv1a(const std::string& bytes) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : bytes) h = (h ^ c) * 0x100000001b3ull;
    return h;
}

/* The last `n` lines of a child's log, for a failure message. */
std::string tail(const std::string& log, int n = 12) {
    size_t at = log.size();
    for (int i = 0; i <= n && at != std::string::npos && at > 0; ++i) at = log.rfind('\n', at - 1);
    return at == std::string::npos || at >= log.size() ? log : log.substr(at + 1);
}

#define REQUIRE_RAN(r)                                                                  \
    do { if ((r).status != 0) fprintf(stderr, "    child exited %d:\n%s\n", (r).status, \
                                      tail((r).log).c_str());                         \
         REQUIRE_EQ((r).status, 0); } while (0)

/* ------------------------------------------------------------------ the checkpoints */

/* `n` bytes of word salad from a fixed seed: printable, so one byte is one token. */
std::string words(tiny::Rng& r, size_t n) {
    static const char* w[] = { "the", "a", "cat", "dog", "sat", "ran", "on", "under", "mat",
                               "house", "tree", "river", "stone", "light", "dark", "quick",
                               "slow", "red", "blue", "and" };
    std::string s;
    while (s.size() < n) { s += w[r.next() % 20]; s += ' '; }
    s.resize(n);
    return s;
}

/* Every checkpoint and corpus the cases share, written once per process. */
struct World {
    /* RAD_E2E_KEEP keeps the checkpoints for tests/mktinygolden.py, which reads them. */
    tiny::TempDir dir{ "e2e", std::getenv("RAD_E2E_KEEP") != nullptr };
    std::string qwen35, lfm2, gemma4, llama, llama_rad;
    /* llama.rad with its lm head block fp8, and int8 per (row, 128 of K). */
    std::string llama_fp8head, llama_i8head;
    /* The llama as an int4 W4A16 release with zero points (tiny_model.h, write_llama_ct_int4),
     * and its container through the import rule. */
    std::string llama_int4, llama_int4_rad;
    std::string llama_mxfp4;   /* llama's trunk as OCP-MXFP4 */
    /* qwen35 and gemma4 with 4 KiB of KV a token (wider KV heads), for the preemption cases: a MiB
     * of device is then about 256 tokens of pool, fine enough for small_device() to land between
     * one request and four. */
    std::string qwen35_kv, gemma4_kv;
    /* qwen35 with a weaker residual branch (0.33, see tiny_model.h Gains), for the speculation
     * cases: its text on the repetitive prompt repeats n-grams, so prompt lookup drafts and the
     * model accepts some drafts and rejects others, where the default checkpoint's text repeats
     * none and nothing is drafted. */
    std::string qwen35_spec;
    /* Qwen3-ASR: an audio tower over a Qwen3 decoder, served from the checkpoint. */
    std::string qwen3asr;
    /* The 31B's shape at toy sizes (five sliding layers and a global one, a 64-token window) with
     * a DFlash2 drafter on a 64-token window (tiny_model.h: DFlash2), converted as
     * data/recipes/gemma4-31b-dense-bf16-w4a8-df2.recipe converts the 31B: served by gemma4_bf16,
     * the trunk w4a8 and the drafter block fp8. */
    std::string g31, g31_draft, g31_df2;
    /* The same with a 1024-token window, the 31B's own: a snapshot at 512-1023 lies inside it and
     * holds every row from position 0. */
    std::string g31w, g31w_df2;
    std::string corpus;        /* six documents, two sharing a 300-token head; 1820 tokens */
    std::string corpus_short;  /* four documents, 760 tokens */
    std::string corpus_tiny;   /* two documents, 300 tokens, for libref's slow fp8 GEMMs */
    std::string corpus_probe;  /* one 40-token document, for a startup that only reports */
    std::string convert_log;
    bool ok = false;

    World() {
        if (!dir.ok()) return;
        if (std::getenv("RAD_E2E_KEEP"))
            fprintf(stderr, "    checkpoints kept in %s\n", dir.path.c_str());
        qwen35 = dir / "qwen35";
        lfm2 = dir / "lfm2";
        gemma4 = dir / "gemma4";
        llama = dir / "llama";
        llama_rad = dir / "llama.rad";
        llama_fp8head = dir / "llama_fp8head.rad";
        llama_i8head = dir / "llama_i8head.rad";
        llama_int4 = dir / "llama_int4";
        llama_int4_rad = dir / "llama_int4.rad";
        llama_mxfp4 = dir / "llama_mxfp4.rad";
        qwen35_kv = dir / "qwen35_kv";
        gemma4_kv = dir / "gemma4_kv";
        qwen35_spec = dir / "qwen35_spec";
        qwen3asr = dir / "qwen3asr";
        g31 = dir / "g31";
        g31_draft = dir / "g31_draft";
        g31_df2 = dir / "g31_df2.rad";
        g31w = dir / "g31w";
        g31w_df2 = dir / "g31w_df2.rad";
        for (const std::string* d : { &qwen35, &lfm2, &gemma4, &llama, &qwen35_kv, &gemma4_kv,
                                      &qwen35_spec, &qwen3asr, &llama_int4, &g31, &g31_draft, &g31w })
            if (mkdir(d->c_str(), 0755) != 0) return;
        tiny::Qwen35 qkv;
        qkv.head_dim = 128;
        tiny::Qwen35 qspec;
        qspec.branch = 0.33f;
        tiny::Gemma4 gkv;
        gkv.kv_heads = 4;
        gkv.head_dim = 64;
        gkv.global_kv_heads = 2;
        gkv.global_head_dim = 128;
        tiny::Gemma4 g31s;
        g31s.layers = 6;
        g31s.interval = 6;
        g31s.hidden = 256;
        g31s.ffn = 512;
        g31s.heads = 2;
        g31s.head_dim = 128;
        g31s.global_head_dim = 256;
        g31s.window = 64;
        tiny::Gemma4 g31ws = g31s;
        g31ws.window = 1024;
        if (!tiny::write_qwen35(qwen35, {}) || !tiny::write_lfm2(lfm2, {}) ||
            !tiny::write_gemma4(gemma4, {}) || !tiny::write_llama(llama, {}) ||
            !tiny::write_qwen35(qwen35_kv, qkv) || !tiny::write_gemma4(gemma4_kv, gkv) ||
            !tiny::write_qwen35(qwen35_spec, qspec) || !tiny::write_qwen3asr(qwen3asr, {}) ||
            !tiny::write_text(dir / "llama.recipe", tiny::kLlamaFp8Recipe) ||
            !tiny::write_text(dir / "llama_fp8head.recipe",
                              std::string(tiny::kLlamaFp8Recipe) + tiny::kLlamaFp8HeadRule) ||
            !tiny::write_text(dir / "llama_i8head.recipe",
                              std::string(tiny::kLlamaFp8Recipe) + tiny::kLlamaI8HeadRule) ||
            !tiny::write_llama_ct_int4(llama_int4, {}, true) ||
            !tiny::write_text(dir / "llama_int4.recipe", tiny::kInt4ImportRecipe) ||
            !tiny::write_text(dir / "llama_mxfp4.recipe", tiny::kLlamaMxfp4Recipe) ||
            !tiny::write_gemma4(g31, g31s) || !tiny::write_gemma4(g31w, g31ws) ||
            !tiny::write_dflash2(g31_draft, {}))
            return;

        tiny::Rng r(11);
        const std::string head = words(r, 300);
        std::vector<std::string> docs = { head + words(r, 100), head + words(r, 120) };
        for (size_t n : { 150, 220, 280, 350 }) docs.push_back(words(r, n));
        std::vector<std::string> shorts;
        for (size_t n : { 130, 170, 210, 250 }) shorts.push_back(words(r, n));
        corpus = dir / "corpus.jsonl";
        corpus_short = dir / "corpus_short.jsonl";
        corpus_tiny = dir / "corpus_tiny.jsonl";
        corpus_probe = dir / "corpus_probe.jsonl";
        if (!write_corpus(corpus, docs) || !write_corpus(corpus_short, shorts) ||
            !write_corpus(corpus_tiny, { shorts[0], shorts[1] }) ||
            !write_corpus(corpus_probe, { words(r, 40) }))
            return;

        const struct { std::string out; const char* recipe; const std::string* ckpt; }
            kConverts[] = { { llama_rad, "llama.recipe", &llama },
                            { llama_fp8head, "llama_fp8head.recipe", &llama },
                            { llama_i8head, "llama_i8head.recipe", &llama },
                            { llama_int4_rad, "llama_int4.recipe", &llama_int4 },
                            { llama_mxfp4, "llama_mxfp4.recipe", &llama } };
        for (const auto& [out, recipe, ckpt] : kConverts) {
            const int st = tiny::run({ RAD_E2E_CONVERT, *ckpt, "-o", out, "--recipe",
                                       dir / recipe },
                                     engine_env(), &convert_log);
            if (st != 0) {
                fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(convert_log).c_str());
                return;
            }
        }
        std::string recipes = __FILE__;
        recipes = recipes.substr(0, recipes.find_last_of('/')) + "/../data/recipes/";
        /* Checked against libref, which serves it here: a card's library serves none of these
         * toy shapes. */
        for (const auto& [ckpt, out] : { std::pair<std::string, std::string>{ g31, g31_df2 },
                                         std::pair<std::string, std::string>{ g31w, g31w_df2 } }) {
            const int st = tiny::run({ RAD_E2E_CONVERT, ckpt, "--draft-model", g31_draft, "-o", out,
                                       "--recipe", recipes + "gemma4-31b-dense-bf16-w4a8-df2.recipe",
                                       "--set", "quantization_config.quant_method=compressed-tensors",
                                       "--kernels", "libref" },
                                     engine_env(), &convert_log);
            if (st != 0) {
                fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(convert_log).c_str());
                return;
            }
        }
        ok = true;
    }

    static bool write_corpus(const std::string& path, const std::vector<std::string>& docs) {
        std::string body;
        for (size_t i = 0; i < docs.size(); ++i)
            body += json{ { "prompt", docs[i] }, { "source", "d" + std::to_string(i) } }.dump() +
                    "\n";
        return tiny::write_text(path, body);
    }

    /* The reference recording of `model` over `corpus`: one sequence a step, a step of 512
     * tokens. Recorded once and reused by every case that compares with it. */
    std::map<std::string, std::string> refs;
    std::string reference(const std::string& model, const std::string& corp, std::string* log) {
        const std::string key = model + "|" + corp;
        auto it = refs.find(key);
        if (it != refs.end()) return it->second;
        const std::string out = dir / ("ref" + std::to_string(refs.size()));
        Ran r = radiance(model, { "--kld-record", out, "--kld-corpus", corp,
                                  "--max-num-batched-tokens", "512", "--max-num-seqs", "1" });
        *log = r.log;
        if (r.status != 0) return std::string();
        refs[key] = out;
        return out;
    }
};

World& world() {
    static World w;
    return w;
}

/* small_device()'s probe for the KL mode: record the 40-token probe document on a device of `mib`
 * MiB in the preemption shape, each probe into its own directory under `d`, and read the pool from
 * the startup report. */
std::function<int64_t(int)> kl_pool_at(const std::string& model, const tiny::TempDir& d) {
    auto n = std::make_shared<int>(0);
    return [model, &d, n](int mib) -> int64_t {
        std::vector<std::string> a = { "--kld-record", d / ("p" + std::to_string((*n)++)),
                                       "--kld-corpus", world().corpus_probe };
        for (const std::string& s : small_pool_args()) a.push_back(s);
        const Ran r = radiance(model, a, device_env(mib));
        return r.status == 0 ? pool_tokens(r.log) : -1;
    };
}

/* The files of two recordings that hold numbers. The manifest names the run, so it differs. */
bool same_recording(const std::string& a, const std::string& b, std::string* why) {
    for (const char* f : { "tokens.i32", "logp.f16", "top.bin", "rows.f32" }) {
        const std::string x = tiny::read_text(a + "/" + f), y = tiny::read_text(b + "/" + f);
        if (x.empty() || x != y) {
            *why = std::string(f) + (x.empty() ? " is missing or empty" : " differs");
            return false;
        }
    }
    return true;
}

/* Records `model` over `corp` with `args` and requires every number to equal the reference's. */
void check_recording_matches(const std::string& model, const std::string& corp,
                             const std::vector<std::string>& args,
                             const std::vector<std::string>& env = {}, std::string* log = nullptr) {
    World& w = world();
    REQUIRE(w.ok);
    std::string rlog;
    const std::string ref = w.reference(model, corp, &rlog);
    if (ref.empty()) fprintf(stderr, "    reference run:\n%s\n", tail(rlog).c_str());
    REQUIRE(!ref.empty());
    tiny::TempDir out("e2e_rec");
    std::vector<std::string> a = { "--kld-record", out / "rec", "--kld-corpus", corp };
    a.insert(a.end(), args.begin(), args.end());
    Ran r = radiance(model, a, env);
    REQUIRE_RAN(r);
    std::string why;
    const bool same = same_recording(ref, out / "rec", &why);
    if (!same) fprintf(stderr, "    %s\n", why.c_str());
    CHECK(same);
    if (log) *log = r.log;
}

/* Scores `model` against the reference and returns the --kld-out report. */
json score_against_reference(const std::string& model, const std::string& corp,
                             const std::vector<std::string>& args,
                             const std::vector<std::string>& env = {}) {
    World& w = world();
    std::string rlog;
    const std::string ref = w.reference(model, corp, &rlog);
    if (ref.empty()) return json();
    tiny::TempDir out("e2e_kld");
    std::vector<std::string> a = { "--kld-ref", ref, "--kld-out", out / "kld.json" };
    a.insert(a.end(), args.begin(), args.end());
    Ran r = radiance(model, a, env);
    if (r.status != 0) {
        fprintf(stderr, "    child exited %d:\n%s\n", r.status, tail(r.log).c_str());
        return json();
    }
    return json::parse(tiny::read_text(out / "kld.json"), nullptr, false);
}

/* Agreement within rounding: a different summation order or another library's bf16 rounding gives
 * these models a mean KL of 1e-5 to 3e-4 and top-1 agreement of 98% or more. A wrong vocabulary
 * column, row or state gives KL in nats and top-1 near chance. */
void check_within_rounding(const char* what, const json& rep) {
    REQUIRE(rep.is_object() && rep.contains("all"));
    const double mean = rep["all"]["kld"]["mean"].get<double>();
    const double top1 = rep["all"]["top1_agreement"].get<double>();
    fprintf(stderr, "    %s: mean KL %.2g, top-1 %.4f\n", what, mean, top1);
    CHECK(mean < 0.005);
    CHECK(top1 > 0.95);
}

/* The preemptions a KL run reports in its closing line. */
long long preemptions_in(const std::string& log) {
    const size_t at = log.find(" preemption(s)");
    if (at == std::string::npos) return -1;
    size_t b = log.rfind(' ', at - 1);
    return b == std::string::npos ? -1 : std::atoll(log.c_str() + b + 1);
}

/* ------------------------------------------------------------------ the server */

/* A server on a free loopback port. Its output is drained on a thread so it never blocks on a full
 * pipe; start() returns once the transport reports the port it bound. */
struct Server {
    tiny::Child child;
    std::thread drain;
    std::mutex mu;
    std::condition_variable cv;
    std::string log;
    bool eof = false;
    int port = 0;
    bool quiet = false;   /* a start that fails is expected: print nothing */
    bool serving = false; /* serving_argv: no reference library unless the arguments name one */

    bool start(const std::string& model, const std::vector<std::string>& args,
               const std::vector<std::string>& env = {}) {
        std::vector<std::string> a = { "--host", "127.0.0.1", "--port", "0",
                                       "--http-threads", "4" };
        a.insert(a.end(), args.begin(), args.end());
        if (!child.start(serving ? serving_argv(model, a) : engine_argv(model, a), engine_env(env)))
            return false;
        drain = std::thread([this] {
            char buf[4096];
            for (;;) {
                const ssize_t n = ::read(child.fd, buf, sizeof buf);
                if (n < 0 && errno == EINTR) continue;
                std::lock_guard<std::mutex> lk(mu);
                if (n <= 0) { eof = true; cv.notify_all(); return; }
                log.append(buf, (size_t)n);
                cv.notify_all();
            }
        });
        static const std::string kTag = "listening on http://127.0.0.1:";
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return eof || log.find(kTag) != std::string::npos; });
        const size_t at = log.find(kTag);
        if (at != std::string::npos) port = std::atoi(log.c_str() + at + kTag.size());
        if (port <= 0 && !quiet)
            fprintf(stderr, "    the server did not start:\n%s\n", tail(log).c_str());
        return port > 0;
    }

    /* SIGTERM drains and exits 0. The exit status; a second call returns it again. Afterwards
     * output() holds everything the server wrote. */
    int exit_status = -1;
    int stop() {
        if (child.pid <= 0) return exit_status;
        kill(child.pid, SIGTERM);
        if (drain.joinable()) drain.join();
        close(child.fd);
        child.fd = -1;
        std::string rest;
        exit_status = child.wait(&rest);
        return exit_status;
    }

    std::string output() {
        std::lock_guard<std::mutex> lk(mu);
        return log;
    }

    ~Server() {
        if (child.pid > 0) kill(child.pid, SIGKILL);
        if (drain.joinable()) drain.join();
    }
};

/* One request on its own loopback connection, sent and not yet read, so several can be in flight
 * at once. A request that gets no response says why in `why`. */
struct Call {
    int fd = -1;
    std::string why;
    bool fail(const char* what) {
        why = std::string(what) + ": " + std::strerror(errno);
        return false;
    }
    bool send(int port, const char* method, const std::string& path, const std::string& body) {
        fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0) return fail("socket");
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons((uint16_t)port);
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (connect(fd, (sockaddr*)&a, sizeof a) != 0) return fail("connect");
        std::string req = std::string(method) + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n" +
                          "Connection: close\r\nContent-Type: application/json\r\n" +
                          "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        for (size_t off = 0; off < req.size();) {
            const ssize_t n = ::send(fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
            if (n <= 0) return fail("send");
            off += (size_t)n;
        }
        return true;
    }
    /* The status and the body; the server closes the connection after it. */
    int read(std::string* body) {
        std::string raw;
        char buf[16384];
        int err = 0;
        for (;;) {
            const ssize_t n = ::recv(fd, buf, sizeof buf, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) err = errno;
            if (n <= 0) break;
            raw.append(buf, (size_t)n);
        }
        close(fd);
        fd = -1;
        const size_t h = raw.find("\r\n\r\n");
        if (raw.compare(0, 9, "HTTP/1.1 ") != 0 || h == std::string::npos) {
            why = "no response: " + std::to_string(raw.size()) + " byte(s) before the server " +
                  (err ? std::string("reset the connection (") + std::strerror(err) + ")"
                       : std::string("closed it"));
            return -1;
        }
        std::string head = raw.substr(0, h), rest = raw.substr(h + 4);
        for (char& c : head) c = (char)std::tolower((unsigned char)c);
        if (head.find("transfer-encoding: chunked") != std::string::npos) {
            std::string out;
            for (size_t at = 0;;) {
                const size_t eol = rest.find("\r\n", at);
                if (eol == std::string::npos) break;
                const size_t n = std::strtoul(rest.c_str() + at, nullptr, 16);
                if (n == 0) break;
                out += rest.substr(eol + 2, n);
                at = eol + 2 + n + 2;
            }
            rest = out;
        }
        *body = rest;
        return std::atoi(raw.c_str() + 9);
    }
    ~Call() { if (fd >= 0) close(fd); }
};

json post(int port, const std::string& path, const json& body, int* status = nullptr,
          std::string* why = nullptr) {
    Call c;
    std::string out;
    const int st = c.send(port, "POST", path, body.dump()) ? c.read(&out) : -1;
    if (status) *status = st;
    if (why) *why = c.why;
    return json::parse(out, nullptr, false);
}

/* A counter from /metrics, or -1. */
double metric(int port, const std::string& name) {
    Call c;
    std::string out;
    if (!c.send(port, "GET", "/metrics", "") || c.read(&out) != 200) return -1;
    for (size_t at = 0; (at = out.find(name, at)) != std::string::npos; at += name.size()) {
        if (at > 0 && out[at - 1] != '\n') continue;
        const size_t sp = out.find(' ', at);
        if (sp == std::string::npos) return -1;
        const std::string key = out.substr(at, sp - at);
        if (key != name && key.rfind(name + "{", 0) != 0) continue;
        return std::atof(out.c_str() + sp + 1);
    }
    return -1;
}

/* A completion of `n` tokens from token ids: greedy unless `temp` is set, end-of-text ignored so
 * every reply has the same length. */
json completion(const std::vector<int32_t>& prompt, int n, double temp = 0.0, int64_t seed = 0,
                int n_probs = 0) {
    json b = { { "prompt", prompt }, { "n_predict", n }, { "temperature", temp },
               { "ignore_eos", true }, { "return_tokens", true } };
    if (seed) b["seed"] = seed;
    if (n_probs) b["n_probs"] = n_probs;
    return b;
}

std::vector<int32_t> tokens_of(const json& reply) {
    if (!reply.is_object() || !reply.contains("tokens")) return {};
    return reply["tokens"].get<std::vector<int32_t>>();
}

std::string show(const std::vector<int32_t>& t) {
    std::string s;
    for (int32_t v : t) s += std::to_string(v) + " ";
    return s;
}

/* The prompts the HTTP cases send: distinct word salad, as token ids. */
std::vector<int32_t> prompt_ids(uint64_t seed, size_t n) {
    tiny::Rng r(seed);
    return tiny::byte_ids(words(r, n));
}

}  /* namespace */

/* ================================================================== KL mode, qwen35 */

/* The baseline the cases below lean on: the same configuration run twice writes the same numbers.
 * Without it a scheduling-invariance failure could be plain nondeterminism. */
TEST(qwen35_a_rerun_writes_the_same_recording) {
    check_recording_matches(world().qwen35, world().corpus,
                            { "--max-num-batched-tokens", "512", "--max-num-seqs", "1" });
}

/* A smaller prefill chunk splits every document at other positions: the gated delta net's chunked
 * scan restarts mid-tile, the conv window carries across more boundaries and attention reads more
 * of its keys from the paged cache. None of it may change a logit. */
TEST(qwen35_a_smaller_prefill_chunk_changes_no_logit) {
    check_recording_matches(world().qwen35, world().corpus,
                            { "--max-num-batched-tokens", "64", "--max-num-seqs", "1" });
}

/* Under --prefill-span a document alone in the engine is prefilled four checkpoint intervals a
 * step from its second interval on (the startup line and the steps say so), and no logit changes:
 * the engine states the shared budget to the plugin, adds its arena level and plans the wide steps
 * end to end. */
TEST(qwen35_a_prefill_span_changes_no_logit) {
    std::string log;
    check_recording_matches(world().qwen35, world().corpus,
                            { "--max-num-batched-tokens", "256", "--max-num-seqs", "1",
                              "--checkpoint-interval", "64", "--prefill-span", "4" },
                            { "RADIANCE_LOG_STEPS=1" }, &log);
    CHECK(log.find("spans up to 4 intervals from its second interval on; every other step is "
                   "planned at 64 tokens") != std::string::npos);
    CHECK(log.find("prefill n_seq=1 n_tok=256") != std::string::npos);
}

/* Documents batched together share every step's GEMMs and occupy other state slots and KV
 * blocks; each one's logits stay exactly those it gets alone. */
TEST(qwen35_batching_documents_together_changes_no_logit) {
    check_recording_matches(world().qwen35, world().corpus,
                            { "--max-num-batched-tokens", "512", "--max-num-seqs", "4" });
}

/* A KV pool smaller than the documents running at once forces preemption by recompute: the victim's
 * blocks and state slots go back and it is prefilled again from its first token. The recomputed
 * rows must equal the first computation, and the run must actually have preempted. The pool holds
 * the longest document (420 tokens) and less than the first four, admitted together (1190). */
TEST(qwen35_preemption_by_recompute_changes_no_logit) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_probe");
    int64_t pool = 0;
    std::string why;
    const int mib = small_device(kl_pool_at(w.qwen35_kv, d), 420, 420 + 400 + 150 + 220, false,
                                 &pool, &why);
    if (!mib) fprintf(stderr, "    no small pool: %s\n", why.c_str());
    REQUIRE(mib > 0);
    std::string log;
    check_recording_matches(w.qwen35_kv, w.corpus, small_pool_args(), device_env(mib), &log);
    const long long n = preemptions_in(log);
    if (n <= 0)
        fprintf(stderr, "    %d MiB, a pool of %lld tokens, preempted %lld times\n%s\n", mib,
                (long long)pool, n, tail(log, 40).c_str());
    CHECK(n > 0);
}

/* A document longer than the whole KV pool could never be admitted: admission takes only a chunk
 * the pool can hold, so it would wait at the head of the queue forever. The run is refused before
 * anything is scored, naming the document's length and the pool's. Bounded by a timeout, so the
 * wedge it guards against fails the case instead of hanging it. */
TEST(a_kl_document_longer_than_the_kv_pool_is_refused_up_front) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_probe");
    int64_t pool = 0;
    std::string why;
    /* The largest pool shorter than the longest document of the short corpus (250 tokens). */
    const int mib = small_device(kl_pool_at(w.qwen35_kv, d), 1, 250, true, &pool, &why);
    if (!mib) fprintf(stderr, "    no pool shorter than the document: %s\n", why.c_str());
    REQUIRE(mib > 0);
    std::vector<std::string> a = { "--kld-record", d / "rec", "--kld-corpus", w.corpus_short };
    for (const std::string& s : small_pool_args()) a.push_back(s);
    const Ran r = radiance(w.qwen35_kv, a, device_env(mib), 120);
    const std::string want =
        "document 3 is 250 tokens and the KV pool holds " + std::to_string(pool);
    if (r.status == 0 || r.status == 124 || !has(r.log, want))
        fprintf(stderr, "    %d MiB, a pool of %lld tokens: exited %d\n%s\n", mib, (long long)pool,
                r.status, tail(r.log, 20).c_str());
    CHECK(r.status != 0);
    CHECK(r.status != 124);
    CHECK(has(r.log, want));
    CHECK(!has(r.log, "document 2 is"));   /* 210 tokens: it fits, and is not named */
}

/* A checkpoint served directly whose quantization_config is a tool's form the import does not
 * read keeps the tool's descriptor, which no plugin claims: the refusal says why, naming the
 * form, not only that no plugin claims the quantisation. */
TEST(a_checkpoint_in_a_quantisation_the_import_refuses_says_why) {
    tiny::TempDir d("e2e_unread");
    REQUIRE(d.ok());
    REQUIRE(tiny::write_qwen35(d.path, {}));
    json c = json::parse(tiny::read_text(d / "config.json"));
    c["quantization_config"] = {
        { "quant_method", "compressed-tensors" }, { "format", "int-quantized" },
        { "config_groups", { { "group_0", { { "format", "int-quantized" },
                                            { "weights", { { "num_bits", 8 }, { "type", "int" } } } } } } } };
    REQUIRE(tiny::write_text(d / "config.json", c.dump(2)));
    const Ran r = radiance(d.path, {}, {}, 120);
    if (r.status == 0 || !has(r.log, "int-quantized"))
        fprintf(stderr, "    exited %d:\n%s\n", r.status, tail(r.log, 20).c_str());
    CHECK(r.status != 0);
    CHECK(r.status != 124);
    CHECK(has(r.log, "quantisation 'compressed-tensors' cannot be imported"));
    CHECK(has(r.log, "config group 'group_0' is in the format 'int-quantized'"));
}

/* A checkpoint store larger than the host memory left is refused at startup by name, with its size
 * and the flag that sets it, rather than pinned into reclaim. Bounded by a timeout: a server that
 * came up would listen until it. */
TEST(a_checkpoint_store_the_host_cannot_hold_is_refused_at_startup) {
    World& w = world();
    REQUIRE(w.ok);
    const Ran r = radiance(w.qwen35, { "--host", "127.0.0.1", "--port", "0",
                                       "--checkpoint-slots", "1000000000" }, {}, 120);
    const bool named = has(r.log, "checkpoint slots: 1000000000 linear-state snapshot(s) of ") &&
                       has(r.log, "Lower --checkpoint-slots");
    if (r.status == 0 || r.status == 124 || !named)
        fprintf(stderr, "    exited %d:\n%s\n", r.status, tail(r.log, 20).c_str());
    CHECK(r.status != 0);
    CHECK(r.status != 124);
    CHECK(named);
}

/* --attn-prefill-fp8 is a permission an exact kernel also satisfies. The host libraries have no
 * e4m3 attention, so asked for it the start is refused by the flag's name instead of serving the
 * exact form under it. */
TEST(an_attention_fp8_mode_no_kernel_takes_is_refused_at_startup) {
    World& w = world();
    REQUIRE(w.ok);
    const Ran r = radiance(w.qwen35, { "--host", "127.0.0.1", "--port", "0",
                                       "--attn-prefill-fp8", "both" }, {}, 120);
    const bool named = has(r.log, "not starting: --attn-prefill-fp8 both, but no attention kernel");
    if (r.status == 0 || r.status == 124 || !named)
        fprintf(stderr, "    exited %d:\n%s\n", r.status, tail(r.log, 20).c_str());
    CHECK(r.status != 0);
    CHECK(r.status != 124);
    CHECK(named);
}

/* The row split of a prefill's attention is a graph only a plugin that declares it can build, so
 * a plugin that does not (qwen35 here) is refused by the flag's name instead of serving the head
 * split under it. */
TEST(an_attention_row_split_no_plugin_serves_is_refused_at_startup) {
    World& w = world();
    REQUIRE(w.ok);
    const Ran r = radiance(w.qwen35, { "--host", "127.0.0.1", "--port", "0", "--tp", "2",
                                       "--tp-attn-split", "rows" },
                           { "RADIANCE_HOST_DEVICES=2" }, 120);
    const bool named = has(r.log, "--tp-attn-split rows: the '") &&
                       has(r.log, "plugin does not split attention by rows");
    if (r.status == 0 || r.status == 124 || !named)
        fprintf(stderr, "    exited %d:\n%s\n", r.status, tail(r.log, 20).c_str());
    CHECK(r.status != 0);
    CHECK(r.status != 124);
    CHECK(named);
}

/* --draft-coupling's answers before any request: a value other than off/on is refused by the flag
 * parse, and a model whose drafter has no per-round draw to couple is refused at bringup. The same
 * model with the flag off is the control: it starts, so the refusals are the flag's and not the
 * fixture's. */
TEST(the_coupling_flag_refuses_what_it_cannot_serve_at_startup) {
    World& w = world();
    REQUIRE(w.ok);
    /* qwen35's tiny checkpoint declares no draft head: no chain to couple. The spechub
     * kernels are loaded beside libref, so the refusal is the drafter's shape and not a missing
     * coupling kernel. */
    const Ran on = radiance(w.qwen35, { "--kernels", "libref,spechub", "--draft-coupling", "on" },
                            {}, 120);
    const std::string want = "--draft-coupling on requires a linear draft chain (a serial head or "
                             "a block drafter with a coupled walk, depth > 0)";
    if (on.status == 0 || on.status == 124 || !has(on.log, want))
        fprintf(stderr, "    --draft-coupling on exited %d:\n%s\n", on.status,
                tail(on.log, 20).c_str());
    CHECK(on.status != 0);
    CHECK(on.status != 124);
    CHECK(has(on.log, want));
    CHECK(has(on.log, "declares drafter '(none)'"));

    /* The reference gate is not relaxed: with a production library for the model's ops and the
     * spechub library beside it on a machine with no card, the only coupled row left is the host
     * oracle, and the start must be refused naming the coupled op. */
    if (::access(RAD_E2E_HOME "/kernels/libavx.so", R_OK) == 0) {
        std::string gate_log;
        const int gate = tiny::run(serving_argv(w.qwen35, { "--kernels", "libavx,spechub",
                                                            "--draft-coupling", "on" }),
                                   engine_env({}), &gate_log, 120);
        const std::string gate_ref = "1 declared op(s) resolve only to a reference implementation "
                                     "(spechub)";
        if (gate == 0 || gate == 124 || !has(gate_log, gate_ref) ||
            !has(gate_log, "1 distinct op(s): mtp_couple_verify"))
            fprintf(stderr, "    serving start exited %d:\n%s\n", gate,
                    tail(gate_log, 20).c_str());
        CHECK(gate != 0);
        CHECK(gate != 124);
        CHECK(has(gate_log, gate_ref));
        CHECK(has(gate_log, "distinct op(s): mtp_couple_verify"));
    }

    const Ran typo = radiance(w.qwen35, { "--draft-coupling", "yes" }, {}, 120);
    const std::string refused = "--draft-coupling takes off or on, not 'yes'";
    if (typo.status == 0 || typo.status == 124 || !has(typo.log, refused))
        fprintf(stderr, "    --draft-coupling yes exited %d:\n%s\n", typo.status,
                tail(typo.log, 20).c_str());
    CHECK(typo.status != 0);
    CHECK(typo.status != 124);
    CHECK(has(typo.log, refused));

    /* --debug-graph runs declare and plan and exits, so it is a start, not a serve. */
    const Ran off = radiance(w.qwen35, { "--debug-graph", "--draft-coupling", "off" }, {}, 120);
    if (off.status != 0)
        fprintf(stderr, "    --draft-coupling off exited %d:\n%s\n", off.status,
                tail(off.log, 20).c_str());
    CHECK_EQ(off.status, 0);
    CHECK(!has(off.log, "MTP coupled LIVE"));
}

/* Two ranks split heads, the FFN and the vocabulary, and sum partial products in an all-reduce,
 * so the rounding differs from one rank's; anything more than rounding is a wrong column or row
 * (a rank's logits read at another rank's vocabulary offset score near chance). */
TEST(qwen35_two_ranks_agree_with_one_within_rounding) {
    REQUIRE(world().ok);
    check_within_rounding("qwen35 at two ranks", score_against_reference(
        world().qwen35, world().corpus,
        { "--tp", "2", "--max-num-batched-tokens", "512", "--max-num-seqs", "1" },
        { "RADIANCE_HOST_DEVICES=2" }));
}

/* ================================================================== runtime LoRA */

/* A PEFT adapter over the qwen35 checkpoint on every linear runtime LoRA follows (the gated
 * attention, the delta net's in_proj_qkv, in_proj_z and out_proj, the MLP), and the checkpoint with
 * it merged in. Written once, by the first case that needs them. */
const std::vector<std::string> kLoraTargets = { "q_proj",      "k_proj",    "v_proj",
                                                "o_proj",      "in_proj_qkv", "in_proj_z",
                                                "out_proj",    "gate_proj", "up_proj",
                                                "down_proj" };
struct LoraWorld {
    tiny::TempDir dir{ "e2e_lora" };
    std::string adapter, merged;
    bool ok = false;
    LoraWorld() {
        if (!dir.ok() || !world().ok) return;
        adapter = dir / "adapter";
        merged = dir / "merged";
        ok = tiny::write_lora(adapter, world().qwen35, kLoraTargets, 8, 16.0, 21, 0.25f, merged);
    }
};
LoraWorld& lora_world() {
    static LoraWorld l;
    return l;
}

/* `mixed` against two recordings of the same corpus, document by document: those whose source
 * starts with `prefix` must be `a`'s rows byte for byte, the others `b`'s. */
bool spliced_recording_matches(const std::string& mixed, const std::string& a,
                               const std::string& b, const std::string& prefix, std::string* why) {
    const json m = json::parse(tiny::read_text(mixed + "/kld.json"), nullptr, false);
    if (!m.is_object() || !m.contains("docs")) { *why = "no manifest"; return false; }
    if (tiny::read_text(mixed + "/tokens.i32") != tiny::read_text(a + "/tokens.i32")) {
        *why = "tokens.i32 differs";
        return false;
    }
    const int64_t n_vocab = m["n_vocab"].get<int64_t>(), top = m["top"].get<int64_t>();
    const std::pair<const char*, int64_t> files[] = {
        { "logp.f16", n_vocab * 2 }, { "top.bin", top * 8 }, { "rows.f32", 8 } };
    for (const auto& [f, row_bytes] : files) {
        const std::string x = tiny::read_text(mixed + "/" + f);
        const std::string ya = tiny::read_text(a + "/" + f), yb = tiny::read_text(b + "/" + f);
        if (x.empty() || x.size() != ya.size() || x.size() != yb.size()) {
            *why = std::string(f) + " is missing or of another size";
            return false;
        }
        for (const json& d : m["docs"]) {
            const std::string src = d["source"].get<std::string>();
            const int64_t row0 = d["row0"].get<int64_t>();
            const int64_t rows = d["tokens"].get<int64_t>() - 1 - d["score_from"].get<int64_t>();
            const std::string& want = src.rfind(prefix, 0) == 0 ? ya : yb;
            const size_t at = (size_t)(row0 * row_bytes), len = (size_t)(rows * row_bytes);
            if (x.compare(at, len, want, at, len) != 0) {
                *why = std::string(f) + ": document " + src + " is not " +
                       (&want == &ya ? "the adapter" : "the base") + " recording's";
                return false;
            }
        }
    }
    return true;
}

/* The adapter served at runtime scores as the merged checkpoint does, within rounding, at one rank
 * and at two (where row-parallel GEMMs carry the delta through their all-reduce); the base model
 * against the same reference is well outside it, so a delta that went missing fails here. */
TEST(runtime_lora_scores_as_the_merged_checkpoint_does) {
    World& w = world();
    LoraWorld& L = lora_world();
    REQUIRE(L.ok);
    tiny::TempDir d("e2e_lora_ref");
    const std::string ref = d / "merged";
    const std::vector<std::string> one = { "--max-num-batched-tokens", "512", "--max-num-seqs", "1" };
    std::vector<std::string> rec = { "--kld-record", ref, "--kld-corpus", w.corpus_short };
    rec.insert(rec.end(), one.begin(), one.end());
    const Ran merged = radiance(L.merged, rec);
    REQUIRE_RAN(merged);
    auto score = [&](const std::vector<std::string>& args, const std::vector<std::string>& env) {
        tiny::TempDir o("e2e_lora_kld");
        std::vector<std::string> a = { "--kld-ref", ref, "--kld-out", o / "kld.json" };
        a.insert(a.end(), one.begin(), one.end());
        a.insert(a.end(), args.begin(), args.end());
        const Ran r = radiance(w.qwen35, a, env);
        if (r.status != 0) {
            fprintf(stderr, "    child exited %d:\n%s\n", r.status, tail(r.log).c_str());
            return json();
        }
        return json::parse(tiny::read_text(o / "kld.json"), nullptr, false);
    };
    const std::vector<std::string> ad = { "--lora", "ad=" + L.adapter, "--kld-lora", "ad" };
    check_within_rounding("runtime LoRA against the merged checkpoint", score(ad, {}));
    std::vector<std::string> tp2 = { "--tp", "2" };
    tp2.insert(tp2.end(), ad.begin(), ad.end());
    check_within_rounding("runtime LoRA at two ranks against the merged checkpoint",
                          score(tp2, { "RADIANCE_HOST_DEVICES=2" }));
#if defined(__x86_64__)
    /* libavx alone serves the adapter ops too, as it serves every other op. */
    if (::access(RAD_E2E_HOME "/kernels/libavx.so", R_OK) == 0) {
        std::vector<std::string> avx = { "--kernels", "libavx" };
        avx.insert(avx.end(), ad.begin(), ad.end());
        check_within_rounding("runtime LoRA on libavx against the merged checkpoint",
                              score(avx, {}));
    }
#endif
    const json base = score({}, {});
    REQUIRE(base.is_object() && base.contains("all"));
    const double kl = base["all"]["kld"]["mean"].get<double>();
    fprintf(stderr, "    the base against the merged checkpoint: mean KL %.2g\n", kl);
    CHECK(kl > 0.05);
}

/* An MXFP4 trunk: its GEMM's `group` is the weight's 32-wide exponent block, while the
 * activation it reads is scaled per 128, and the adapter's shrink reads that activation at the
 * activation's grid. Against the merged checkpoint, the adapter takes the container from the
 * adapter's whole effect down to the MXFP4 rounding, on libref and on libavx. (The tiny llama's
 * MXFP4 container declares at one rank only.) */
TEST(runtime_lora_reads_an_mxfp4_trunks_activation_at_its_own_grid) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_lora_mx");
    const std::string adapter = d / "adapter", merged = d / "merged", ref = d / "ref";
    const std::vector<std::string> targets = { "q_proj", "k_proj", "v_proj", "o_proj",
                                               "gate_proj", "up_proj", "down_proj" };
    REQUIRE(tiny::write_lora(adapter, w.llama, targets, 8, 16.0, 23, 0.25f, merged));
    const std::vector<std::string> one = { "--max-num-batched-tokens", "512", "--max-num-seqs", "1" };
    std::vector<std::string> rec = { "--kld-record", ref, "--kld-corpus", w.corpus_short };
    rec.insert(rec.end(), one.begin(), one.end());
    const Ran recorded = radiance(merged, rec);
    REQUIRE_RAN(recorded);
    auto score = [&](const std::vector<std::string>& args, const std::vector<std::string>& env) {
        tiny::TempDir o("e2e_lora_mx_kld");
        std::vector<std::string> a = { "--kld-ref", ref, "--kld-out", o / "kld.json" };
        a.insert(a.end(), one.begin(), one.end());
        a.insert(a.end(), args.begin(), args.end());
        const Ran r = radiance(w.llama_mxfp4, a, env);
        if (r.status != 0) {
            fprintf(stderr, "    child exited %d:\n%s\n", r.status, tail(r.log).c_str());
            return -1.0;
        }
        const json j = json::parse(tiny::read_text(o / "kld.json"), nullptr, false);
        return j.is_object() && j.contains("all") ? j["all"]["kld"]["mean"].get<double>() : -1.0;
    };
    const double base = score({}, {});
    fprintf(stderr, "    the MXFP4 base against the merged checkpoint: mean KL %.3g\n", base);
    REQUIRE(base > 0.05);
    const std::vector<std::string> ad = { "--lora", "ad=" + adapter, "--kld-lora", "ad" };
    struct Arm { const char* what; std::vector<std::string> args, env; };
    std::vector<Arm> arms = { { "libref", ad, {} } };
#if defined(__x86_64__)
    if (::access(RAD_E2E_HOME "/kernels/libavx.so", R_OK) == 0) {
        std::vector<std::string> avx = { "--kernels", "libavx" };
        avx.insert(avx.end(), ad.begin(), ad.end());
        arms.push_back({ "libavx", avx, {} });
    }
#endif
    for (const Arm& a : arms) {
        const double kl = score(a.args, a.env);
        fprintf(stderr, "    the MXFP4 container with the adapter, %s: mean KL %.3g\n", a.what, kl);
        CHECK(kl >= 0);
        CHECK(kl < base / 4);
    }
}

/* Off is off: without --lora or --max-loras the declared graph names no adapter op, buffer or
 * declined GEMM, and with an adapter it is the same graph plus the adapter ops and their buffers
 * over the same weights. */
TEST(runtime_lora_off_declares_no_adapter_op) {
    World& w = world();
    LoraWorld& L = lora_world();
    REQUIRE(L.ok);
    const Ran off = radiance(w.qwen35, { "--debug-graph" });
    const Ran on = radiance(w.qwen35, { "--debug-graph", "--lora", "ad=" + L.adapter });
    REQUIRE_RAN(off);
    REQUIRE_RAN(on);
    /* The adapter ops, their buffers (`lora.<weight>.a`, `lora.t.r16.lane0`) and a declined fused
     * GEMM's reason; a path may well contain "lora". */
    for (const char* needle : { "lora_shrink", "lora_expand", "lora.", "runtime-LoRA" }) {
        if (has(off.log, needle)) fprintf(stderr, "    the default graph names '%s'\n", needle);
        CHECK(!has(off.log, needle));
    }
    auto counts = [](const std::string& log, long long* ops, long long* weights,
                     long long* buffers) {
        const size_t at = log.find("declare: ");
        return at != std::string::npos &&
               std::sscanf(log.c_str() + at, "declare: %lld ops, %lld weights, %lld buffers", ops,
                           weights, buffers) == 3;
    };
    long long o0 = 0, w0 = 0, b0 = 0, o1 = 0, w1 = 0, b1 = 0;
    REQUIRE(counts(off.log, &o0, &w0, &b0));
    REQUIRE(counts(on.log, &o1, &w1, &b1));
    CHECK_EQ(w1, w0);
    CHECK(o1 > o0 && (o1 - o0) % 2 == 0);
    CHECK(b1 > b0);
    CHECK(has(on.log, "lora_shrink"));
}

/* Base rows are exact: documents run as the base with the adapter loaded are byte for byte what an
 * engine without adapters writes. Mixed steps are exact: with one document through the adapter
 * and the rest as the base, batched four at a time, every document's rows equal those of the run
 * that served all documents its way. */
TEST(runtime_lora_base_rows_and_mixed_steps_are_exact) {
    World& w = world();
    LoraWorld& L = lora_world();
    REQUIRE(L.ok);
    tiny::TempDir d("e2e_lora_mix");
    auto record = [&](const char* name, const std::vector<std::string>& args) {
        std::vector<std::string> a = { "--kld-record", d / name, "--kld-corpus", w.corpus_short,
                                       "--max-num-batched-tokens", "512", "--max-num-seqs", "4" };
        a.insert(a.end(), args.begin(), args.end());
        const Ran r = radiance(w.qwen35, a);
        if (r.status != 0) fprintf(stderr, "    %s exited %d:\n%s\n", name, r.status,
                                   tail(r.log).c_str());
        return r.status == 0;
    };
    const std::string lora = "ad=" + L.adapter;
    REQUIRE(record("off", {}));
    REQUIRE(record("base", { "--lora", lora }));
    REQUIRE(record("adapter", { "--lora", lora, "--kld-lora", "ad" }));
    REQUIRE(record("mixed", { "--lora", lora, "--kld-lora", "ad", "--kld-lora-sources", "d1" }));
    std::string why;
    const bool base_exact = same_recording(d / "off", d / "base", &why);
    if (!base_exact) fprintf(stderr, "    base with the adapter loaded: %s\n", why.c_str());
    CHECK(base_exact);
    CHECK(!same_recording(d / "off", d / "adapter", &why));
    const bool mixed_exact = spliced_recording_matches(d / "mixed", d / "adapter", d / "off",
                                                       "d1", &why);
    if (!mixed_exact) fprintf(stderr, "    mixed steps: %s\n", why.c_str());
    CHECK(mixed_exact);
}

/* What would serve an adapter that cannot land, or one no request could reach, is refused at
 * startup by name: a target module the trunk does not have (or has only as the vocabulary head),
 * and an adapter that has the served model's own name. */
TEST(runtime_lora_refuses_targets_it_cannot_serve_at_startup) {
    World& w = world();
    LoraWorld& L = lora_world();
    REQUIRE(L.ok);
    tiny::TempDir d("e2e_lora_no");
    const std::string lora = "ad=" + L.adapter;
    const struct { const char* targets; const char* why; } kCases[] = {
        { "q_proj,qq_proj", "the target module 'qq_proj' is no trunk linear" },
        { "q_proj,lm_head", "the target module 'lm_head' is no trunk linear" },
    };
    int k = 0;
    for (const auto& c : kCases) {
        const Ran r = radiance(w.qwen35, { "--lora", lora, "--lora-target-modules", c.targets,
                                           "--kld-record", d / ("r" + std::to_string(k++)),
                                           "--kld-corpus", w.corpus_probe }, {}, 120);
        if (r.status == 0 || !has(r.log, c.why))
            fprintf(stderr, "    %s: exited %d:\n%s\n", c.targets, r.status, tail(r.log).c_str());
        CHECK(r.status != 0);
        CHECK(has(r.log, c.why));
    }
    const Ran s = radiance(w.qwen35, { "--served-model-name", "ad", "--lora", lora,
                                       "--host", "127.0.0.1", "--port", "0" }, {}, 120);
    if (s.status == 0 || !has(s.log, "the served model's own name"))
        fprintf(stderr, "    served as 'ad': exited %d:\n%s\n", s.status, tail(s.log).c_str());
    CHECK(s.status != 0);
    CHECK(has(s.log, "has the served model's own name"));
}

/* ================================================================== against transformers */

/* Each family's forward pass against transformers' own, run in float32 over the same weights
 * (tests/tiny_golden.h, from tests/mktinygolden.py): the gated delta net with its query scale and
 * (1 + w) norms, the gated and partial-rotary attention, LFM2's convolutions, Gemma 4's sliding and
 * K-equals-V global layers, soft cap and layer scalars. bf16 activations put this engine within
 * about 0.08 of transformers' log-probabilities; a wrong rotary width, window or epsilon moves
 * them by 0.5 or more and changes the top token at a tenth of the positions. So at every position
 * the top token must agree, unless transformers' own top two are within the bound, and the
 * log-probability of an agreed token must be within 0.2. */
TEST(each_family_computes_what_transformers_computes) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_gold");
    REQUIRE(World::write_corpus(d / "corpus.jsonl", { kTinyGoldPrompt }));
    for (const TinyGold& g : kTinyGold) {
        const std::string family = g.family;
        const std::string model = family == "qwen35" ? w.qwen35
                                : family == "lfm2"   ? w.lfm2
                                                     : w.gemma4;
        const uint64_t h = fnv1a(tiny::read_text(model + "/model.safetensors"));
        if (h != g.weights_fnv)
            fprintf(stderr, "    %s: the checkpoint is not the one the golden was made from; "
                            "regenerate tests/tiny_golden.h with tests/mktinygolden.py\n",
                    g.family);
        REQUIRE_EQ(h, g.weights_fnv);
        const std::string out = d / family;
        Ran r = radiance(model, { "--kld-record", out, "--kld-corpus", d / "corpus.jsonl" });
        REQUIRE_RAN(r);
        const std::string top = tiny::read_text(out + "/top.bin");
        struct Top { int32_t id; float lp; };
        const size_t row = 16 * sizeof(Top);
        REQUIRE_EQ(top.size(), (size_t)(kTinyGoldPositions - 1) * row);
        int bad = 0;
        double worst = 0;
        for (int p = 0; p + 1 < kTinyGoldPositions; ++p) {
            Top t;
            std::memcpy(&t, top.data() + (size_t)p * row, sizeof t);
            if (t.id == g.id[p][0]) {
                worst = std::max(worst, (double)std::fabs(t.lp - g.logp[p][0]));
                bad += std::fabs(t.lp - g.logp[p][0]) > 0.2f;
                continue;
            }
            /* A near tie in transformers' own ranking may fall either way. */
            float lp_mine = -1e30f;
            for (int k = 0; k < kTinyGoldTop; ++k) if (g.id[p][k] == t.id) lp_mine = g.logp[p][k];
            if (g.logp[p][0] - lp_mine > 0.2f) {
                ++bad;
                fprintf(stderr, "    %s at %d: top token %d, transformers' is %d\n", g.family, p,
                        t.id, g.id[p][0]);
            }
        }
        if (bad || worst > 0.2)
            fprintf(stderr, "    %s: %d position(s) off, largest log-probability gap %g\n",
                    g.family, bad, worst);
        CHECK_EQ(bad, 0);
    }
}

/* ================================================================== KL mode, other families */

/* LFM2's short convolutions keep a rolling window of conv_L_cache - 1 inputs per sequence: a
 * chunk boundary or a different slot must hand it over exactly. */
TEST(lfm2_chunking_and_batching_change_no_logit) {
    check_recording_matches(world().lfm2, world().corpus_short,
                            { "--max-num-batched-tokens", "64", "--max-num-seqs", "1" });
    check_recording_matches(world().lfm2, world().corpus_short,
                            { "--max-num-batched-tokens", "512", "--max-num-seqs", "4" });
}

/* Gemma 4's sliding layers attend over a 32-token window, which every document crosses, and its
 * global layers read V from K at a wider head. */
TEST(gemma4_chunking_and_batching_change_no_logit) {
    check_recording_matches(world().gemma4, world().corpus_short,
                            { "--max-num-batched-tokens", "64", "--max-num-seqs", "1" });
    check_recording_matches(world().gemma4, world().corpus_short,
                            { "--max-num-batched-tokens", "512", "--max-num-seqs", "4" });
}

/* GPTQ for the Gemma 4 31B's w4a8 container, end to end on the tiny Gemma 4 (shaped like the 31B):
 * arch/gemma4's calibration tap records the trunk's Hessians from the bf16 checkpoint at --tp 2,
 * where o_proj's and down's inputs are split and each rank writes its block; rad-convert makes the
 * container with the two shipped recipes, round to nearest and GPTQ; and on documents the Hessians
 * never saw, the GPTQ one is more than three times closer to the bf16 model (5.8 times here). A
 * Hessian under another name or of another width is refused, and the weight rounds to nearest,
 * said on stderr. With the ranks' blocks swapped, the codes fit the wrong inputs and GPTQ is only
 * 2.2 times closer. */
TEST(gemma4_s_calibration_tap_gives_gptq_a_container_closer_to_bf16_than_rounding) {
    REQUIRE(world().ok);
    World& w = world();
    const tiny::Gemma4 s;
    tiny::TempDir d("e2e_g4calib");
    const std::string grams = d / "grams";
    REQUIRE(::mkdir(grams.c_str(), 0755) == 0);
    const Ran tap = radiance(w.gemma4, { "--tp", "2", "--kld-record", d / "tap", "--kld-corpus",
                                         w.corpus, "--max-num-batched-tokens", "512",
                                         "--max-num-seqs", "1" },
                             { "RADIANCE_HOST_DEVICES=2", "RADIANCE_CALIB_DIR=" + grams,
                               "RADIANCE_CALIB_TOKENS=1000" });
    if (tap.status != 0) fprintf(stderr, "    the tap exited %d:\n%s\n", tap.status, tail(tap.log).c_str());
    REQUIRE_EQ(tap.status, 0);
    /* Rank 0 writes q|k|v's and gate|up's inputs whole; each rank its half of o_proj's (the heads)
     * and of down's (the FFN). A global layer's heads are wider. */
    auto expect = [&](int rank, const std::string& what, int64_t k) {
        const std::string f = grams + "/gram.r" + std::to_string(rank) + "." + what + ".bin";
        std::error_code ec;
        const auto n = std::filesystem::file_size(f, ec);
        if (ec || (int64_t)n != 32 + k * k * 4)
            fprintf(stderr, "    %s: %s, expected %lld bytes\n", f.c_str(),
                    ec ? "missing" : std::to_string(n).c_str(), (long long)(32 + k * k * 4));
        CHECK(!ec && (int64_t)n == 32 + k * k * 4);
    };
    for (int64_t l = 0; l < s.layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const int64_t hd = (l + 1) % s.interval == 0 ? s.global_head_dim : s.head_dim;
        expect(0, b + "attn_qkv", s.hidden);
        expect(0, b + "ffn_gate_up", s.hidden);
        for (int rank : { 0, 1 }) {
            expect(rank, b + "attn_o.part", s.heads * hd / 2);
            expect(rank, b + "ffn_down.part", s.ffn / 2);
        }
    }

    auto convert = [&](const char* recipe, const std::string& out, std::string* log) {
        const int st = tiny::run({ RAD_E2E_CONVERT, w.gemma4, "-o", out, "--recipe",
                                   std::string(RAD_E2E_RECIPES "/") + recipe, "--set",
                                   "quantization_config.quant_method=compressed-tensors",
                                   "--kernels", "libref" },
                                 engine_env({ "CALIB=" + grams }), log);
        if (st != 0) fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(*log).c_str());
        return st;
    };
    std::string rlog, glog;
    REQUIRE_EQ(convert("gemma4-31b-dense-bf16-w4a8-df2.recipe", d / "rtn.rad", &rlog), 0);
    REQUIRE_EQ(convert("gemma4-31b-dense-bf16-w4a8g-df2.recipe", d / "gptq.rad", &glog), 0);
    /* Every trunk linear of every layer fitted to its Hessian, none rounded to nearest. */
    size_t fitted = 0;
    for (size_t at = glog.find("GPTQ quantises"); at != std::string::npos;
         at = glog.find("GPTQ quantises", at + 1))
        ++fitted;
    CHECK_EQ(fitted, (size_t)(4 * s.layers));
    CHECK(glog.find("rounding it to nearest") == std::string::npos);

    std::string ref_log;
    const std::string ref = w.reference(w.gemma4, w.corpus_short, &ref_log);
    REQUIRE(!ref.empty());
    auto kl = [&](const std::string& rad) {
        tiny::TempDir o("e2e_g4calib_kld");
        const Ran r = radiance(rad, { "--kld-ref", ref, "--kld-out", o / "kld.json",
                                      "--max-num-batched-tokens", "512", "--max-num-seqs", "1" });
        if (r.status != 0) fprintf(stderr, "    child exited %d:\n%s\n", r.status, tail(r.log).c_str());
        const json rep = json::parse(tiny::read_text(o / "kld.json"), nullptr, false);
        return rep.is_object() && rep.contains("all") ? rep["all"]["kld"]["mean"].get<double>()
                                                      : -1.0;
    };
    const double rtn = kl(d / "rtn.rad"), gptq = kl(d / "gptq.rad");
    fprintf(stderr, "    mean KL against the bf16 model: round to nearest %.4g, GPTQ %.4g\n", rtn,
            gptq);
    REQUIRE(rtn > 0.0 && gptq > 0.0);
    CHECK(gptq * 3.0 < rtn);
}

/* A container rad-convert made block fp8 (llama_dense_fp8): the fp8 activation quantisers and
 * GEMMs are per row too, so the invariants hold through them. */
TEST(llama_fp8_container_chunking_and_batching_change_no_logit) {
    REQUIRE(world().ok);
    check_recording_matches(world().llama_rad, world().corpus_tiny,
                            { "--max-num-batched-tokens", "64", "--max-num-seqs", "1" });
    check_recording_matches(world().llama_rad, world().corpus_tiny,
                            { "--max-num-batched-tokens", "512", "--max-num-seqs", "4" });
}

/* libavx alone, with no libref loaded and no leave to run reference kernels, against libref alone,
 * for every family: the whole-model form of rad-avx-check, through the selection a CPU-only server
 * makes. An op libavx lacks leaves a hole and the server does not start. The build makes libavx on
 * every x86-64 and on no other machine. */
TEST(libavx_alone_serves_every_family_within_rounding_of_libref) {
#if defined(__x86_64__)
    NEED_ARTIFACT(RAD_E2E_HOME "/kernels/libavx.so");
#else
    SKIP("libavx is x86-64 only");
#endif
    REQUIRE(world().ok);
    World& w = world();
    const struct { const char* name; const std::string* model; const std::string* corpus; }
        kRuns[] = { { "qwen35 on libavx", &w.qwen35, &w.corpus },
                    { "lfm2 on libavx", &w.lfm2, &w.corpus_short },
                    { "gemma4 on libavx", &w.gemma4, &w.corpus_short },
                    { "llama_fp8 on libavx", &w.llama_rad, &w.corpus_tiny },
                    { "qwen3asr's decoder on libavx", &w.qwen3asr, &w.corpus_short } };
    for (const auto& run : kRuns)
        check_within_rounding(run.name, score_against_reference(
            *run.model, *run.corpus,
            { "--kernels", "libavx", "--max-num-batched-tokens", "512",
              "--max-num-seqs", "1" }));
}

/* A 16 kHz mono 16-bit WAV of `n` samples: two tones, so every mel band the tower reads carries
 * something. */
std::string wav16(int64_t n) {
    std::string d;
    for (int64_t i = 0; i < n; ++i) {
        const double t = (double)i / 16000.0;
        const double v = 0.4 * std::sin(2.0 * M_PI * 440.0 * t) + 0.2 * std::sin(2.0 * M_PI * 2500.0 * t);
        const int16_t x = (int16_t)std::lround(v * 32767.0);
        d.push_back((char)(x & 0xff));
        d.push_back((char)((x >> 8) & 0xff));
    }
    auto u32 = [](uint32_t v) {
        std::string b;
        for (int i = 0; i < 4; ++i) b.push_back((char)((v >> (8 * i)) & 0xff));
        return b;
    };
    auto u16 = [](uint16_t v) { return std::string{ (char)(v & 0xff), (char)(v >> 8) }; };
    return "RIFF" + u32((uint32_t)(36 + d.size())) + "WAVEfmt " + u32(16) + u16(1) + u16(1) +
           u32(16000) + u32(32000) + u16(2) + u16(16) + "data" + u32((uint32_t)d.size()) + d;
}

/* POST /v1/audio/transcriptions as OpenAI's client sends it: multipart/form-data. */
json transcribe(int port, const std::string& wav, int* status) {
    const std::string b = "e2eBoundary";
    std::string body = "--" + b + "\r\nContent-Disposition: form-data; name=\"file\"; "
                       "filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n" + wav + "\r\n";
    for (const auto& [k, v] : { std::pair<const char*, const char*>{ "language", "en" },
                                { "response_format", "verbose_json" } })
        body += "--" + b + "\r\nContent-Disposition: form-data; name=\"" + k + "\"\r\n\r\n" + v +
                "\r\n";
    body += "--" + b + "--\r\n";
    Call c;
    c.fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    *status = -1;
    if (c.fd < 0 || connect(c.fd, (sockaddr*)&a, sizeof a) != 0) return json();
    const std::string req = "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                            "Connection: close\r\nContent-Type: multipart/form-data; boundary=" +
                            b + "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" +
                            body;
    for (size_t off = 0; off < req.size();) {
        const ssize_t n = ::send(c.fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
        if (n <= 0) return json();
        off += (size_t)n;
    }
    std::string out;
    *status = c.read(&out);
    return json::parse(out, nullptr, false);
}

/* The tiny Qwen3-ASR tower computed apart from both kernel libraries, in double, from its
 * checkpoint and the features the engine staged (`pix`, [frames, mels]): each second convolved on
 * its own (a whole one staged as 104 frames, its last four alignment), the 1 x f3 projection,
 * positions restarting every second, pre-norm layers attending in blocks of 104 rows, the final
 * norm and the projector. The [rows, hidden] rows the decoder's placeholders take. */
std::vector<double> qwen3asr_tower(const std::string& dir, const tiny::Qwen3Asr& s,
                                   const std::vector<float>& pix) {
    std::map<std::string, std::vector<double>> W;
    for (const tiny::Tensor& t : tiny::read_safetensors(dir + "/model.safetensors")) {
        std::vector<double>& v = W[t.name];
        v.resize(t.bytes.size() / 2);
        for (size_t i = 0; i < v.size(); ++i) {
            uint16_t u;
            std::memcpy(&u, t.bytes.data() + 2 * i, 2);
            v[i] = rad_bf16_to_f32(u);
        }
    }
    auto w = [&](const std::string& n) -> const std::vector<double>& { return W.at(n); };
    auto gelu = [](double x) { return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))); };
    const int64_t C = s.a_channels, A = s.a_dim, nm = s.mels, H = s.hidden;
    /* x [ci][mel][t] -> [co][mel'][t'], 3x3, stride 2, pad 1, gelu. */
    auto conv = [&](const std::vector<double>& x, int64_t ci, int64_t hm, int64_t wt,
                    const std::string& name, int64_t* ho, int64_t* wo) {
        *ho = (hm - 1) / 2 + 1;
        *wo = (wt - 1) / 2 + 1;
        const std::vector<double>& k = w(name + ".weight");
        const std::vector<double>& b = w(name + ".bias");
        std::vector<double> y((size_t)(C * *ho * *wo));
        for (int64_t co = 0; co < C; ++co)
            for (int64_t i = 0; i < *ho; ++i)
                for (int64_t j = 0; j < *wo; ++j) {
                    double acc = b[(size_t)co];
                    for (int64_t c = 0; c < ci; ++c)
                        for (int64_t di = 0; di < 3; ++di)
                            for (int64_t dj = 0; dj < 3; ++dj) {
                                const int64_t r = 2 * i - 1 + di, q = 2 * j - 1 + dj;
                                if (r < 0 || r >= hm || q < 0 || q >= wt) continue;
                                acc += k[(size_t)(((co * ci + c) * 3 + di) * 3 + dj)] *
                                       x[(size_t)((c * hm + r) * wt + q)];
                            }
                    y[(size_t)((co * *ho + i) * *wo + j)] = gelu(acc);
                }
        return y;
    };
    auto rows_of = [](int64_t L) {
        for (int i = 0; i < 3; ++i) L = L > 0 ? (L - 1) / 2 + 1 : 0;
        return L;
    };
    const int64_t frames = (int64_t)pix.size() / nm;
    std::vector<double> x;
    const std::string T = "model.audio_tower.";
    for (int64_t at = 0; at < frames;) {
        const int64_t L = frames - at >= 104 ? 100 : frames - at;
        std::vector<double> in((size_t)(nm * 100), 0.0);
        for (int64_t t = 0; t < L; ++t)
            for (int64_t m = 0; m < nm; ++m) in[(size_t)(m * 100 + t)] = pix[(size_t)((at + t) * nm + m)];
        at += L == 100 ? 104 : L;
        int64_t h1, w1, h2, w2, h3, w3;
        const std::vector<double> y1 = conv(in, 1, nm, 100, T + "conv2d1", &h1, &w1);
        const std::vector<double> y2 = conv(y1, C, h1, w1, T + "conv2d2", &h2, &w2);
        const std::vector<double> y3 = conv(y2, C, h2, w2, T + "conv2d3", &h3, &w3);
        const int64_t keep = L == 100 ? w3 : rows_of(L);
        const std::vector<double>& wo = w(T + "conv_out.weight");
        for (int64_t r = 0; r < keep; ++r)
            for (int64_t o = 0; o < A; ++o) {
                double acc = 0.0;
                for (int64_t c = 0; c < C; ++c)
                    for (int64_t f = 0; f < h3; ++f)
                        acc += wo[(size_t)(o * C * h3 + c * h3 + f)] * y3[(size_t)((c * h3 + f) * w3 + r)];
                const int64_t i = o % (A / 2);
                const double inv = std::exp(-(double)i * std::log(10000.0) / (double)(A / 2 - 1));
                acc += o < A / 2 ? std::sin((double)r * inv) : std::cos((double)r * inv);
                x.push_back(acc);
            }
    }
    const int64_t R = (int64_t)x.size() / A;
    auto norm = [&](const std::vector<double>& v, int64_t n, const std::string& name) {
        std::vector<double> o(v.size());
        const std::vector<double>& g = w(name + ".weight");
        const std::vector<double>& b = w(name + ".bias");
        for (size_t r = 0; r < v.size() / (size_t)n; ++r) {
            double mu = 0, var = 0;
            for (int64_t i = 0; i < n; ++i) mu += v[r * n + i];
            mu /= (double)n;
            for (int64_t i = 0; i < n; ++i) var += (v[r * n + i] - mu) * (v[r * n + i] - mu);
            var /= (double)n;
            for (int64_t i = 0; i < n; ++i)
                o[r * n + i] = (v[r * n + i] - mu) / std::sqrt(var + 1e-5) * g[(size_t)i] + b[(size_t)i];
        }
        return o;
    };
    auto linear = [&](const std::vector<double>& v, int64_t k, int64_t n, const std::string& name,
                      bool bias, bool act) {
        const std::vector<double>& m = w(name + ".weight");
        std::vector<double> o((v.size() / (size_t)k) * (size_t)n);
        for (size_t r = 0; r < v.size() / (size_t)k; ++r)
            for (int64_t j = 0; j < n; ++j) {
                double acc = bias ? w(name + ".bias")[(size_t)j] : 0.0;
                for (int64_t i = 0; i < k; ++i) acc += m[(size_t)(j * k + i)] * v[r * k + i];
                o[r * n + j] = act ? gelu(acc) : acc;
            }
        return o;
    };
    const int64_t nh = s.a_heads, hd = A / nh;
    for (int64_t l = 0; l < s.a_layers; ++l) {
        const std::string p = T + "layers." + std::to_string(l) + ".";
        const std::vector<double> h = norm(x, A, p + "self_attn_layer_norm");
        const std::vector<double> q = linear(h, A, A, p + "self_attn.q_proj", true, false);
        const std::vector<double> k = linear(h, A, A, p + "self_attn.k_proj", true, false);
        const std::vector<double> v = linear(h, A, A, p + "self_attn.v_proj", true, false);
        std::vector<double> att((size_t)(R * A), 0.0);
        for (int64_t hh = 0; hh < nh; ++hh)
            for (int64_t i = 0; i < R; ++i) {
                const int64_t b0 = i / 104 * 104, b1 = std::min<int64_t>(R, b0 + 104);
                std::vector<double> sc((size_t)(b1 - b0));
                double mx = -1e300;
                for (int64_t j = b0; j < b1; ++j) {
                    double d = 0;
                    for (int64_t e = 0; e < hd; ++e)
                        d += q[(size_t)(i * A + hh * hd + e)] * k[(size_t)(j * A + hh * hd + e)];
                    sc[(size_t)(j - b0)] = d / std::sqrt((double)hd);
                    mx = std::max(mx, sc[(size_t)(j - b0)]);
                }
                double sum = 0;
                for (double& e : sc) sum += (e = std::exp(e - mx));
                for (int64_t j = b0; j < b1; ++j)
                    for (int64_t e = 0; e < hd; ++e)
                        att[(size_t)(i * A + hh * hd + e)] +=
                            sc[(size_t)(j - b0)] / sum * v[(size_t)(j * A + hh * hd + e)];
            }
        const std::vector<double> o = linear(att, A, A, p + "self_attn.out_proj", true, false);
        for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
        const std::vector<double> h2 = norm(x, A, p + "final_layer_norm");
        const std::vector<double> f = linear(h2, A, s.a_ffn, p + "fc1", true, true);
        const std::vector<double> o2 = linear(f, s.a_ffn, A, p + "fc2", true, false);
        for (size_t i = 0; i < x.size(); ++i) x[i] += o2[i];
    }
    const std::vector<double> hn = norm(x, A, T + "ln_post");
    const std::vector<double> p1 = linear(hn, A, A, "model.multi_modal_projector.linear_1", true, true);
    return linear(p1, A, H, "model.multi_modal_projector.linear_2", true, false);
}

/* Rel L2 of bf16 rows against an answer in double. */
double rel_to(const std::string& rows, const std::vector<double>& want) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size() && 2 * i + 1 < rows.size(); ++i) {
        uint16_t u;
        std::memcpy(&u, rows.data() + 2 * i, 2);
        const double d = (double)rad_bf16_to_f32(u) - want[i];
        num += d * d;
        den += want[i] * want[i];
    }
    return rows.size() == 2 * want.size() && den > 0.0 ? std::sqrt(num / den) : 1.0;
}

/* Qwen3-ASR from its checkpoint on libref and on libavx alone, as a CPU-only server runs it: a
 * transcription comes back, both stage the same features, and the encoder's rows
 * (RADIANCE_DEBUG_MM_DUMP) are the tower computed apart in double, within bf16 rounding. A
 * comparison of the two libraries alone passes when both compute the same wrong thing. The clip
 * is 10.45 s: ten whole seconds and a short one, so attention runs in two 104-row blocks and the
 * last second is staged short. The decoder is scored against libref in the case above. */
TEST(qwen3asr_transcribes_on_libavx_alone_as_on_libref) {
#if defined(__x86_64__)
    NEED_ARTIFACT(RAD_E2E_HOME "/kernels/libavx.so");
#else
    SKIP("libavx is x86-64 only");
#endif
    if (!rad::mm::decoder_available()) SKIP("no media decoder in this build");
    REQUIRE(world().ok);
    const std::string wav = wav16(167200);
    std::map<std::string, std::string> pix[2], rows[2];
    for (int k = 0; k < 2; ++k) {
        tiny::TempDir dump("e2e_asr");
        Server srv;
        srv.serving = k == 1;
        REQUIRE(srv.start(world().qwen3asr, { "--kernels", k ? "libavx" : "libref",
                                              "--max-num-seqs", "2" },
                          { "RADIANCE_DEBUG_MM_DUMP=" + dump.path }));
        int status = 0;
        const json j = transcribe(srv.port, wav, &status);
        CHECK_EQ(status, 200);
        if (status != 200) fprintf(stderr, "    %s\n", tail(srv.output()).c_str());
        REQUIRE(j.is_object());
        CHECK(j["text"].is_string());
        CHECK_EQ(j.value("language", ""), std::string("english"));
        CHECK(j["usage"]["input_tokens"].get<int64_t>() > 0);
        CHECK(j["usage"]["output_tokens"].get<int64_t>() > 0);
        CHECK_EQ(srv.stop(), 0);
        for (const auto& e : std::filesystem::directory_iterator(dump.path)) {
            const std::string name = e.path().filename().string();
            const std::string bytes = tiny::read_text(e.path().string());
            if (name.size() > 9 && name.compare(name.size() - 9, 9, ".pix.bf16") == 0)
                pix[k][name] = bytes;
            else if (name.size() > 5 && name.compare(name.size() - 5, 5, ".bf16") == 0)
                rows[k][name] = bytes;
        }
    }
    REQUIRE_EQ(pix[0].size(), (size_t)1);
    CHECK(pix[0] == pix[1]);
    REQUIRE_EQ(rows[0].size(), (size_t)1);
    REQUIRE_EQ(rows[1].size(), (size_t)1);
    const std::string& staged = pix[0].begin()->second;
    std::vector<float> frames(staged.size() / 2);
    for (size_t i = 0; i < frames.size(); ++i) {
        uint16_t u;
        std::memcpy(&u, staged.data() + 2 * i, 2);
        frames[i] = rad_bf16_to_f32(u);
    }
    const tiny::Qwen3Asr shape;
    const std::vector<double> want = qwen3asr_tower(world().qwen3asr, shape, frames);
    CHECK_EQ(want.size() / (size_t)shape.hidden, (size_t)136);
    for (int k = 0; k < 2; ++k) {
        const double rel = rel_to(rows[k].begin()->second, want);
        fprintf(stderr, "    encoder rows on %s against the tower computed apart: rel_l2 %.3g\n",
                k ? "libavx" : "libref", rel);
        CHECK(rel < 2e-2);
    }
}

/* A container whose lm head is block fp8 or int8, served by libavx alone (no libref loaded) and
 * scored against libref alone: both join the head's codes and scale on the host (abi/rad_planes.h)
 * and read it through logits_gemm's joined form, libref as the core's decoder gives it. */
TEST(libavx_alone_serves_a_quantised_head_within_rounding_of_libref) {
#if defined(__x86_64__)
    NEED_ARTIFACT(RAD_E2E_HOME "/kernels/libavx.so");
#else
    SKIP("libavx is x86-64 only");
#endif
    REQUIRE(world().ok);
    World& w = world();
    const struct { const char* name; const std::string* model; } kRuns[] = {
        { "llama, fp8 head, on libavx alone", &w.llama_fp8head },
        { "llama, int8 head, on libavx alone", &w.llama_i8head } };
    for (const auto& run : kRuns)
        check_within_rounding(run.name, score_against_reference(
            *run.model, w.corpus_tiny,
            { "--kernels", "libavx", "--max-num-batched-tokens", "512", "--max-num-seqs", "1" }));
}

/* An int4 W4A16 release with zero points, imported, runs its linears on the 4-bit GEMMs: at or
 * below 64 rows a step the f16 one over its cast input, above that the int8 one over
 * quant_act_i8g's codes. libavx alone agrees with libref within rounding on each: the prefill in
 * 512-row steps, and in 64-row steps against libref's own run in 64-row steps. */
TEST(libavx_alone_serves_an_int4_release_within_rounding_of_libref) {
#if defined(__x86_64__)
    NEED_ARTIFACT(RAD_E2E_HOME "/kernels/libavx.so");
#else
    SKIP("libavx is x86-64 only");
#endif
    REQUIRE(world().ok);
    World& w = world();
    check_within_rounding("int4 llama on libavx alone, steps of 512",
                          score_against_reference(w.llama_int4_rad, w.corpus_tiny,
                                                  { "--kernels", "libavx",
                                                    "--max-num-batched-tokens", "512",
                                                    "--max-num-seqs", "1" }));
    tiny::TempDir d("e2e_int4");
    const std::vector<std::string> step64 = { "--max-num-batched-tokens", "64",
                                              "--max-num-seqs", "1" };
    std::vector<std::string> rec = { "--kld-record", d / "ref64", "--kld-corpus", w.corpus_tiny };
    rec.insert(rec.end(), step64.begin(), step64.end());
    const Ran r_ref = radiance(w.llama_int4_rad, rec);
    REQUIRE_RAN(r_ref);
    std::vector<std::string> sc = { "--kernels", "libavx", "--kld-ref", d / "ref64",
                                    "--kld-out", d / "kld.json" };
    sc.insert(sc.end(), step64.begin(), step64.end());
    const Ran r_avx = radiance(w.llama_int4_rad, sc);
    REQUIRE_RAN(r_avx);
    check_within_rounding("int4 llama on libavx alone, steps of 64",
                          json::parse(tiny::read_text(d / "kld.json"), nullptr, false));
}

/* ================================================================== HTTP */

namespace {

/* A server decoding one token a step, and one verifying up to four prompt-lookup drafts a step;
 * neither caches prefixes, so every request runs cold. */
const std::vector<std::string> kPlain = { "--num-speculative-tokens", "0", "--no-prefix-cache" };
const std::vector<std::string> kSpec = { "--num-speculative-tokens", "4", "--no-prefix-cache" };

int64_t timing(const json& reply, const char* field) {
    return reply.value(json::json_pointer(std::string("/timings/") + field), (int64_t)-1);
}

struct Family {
    const char* name;
    std::string World::*model;
};
const Family kSpecFamilies[] = { { "lfm2", &World::lfm2 }, { "gemma4", &World::gemma4 },
                                 { "qwen35", &World::qwen35_spec } };

const std::vector<int32_t>& repetitive_prompt() {
    static const std::vector<int32_t> p =
        tiny::byte_ids("one two three four one two three four one two three four one two");
    return p;
}

}  /* namespace */

/* Prompt lookup drafts from n-grams the sequence already holds, and the model's own continuation
 * rejects some of them. Verifying a window must give exactly the tokens one-at-a-time greedy
 * decoding gives, and exactly as many: the conv window (lfm2), the sliding window (gemma4) and
 * the recurrent state (qwen35) each roll back what was rejected. */
TEST(speculation_by_prompt_lookup_returns_the_greedy_tokens) {
    REQUIRE(world().ok);
    for (const Family& f : kSpecFamilies) {
        Server plain, spec;
        REQUIRE(plain.start(world().*f.model, kPlain));
        REQUIRE(spec.start(world().*f.model, kSpec));
        int status = 0;
        const json a = post(plain.port, "/completion", completion(repetitive_prompt(), 48));
        const json b = post(spec.port, "/completion", completion(repetitive_prompt(), 48), &status);
        CHECK_EQ(status, 200);
        const std::vector<int32_t> ta = tokens_of(a), tb = tokens_of(b);
        CHECK_EQ(ta.size(), (size_t)48);
        if (ta != tb)
            fprintf(stderr, "    %s plain %s\n    %s spec  %s\n", f.name, show(ta).c_str(), f.name,
                    show(tb).c_str());
        CHECK(ta == tb);
        /* The check means something only when drafts were made and some were wrong. */
        const int64_t drafted = timing(b, "draft_n");
        const int64_t accepted = timing(b, "draft_n_accepted");
        if (!(drafted > accepted && accepted > 0))
            fprintf(stderr, "    %s drafted %lld, accepted %lld\n", f.name, (long long)drafted,
                    (long long)accepted);
        CHECK(drafted > accepted);
        CHECK(accepted > 0);
        CHECK_EQ(plain.stop(), 0);
        CHECK_EQ(spec.stop(), 0);
    }
}

/* Sampling draws each position's random number from (seed, position), so a seeded request repeats
 * exactly, and speculation, which accepts a draft only where the sampler at that coordinate would
 * have drawn it, gives the same tokens as plain decoding. Another seed must give other tokens, or
 * the check is vacuous. Sampled text seldom repeats a long stretch, so prompt lookup's verify gate
 * would hold back most proposals; the drafts come from --debug-draft-oracle instead, the plain
 * run's own continuation with some drafts corrupted, and every one is verified. */
TEST(seeded_sampling_repeats_and_is_unchanged_by_speculation) {
    REQUIRE(world().ok);
    for (const Family& f : kSpecFamilies) {
        Server plain, spec;
        REQUIRE(plain.start(world().*f.model, kPlain));
        const json req = completion(repetitive_prompt(), 64, 0.5, 1234);
        const std::vector<int32_t> a = tokens_of(post(plain.port, "/completion", req));
        const std::vector<int32_t> a2 = tokens_of(post(plain.port, "/completion", req));
        const std::vector<int32_t> other =
            tokens_of(post(plain.port, "/completion",
                           completion(repetitive_prompt(), 64, 0.5, 99)));
        const std::vector<int32_t> greedy =
            tokens_of(post(plain.port, "/completion", completion(repetitive_prompt(), 64)));
        const std::string spec_oracle = world().dir / (std::string("oracle-") + f.name);
        std::string ids;
        for (int32_t t : a) ids += std::to_string(t) + " ";
        REQUIRE(tiny::write_text(spec_oracle, ids));
        std::vector<std::string> args = kSpec;
        args.insert(args.end(), { "--debug-draft-oracle", spec_oracle });
        REQUIRE(spec.start(world().*f.model, args));
        int status = 0;
        const json sb = post(spec.port, "/completion", req, &status);
        CHECK_EQ(status, 200);
        const std::vector<int32_t> b = tokens_of(sb);
        CHECK_EQ(a.size(), (size_t)64);
        CHECK(a == a2);
        if (a != b) fprintf(stderr, "    %s plain %s\n    %s spec  %s\n", f.name, show(a).c_str(),
                            f.name, show(b).c_str());
        CHECK(a == b);
        CHECK(a != other);
        CHECK(a != greedy);
        /* Prompt lookup verifies a proposal only when it pays at the measured step cost
         * (sched/lookup.h), and this sampled reply hardly repeats, so whether `spec` verified
         * anything depends on the host's timings. The verify path at this temperature is held to
         * the plain draw through the harness instead, which is always verified: it proposes the
         * plain run's own reply with 30% of the drafts corrupted, so verifies accept and reject. */
        const std::string oracle =
            radtest::tmp_path(std::string("oracle-sampled-") + f.name + ".txt");
        {
            std::string ids;
            for (int32_t t : a) ids += std::to_string(t) + " ";
            FILE* fp = std::fopen(oracle.c_str(), "w");
            REQUIRE(fp != nullptr);
            std::fputs(ids.c_str(), fp);
            std::fclose(fp);
        }
        Server orc;
        REQUIRE(orc.start(world().*f.model, { "--spec-ngram", "4", "--no-prefix-cache",
                                              "--debug-draft-oracle", oracle }));
        const json ob = post(orc.port, "/completion", req);
        CHECK_EQ(orc.stop(), 0);
        if (a != tokens_of(ob)) fprintf(stderr, "    %s plain %s\n    %s oracle %s\n", f.name,
                                        show(a).c_str(), f.name, show(tokens_of(ob)).c_str());
        CHECK(a == tokens_of(ob));
        const int64_t drafted = timing(ob, "draft_n"), accepted = timing(ob, "draft_n_accepted");
        fprintf(stderr, "    %s: harness drafted %lld, accepted %lld (lookup drafted %lld)\n", f.name,
                (long long)drafted, (long long)accepted,
                (long long)std::max<int64_t>(0, timing(sb, "draft_n")));
        CHECK(drafted > accepted);
        CHECK(accepted > 0);
        CHECK_EQ(plain.stop(), 0);
        CHECK_EQ(spec.stop(), 0);
    }
}

/* --spec-ngram K: prompt lookup alone at window K, here with single-token patterns allowed and,
 * in the second arm, the adaptive window cutting each sequence's lookups to its own acceptance.
 * Greedy text must equal one-token-a-step decoding token for token, a seeded draw must repeat
 * its plain run's draw (a lookup draft is a point mass, for which accepting on agreement with the
 * target's draw is the speculative-sampling rule: accept with probability p(x), else a draw from
 * p without x), and the timings must show lookups made, some taken and some not. The code-edit
 * prompt asks for a copy with a rename, the case prompt lookup is for. */
TEST(spec_ngram_alone_returns_the_tokens_plain_decoding_returns) {
    REQUIRE(world().ok);
    const std::vector<int32_t> edit = tiny::byte_ids(
        "Rename total to acc in this function and keep the rest as it is.\n"
        "def add_all(xs):\n    total = 0\n    for x in xs:\n        total = total + x\n"
        "    return total\n\ndef add_all(xs):\n    acc = 0\n    for x in xs:\n");
    const std::vector<std::string> kArms[] = {
        { "--spec-ngram", "4", "--spec-ngram-min", "1", "--no-prefix-cache" },
        { "--spec-ngram", "4", "--draft-window", "adaptive", "--no-prefix-cache" } };
    for (const Family& f : kSpecFamilies) {
        Server plain;
        REQUIRE(plain.start(world().*f.model, kPlain));
        for (const std::vector<std::string>& arm : kArms) {
            Server ng;
            REQUIRE(ng.start(world().*f.model, arm));
            CHECK(has(ng.output(), "speculation: prompt lookup only (--spec-ngram 4)"));
            int64_t drafted = 0, accepted = 0;
            for (const std::vector<int32_t>* p : { &repetitive_prompt(), &edit }) {
                const json a = post(plain.port, "/completion", completion(*p, 48));
                int status = 0;
                const json b = post(ng.port, "/completion", completion(*p, 48), &status);
                CHECK_EQ(status, 200);
                const std::vector<int32_t> ta = tokens_of(a), tb = tokens_of(b);
                CHECK_EQ(ta.size(), (size_t)48);
                if (ta != tb)
                    fprintf(stderr, "    %s %s plain %s\n    ngram %s\n", f.name, arm[3].c_str(),
                            show(ta).c_str(), show(tb).c_str());
                CHECK(ta == tb);
                drafted += std::max<int64_t>(timing(b, "draft_n"), 0);
                accepted += std::max<int64_t>(timing(b, "draft_n_accepted"), 0);
            }
            fprintf(stderr, "    %s %s %s: drafted %lld, accepted %lld\n", f.name, arm[2].c_str(),
                    arm[3].c_str(), (long long)drafted, (long long)accepted);
            CHECK(drafted > accepted);
            CHECK(accepted > 0);

            const json req = completion(repetitive_prompt(), 64, 0.7, 4321);
            const std::vector<int32_t> sa = tokens_of(post(plain.port, "/completion", req));
            const json sb = post(ng.port, "/completion", req);
            if (sa != tokens_of(sb))
                fprintf(stderr, "    %s seeded plain %s\n    ngram %s\n", f.name, show(sa).c_str(),
                        show(tokens_of(sb)).c_str());
            CHECK(sa == tokens_of(sb));
            CHECK_EQ(ng.stop(), 0);
        }
        CHECK_EQ(plain.stop(), 0);
    }
}

/* The verify path with rejections at every depth, on text that never repeats: the harness
 * (--debug-draft-oracle) proposes from the plain run's own continuation with 30% of the
 * drafts corrupted, so a verify accepts 0..4 drafts and rolls back the rest, on each family's
 * recurrent state, conv window and sliding window. Text and logprobs must be the plain run's. */
TEST(verifies_that_reject_at_every_depth_return_the_plain_tokens) {
    REQUIRE(world().ok);
    for (const Family& f : kSpecFamilies) {
        Server plain;
        REQUIRE(plain.start(world().*f.model, kPlain));
        const std::vector<int32_t> p = prompt_ids(77, 50);
        const json a = post(plain.port, "/completion", completion(p, 40, 0.0, 0, 2));
        CHECK_EQ(plain.stop(), 0);
        const std::vector<int32_t> ta = tokens_of(a);
        REQUIRE(ta.size() == 40);
        const std::string oracle = radtest::tmp_path(std::string("oracle-") + f.name + ".txt");
        {
            std::string ids;
            for (int32_t t : ta) ids += std::to_string(t) + " ";
            FILE* fp = std::fopen(oracle.c_str(), "w");
            REQUIRE(fp != nullptr);
            std::fputs(ids.c_str(), fp);
            std::fclose(fp);
        }
        Server ng;
        REQUIRE(ng.start(world().*f.model, { "--spec-ngram", "4", "--no-prefix-cache",
                                             "--debug-draft-oracle", oracle }));
        const json b = post(ng.port, "/completion", completion(p, 40, 0.0, 0, 2));
        CHECK_EQ(ng.stop(), 0);
        const std::vector<int32_t> tb = tokens_of(b);
        if (ta != tb)
            fprintf(stderr, "    %s plain %s\n    oracle %s\n", f.name, show(ta).c_str(),
                    show(tb).c_str());
        CHECK(ta == tb);
        const int64_t drafted = timing(b, "draft_n"), accepted = timing(b, "draft_n_accepted");
        fprintf(stderr, "    %s: drafted %lld, accepted %lld\n", f.name, (long long)drafted,
                (long long)accepted);
        CHECK(drafted > 2 * accepted);
        CHECK(accepted > 4);
        /* Every emitted token's logprobs are its own row's, verify row or decode row alike. */
        double worst = 0;
        const json& pa = a["completion_probabilities"];
        const json& pb = b["completion_probabilities"];
        REQUIRE(pa.size() == pb.size());
        for (size_t i = 0; i < pa.size(); ++i)
            worst = std::max(worst,
                             std::fabs(pa[i]["top_logprobs"][0]["logprob"].get<double>() -
                                       pb[i]["top_logprobs"][0]["logprob"].get<double>()));
        fprintf(stderr, "    %s: worst |dlogprob| %.3g\n", f.name, worst);
        CHECK(worst < 0.1);
    }
}

/* Four distinct prompts in flight at once, each against its reply alone on a fresh server: every
 * step batches them in other slots and other rows, and with speculation each row's window differs
 * as well. */
TEST(concurrent_requests_return_what_each_returns_alone) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> prompts;
    for (uint64_t i = 0; i < 4; ++i) prompts.push_back(prompt_ids(100 + i, 60 + 37 * i));
    const struct { const char* name; std::string World::*model; const char* n_spec; } kRuns[] = {
        { "qwen35", &World::qwen35, "4" }, { "lfm2", &World::lfm2, "4" },
        { "gemma4", &World::gemma4, "4" } };
    for (const auto& run : kRuns) {
        std::vector<std::vector<int32_t>> alone;
        {
            Server s;
            REQUIRE(s.start(world().*run.model, kPlain));
            for (const auto& p : prompts)
                alone.push_back(tokens_of(post(s.port, "/completion", completion(p, 40))));
            CHECK_EQ(s.stop(), 0);
        }
        Server s;
        REQUIRE(s.start(world().*run.model, { "--num-speculative-tokens", run.n_spec,
                                              "--no-prefix-cache", "--max-num-seqs", "4" }));
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            REQUIRE(calls[i].send(s.port, "POST", "/completion",
                                  completion(prompts[i], 40).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
            CHECK_EQ(t.size(), (size_t)40);
            if (t != alone[(size_t)i])
                fprintf(stderr, "    %s n_spec %s prompt %d\n    alone    %s\n    together %s\n",
                        run.name, run.n_spec, i, show(alone[(size_t)i]).c_str(), show(t).c_str());
            CHECK(t == alone[(size_t)i]);
        }
        CHECK_EQ(s.stop(), 0);
    }
}

/* tp8 loop W23 (the DRAFTER's lever SNW, DRAFTER track round 79): under a split vocabulary (two host ranks)
 * RADIANCE_SAMPLE_NARROW=1 declares a second sampler chain at 2 candidates a rank and runs it for a step whose rows are
 * all top-1 chain rows (temperature 0 under tensor parallel): the served top-k, the gather of the first 2 pairs of each
 * row of its pair plane (a column window, read at the plane's pitch), the merge of world x 2 pairs and the pick over 2.
 * Every token must be the served chain's: greedy requests alone and four at a time, with speculation (verify rows and the
 * drafter's greedy passes) and without; a seeded sampled request and a greedy one asking for logprobs keep the served
 * chain (their replies equal too, the probabilities included); the switch at 1, then 0 and back to 1 in process; a
 * start without the env refuses 1. */
TEST(the_narrow_sampler_chain_returns_the_served_tokens_at_two_ranks) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> prompts;
    for (uint64_t i = 0; i < 4; ++i) prompts.push_back(prompt_ids(230 + i, 40 + 29 * i));
    struct Out {
        std::vector<std::vector<int32_t>> alone, together;
        json sampled, lp, mixed_greedy, mixed_sampled;
    };
    auto run = [&](Server& s) -> Out {   /* CHECK, not REQUIRE: a lambda that returns a value */
        Out o;
        for (const auto& p : prompts) {
            int st = 0;
            o.alone.push_back(tokens_of(post(s.port, "/completion", completion(p, 24), &st)));
            CHECK_EQ(st, 200);
        }
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            CHECK(calls[i].send(s.port, "POST", "/completion", completion(prompts[(size_t)i], 24).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            o.together.push_back(tokens_of(json::parse(body, nullptr, false)));
        }
        o.sampled = post(s.port, "/completion", completion(prompts[1], 24, 0.9, 77));
        o.lp = post(s.port, "/completion", completion(prompts[2], 16, 0.0, 0, 2));
        /* A greedy row beside a sampled one: such a step keeps the served chain, the greedy row its argmax. */
        Call m[2];
        CHECK(m[0].send(s.port, "POST", "/completion", completion(prompts[3], 24).dump()));
        CHECK(m[1].send(s.port, "POST", "/completion", completion(prompts[0], 24, 0.9, 78).dump()));
        std::string b0, b1;
        CHECK_EQ(m[0].read(&b0), 200);
        CHECK_EQ(m[1].read(&b1), 200);
        o.mixed_greedy = json::parse(b0, nullptr, false);
        o.mixed_sampled = json::parse(b1, nullptr, false);
        return o;
    };
    auto same = [&](const Out& a, const Out& b, const std::string& what) {
        for (size_t i = 0; i < prompts.size(); ++i) {
            CHECK_EQ(a.alone[i].size(), (size_t)24);
            if (a.alone[i] != b.alone[i] || a.together[i] != b.together[i])
                fprintf(stderr, "    %s prompt %zu\n    served alone %s\n    alone        %s\n    together     %s\n",
                        what.c_str(), i, show(a.alone[i]).c_str(), show(b.alone[i]).c_str(), show(b.together[i]).c_str());
            CHECK(a.alone[i] == b.alone[i]);
            CHECK(a.together[i] == b.together[i]);
            CHECK(b.together[i] == b.alone[i]);
        }
        CHECK_EQ(tokens_of(a.sampled).size(), (size_t)24);
        CHECK(tokens_of(a.sampled) == tokens_of(b.sampled));
        REQUIRE(a.lp.contains("completion_probabilities"));
        CHECK(a.lp["completion_probabilities"] == b.lp["completion_probabilities"]);
        CHECK(tokens_of(a.lp) == tokens_of(b.lp));
        CHECK(tokens_of(a.mixed_greedy) == tokens_of(b.mixed_greedy));
        CHECK(tokens_of(b.mixed_greedy) == b.alone[3]);
        CHECK(tokens_of(a.mixed_sampled) == tokens_of(b.mixed_sampled));
    };
    auto fn4get = [](Server& s) {
        Call c;
        std::string out;
        CHECK_EQ(c.send(s.port, "GET", "/admin/fn4", "") ? c.read(&out) : -1, 200);
        return json::parse(out, nullptr, false);
    };
    for (const char* n_spec : { "0", "4" }) {
        const std::vector<std::string> args = { "--tp", "2", "--num-speculative-tokens", n_spec, "--no-prefix-cache",
                                                "--max-num-seqs", "4" };
        Out served;
        {
            Server s;
            REQUIRE(s.start(world().qwen35, args, { "RADIANCE_HOST_DEVICES=2" }));
            CHECK(!has(s.output(), "lever SNW"));
            CHECK_EQ(fn4get(s)["switches"].value("sample_narrow", -9), 0);
            int st = 0;
            (void)post(s.port, "/admin/fn4", json{ { "sample_narrow", 1 } }, &st);
            CHECK_EQ(st, 400);
            served = run(s);
            CHECK(!has(s.output(), "lever SNW"));
            CHECK_EQ(s.stop(), 0);
        }
        Server s;
        REQUIRE(s.start(world().qwen35, args, { "RADIANCE_HOST_DEVICES=2", "RADIANCE_SAMPLE_NARROW=1" }));
        CHECK(has(s.output(), "sampler: lever SNW declared"));
        CHECK_EQ(fn4get(s)["switches"].value("sample_narrow", -9), 1);
        const Out on = run(s);
        CHECK(has(s.output(), "lever SNW: first all-top-1 chain issued at 2 candidates a rank"));
        same(served, on, std::string("n_spec ") + n_spec + " sample_narrow 1");
        int st = 0;
        (void)post(s.port, "/admin/fn4", json{ { "sample_narrow", 0 } }, &st);
        CHECK_EQ(st, 200);
        same(served, run(s), std::string("n_spec ") + n_spec + " sample_narrow 0");
        CHECK_EQ(fn4get(s)["switches"].value("sample_narrow", -9), 0);
        (void)post(s.port, "/admin/fn4", json{ { "sample_narrow", 1 } }, &st);
        CHECK_EQ(st, 200);
        same(served, run(s), std::string("n_spec ") + n_spec + " sample_narrow 0 -> 1");
        CHECK_EQ(fn4get(s)["switches"].value("sample_narrow", -9), 1);
        CHECK_EQ(s.stop(), 0);
    }
}

/* qfn-on-ds Q92 (FINDINGS F78): lever AGR (RADIANCE_SCHED_ADMIT_GATE=3) and the step-host timer (RADIANCE_LOG_STEP_HOST=0, a line every
 * step) on a hybrid model with the prefix cache on: four prompts at once return what each returns alone (admission order only, no byte),
 * the start line names the switch, and every planned step prints its host split with the scheduler's part and AGR's counters. */
TEST(agr_and_the_step_host_line_keep_the_text) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> prompts;
    for (uint64_t i = 0; i < 4; ++i) prompts.push_back(prompt_ids(500 + i, 70 + 29 * i));
    std::vector<std::vector<int32_t>> alone;
    {
        Server s;
        REQUIRE(s.start(world().qwen35, kPlain));
        for (const auto& p : prompts) alone.push_back(tokens_of(post(s.port, "/completion", completion(p, 40))));
        CHECK_EQ(s.stop(), 0);
    }
    Server s;
    REQUIRE(s.start(world().qwen35, { "--num-speculative-tokens", "4", "--max-num-seqs", "4" },
                    { "RADIANCE_SCHED_ADMIT_GATE=3", "RADIANCE_LOG_STEP_HOST=0", "RADIANCE_LOG=info" }));
    Call calls[4];
    for (int i = 0; i < 4; ++i)
        REQUIRE(calls[i].send(s.port, "POST", "/completion", completion(prompts[i], 40).dump()));
    for (int i = 0; i < 4; ++i) {
        std::string body;
        CHECK_EQ(calls[i].read(&body), 200);
        const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
        CHECK_EQ(t.size(), (size_t)40);
        if (t != alone[(size_t)i])
            fprintf(stderr, "    prompt %d\n    alone    %s\n    AGR 3    %s\n", i, show(alone[(size_t)i]).c_str(), show(t).c_str());
        CHECK(t == alone[(size_t)i]);
    }
    CHECK_EQ(s.stop(), 0);
    const std::string log = s.output();
    size_t lines = 0, with_sched = 0;
    for (size_t a = 0; (a = log.find("step-host ", a)) != std::string::npos; ++a) {
        ++lines;
        const size_t e = log.find('\n', a);
        const std::string line = log.substr(a, e == std::string::npos ? std::string::npos : e - a);
        if (line.find("| sched ") != std::string::npos && line.find("agr refused ") != std::string::npos &&
            line.find("collect ") != std::string::npos)
            ++with_sched;
    }
    const size_t f = log.find("step-host ");
    fprintf(stderr, "    step-host lines %zu (%zu with the scheduler's part); the first:\n      %s\n", lines, with_sched,
            f == std::string::npos ? "-" : log.substr(f, log.find('\n', f) - f).c_str());
    CHECK(log.find("RADIANCE_SCHED_ADMIT_GATE=3 (qfn-on-ds Q92") != std::string::npos);
    CHECK(log.find("RADIANCE_LOG_STEP_HOST=0 (qfn-on-ds Q92)") != std::string::npos);
    CHECK(lines >= 40);
    CHECK_EQ(with_sched, lines);
}

/* A prompt that shares a head with an earlier one resumes from the prefix cache: attention from
 * the cached blocks, the gated delta net from the linear-state checkpoint the earlier request wrote
 * at the end of the shared head, never from that request's later state. The reply, and every
 * probability in it, must equal a cold run's; so must a repeat of the prompt itself. */
TEST(a_prompt_resumed_from_the_prefix_cache_returns_what_a_cold_run_does) {
    REQUIRE(world().ok);
    const std::vector<int32_t> head = prompt_ids(7, 200);
    std::vector<int32_t> a = head, b = head;
    for (int32_t t : prompt_ids(8, 70)) a.push_back(t);
    for (int32_t t : prompt_ids(9, 90)) b.push_back(t);
    json cold;
    {
        Server s;
        REQUIRE(s.start(world().qwen35, kPlain));
        cold = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
        CHECK_EQ(s.stop(), 0);
    }
    Server s;
    REQUIRE(s.start(world().qwen35,
                    { "--num-speculative-tokens", "0", "--checkpoint-interval", "64" }));
    (void)post(s.port, "/completion", completion(a, 24, 0.0, 0, 3));
    const json shared = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
    const json again = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
    const int64_t c1 = timing(shared, "cache_n"), c2 = timing(again, "cache_n");
    /* The head ends at 200, so the shared hit ends at a checkpoint (every 64 tokens) at or before
     * it; the repeat reaches further into the prompt. */
    if (!(c1 > 0 && c1 <= 200 && c2 > c1))
        fprintf(stderr, "    cached: shared head %lld, repeat %lld\n", (long long)c1,
                (long long)c2);
    CHECK(c1 > 0);
    CHECK(c1 <= 200);
    CHECK(c2 > c1);
    REQUIRE(cold.contains("completion_probabilities"));
    CHECK_EQ(tokens_of(cold).size(), (size_t)24);
    for (const json* r : { &shared, &again }) {
        CHECK(tokens_of(*r) == tokens_of(cold));
        CHECK((*r)["completion_probabilities"] == cold["completion_probabilities"]);
    }
    CHECK_EQ(s.stop(), 0);
}

/* tp8 loop D133 (lever PCT = flare-ultra CRITIC #14): the prefix cache's HOST KV TIER with lever PCE's coarse entries
 * (RADIANCE_PREFIX_ENTRY_TOKENS, tp8 loop D110), one process. The tiny qwen35 hybrid is the host stand-in where PCE is taken: its chunk
 * quantum is the gated delta net's chunk over a 16-token attention block, so a 32- or 64-token entry divides it (pp_e2e's llama has
 * quantum = block = the lcm: PCE is never taken there, d114 / d116). A session S is answered and cached (the tier copies it out while
 * idle), fillers push it out of a small pool, S's follow-up F comes back from the host tier; then S's second follow-up G. At the lcm
 * entry (today) and at 32 / 64 (refused with a host tier before D133): every reply = a cold run's (no prefix cache; rule A), F and G
 * hit (cache_n > 0), the tier copied out and promoted back with no failure (RADIANCE_DEBUG_TIER_VERIFY=1: a slot that comes back
 * different is an E line), the start names the coarse slot (and only then), the prefix cache runs the asked entry, the stop's one-process
 * prefix-cache host line (D110's, for one process) names it, exit 0, no E line. The tier's transfer on the host backend is the test plugin radtest_rows
 * (pp_e2e p85's home). */
TEST(d133_pct_a_host_tier_with_coarse_prefix_entries_returns_a_cold_runs_tokens) {
    REQUIRE(world().ok);
    static tiny::TempDir hd("e2e_d133_home");
    REQUIRE(hd.ok());
    const std::string kd = hd / "kernels";
    if (::access((kd + "/radtest_rows.so").c_str(), R_OK) != 0) {
        REQUIRE(::mkdir(kd.c_str(), 0755) == 0 || errno == EEXIST);
        REQUIRE(::symlink(RAD_E2E_HOME "/testrows/radtest_rows.so", (kd + "/radtest_rows.so").c_str()) == 0);
    }
    const std::vector<std::string> args = { "--num-speculative-tokens", "0", "--checkpoint-interval", "64", "--max-num-seqs", "4",
                                            "--prefix-cache-mib", "64", "--radiance-home", hd.path + ":" + RAD_E2E_HOME,
                                            "--kernels", "libref:radtest_rows" };
    const std::vector<std::string> base = { "RADIANCE_TEST_HOST_DEVICE_ROWS=radtest_rows" };
    auto cat = [](std::vector<std::string> x, const std::vector<std::string>& y) {
        x.insert(x.end(), y.begin(), y.end());
        return x;
    };
    /* the small pool: S + F fit, S + the fillers do not (bisected as the preemption cases are) */
    int64_t pool = 0;
    std::string why;
    const int mib = small_device(
        [&](int m) -> int64_t {
            Server p;
            p.quiet = true;
            if (!p.start(world().qwen35, args, cat(base, device_env(m)))) return -1;
            const int64_t n = pool_tokens(p.output());
            p.stop();
            return n;
        },
        1800, 4000, false, &pool, &why);
    if (!mib) fprintf(stderr, "    D133: %s\n", why.c_str());
    REQUIRE(mib > 0);
    const std::vector<int32_t> s_ids = prompt_ids(1331, (size_t)std::min<int64_t>(900, pool * 22 / 100));
    std::vector<int32_t> f_ids = s_ids, g_ids = s_ids;
    for (int32_t t : prompt_ids(1332, 40)) f_ids.push_back(t);
    for (int32_t t : prompt_ids(1333, 30)) g_ids.push_back(t);
    std::vector<std::vector<int32_t>> fill;
    for (int64_t put = (int64_t)s_ids.size(); put < pool * 16 / 10 && fill.size() < 64;) {
        fill.push_back(prompt_ids(1340 + fill.size(), (size_t)std::min<int64_t>(950, pool * 34 / 100)));
        put += (int64_t)fill.back().size();
    }
    auto run = [&](int port, std::vector<int64_t>* cached) {
        std::vector<std::vector<int32_t>> out;
        const json s = post(port, "/completion", completion(s_ids, 8));
        out.push_back(tokens_of(s));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));   /* the tier's idle tick copies S out */
        for (const auto& p : fill) out.push_back(tokens_of(post(port, "/completion", completion(p, 4))));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const json f = post(port, "/completion", completion(f_ids, 12));
        out.push_back(tokens_of(f));
        const json g = post(port, "/completion", completion(g_ids, 12));
        out.push_back(tokens_of(g));
        if (cached) *cached = { timing(f, "cache_n"), timing(g, "cache_n") };
        return out;
    };
    std::vector<std::vector<int32_t>> ref;
    {
        Server cold;
        REQUIRE(cold.start(world().qwen35, kPlain, device_env(mib)));
        ref = run(cold.port, nullptr);
        CHECK_EQ(cold.stop(), 0);
    }
    auto num = [](const std::string& js, const char* key) -> long long {
        const size_t at = js.find(std::string("\"") + key + "\":");
        return at == std::string::npos ? -1 : std::atoll(js.c_str() + at + std::strlen(key) + 3);
    };
    for (const int entry : { 0, 32, 64 }) {
        std::vector<std::string> env = cat(base, device_env(mib));
        env.push_back("RADIANCE_DEBUG_TIER_VERIFY=1");   /* a tier slot whose bytes came back different is an E line */
        if (entry) env.push_back("RADIANCE_PREFIX_ENTRY_TOKENS=" + std::to_string(entry));
        Server s;
        REQUIRE(s.start(world().qwen35, args, env));
        std::vector<int64_t> cached;
        const std::vector<std::vector<int32_t>> got = run(s.port, &cached);
        std::string ses;
        {
            Call c;
            if (!c.send(s.port, "GET", "/sessions", "") || c.read(&ses) != 200) ses.clear();
        }
        const int rc = s.stop();
        const std::string log = s.output();
        REQUIRE_EQ(got.size(), ref.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            differ += got[i] != ref[i];
        }
        size_t elines = 0;
        for (size_t at = 0; (at = log.find("\nE ", at)) != std::string::npos; ++at) ++elines;
        const long long to_host = num(ses, "to_host"), promoted = num(ses, "promoted"), failures = num(ses, "failures");
        const bool named = log.find("(tp8 loop D133, lever PCT; tp8 loop D110's PCE): a slot holds one " + std::to_string(entry) +
                                    "-token entry") != std::string::npos;
        const bool coarse = log.find("paged group(s) in " + std::to_string(entry) + "-token entries") != std::string::npos;
        const size_t pl = log.find("one process: prefix cache on the step thread (tp8 loop D110 / D133; reads only): ");
        const std::string pline = pl == std::string::npos ? std::string() : log.substr(pl, log.find('\n', pl) - pl);
        const bool d110 = pline.find(std::to_string(entry ? entry : 16) + "-token entries at the stop") != std::string::npos;
        const size_t geo = log.find("chunk geometry: quantum ");
        fprintf(stderr, "    D133 entry %s: pool %lld tokens at %d MiB, S %zu + %zu fillers: %d of %zu replies differ from a cold run; "
                        "F / G cached %lld / %lld; tier to_host %lld, promoted %lld, failures %lld; coarse slot line %s, %s; exit %d, "
                        "E lines %zu; %s\n",
                entry ? std::to_string(entry).c_str() : "lcm", (long long)pool, mib, s_ids.size(), fill.size(), differ, ref.size(),
                (long long)cached[0], (long long)cached[1], to_host, promoted, failures, named ? "named" : "not named",
                coarse ? "entries named" : "entries not named", rc, elines,
                geo == std::string::npos ? "(no geometry line)" : log.substr(geo, log.find('\n', geo) - geo).c_str());
        fprintf(stderr, "    D133 entry %s: %s\n", entry ? std::to_string(entry).c_str() : "lcm", pline.empty() ? "(no prefix-cache host line)" : pline.c_str());
        if (differ || rc || elines) fprintf(stderr, "    server:\n%s\n", tail(log, 30).c_str());
        CHECK_EQ(rc, 0);
        CHECK_EQ(differ, 0);
        CHECK_EQ(elines, (size_t)0);
        CHECK(cached[0] > 0);
        CHECK(cached[1] > 0);
        CHECK(to_host > 0);
        CHECK(promoted > 0);
        CHECK_EQ(failures, 0LL);
        CHECK_EQ(named, entry > 0);
        if (entry) CHECK(coarse);
        CHECK(d110);   /* the one-process prefix-cache host line (lever PCT's own quantity on a card), at the entry it ran */
    }
}

/* What a -v server's block drafter proposed ("drafter 'dflash2': sequence N proposes t1 .. tk"),
 * by request in the order they were sent: the server numbers requests consecutively, and the
 * first one proposes in every case below. Read after stop(), so every line is in. */
std::vector<std::vector<std::string>> proposals(const std::string& log, size_t n_req) {
    std::map<uint64_t, std::vector<std::string>> by_id;
    static const std::string kSeq = ": sequence ", kProp = " proposes";
    for (size_t at = log.find(kProp); at != std::string::npos; at = log.find(kProp, at + 1)) {
        const size_t sol = log.rfind('\n', at) + 1, eol = log.find('\n', at);
        const size_t s = log.find(kSeq, sol);
        if (s == std::string::npos || s > at || log.find("drafter '", sol) > s) continue;
        const uint64_t id = std::strtoull(log.c_str() + s + kSeq.size(), nullptr, 10);
        by_id[id].push_back(log.substr(at, eol == std::string::npos ? std::string::npos : eol - at));
    }
    std::vector<std::vector<std::string>> out(n_req);
    if (by_id.empty()) return out;
    const uint64_t first = by_id.begin()->first;
    for (size_t i = 0; i < n_req; ++i) {
        auto it = by_id.find(first + i);
        if (it != by_id.end()) out[i] = it->second;
    }
    return out;
}

/* A block drafter after a prefix hit, on the tiny 31B with its DFlash2 drafter: a follow-up turn
 * and a repeat of a prompt each resume from the window snapshot taken at the earlier prompt's tail,
 * and add fewer tokens than the drafter's 64-token window. The drafter's window rides in that
 * snapshot, saved behind the drafter's context pass, so the hit is kept whole, and the drafter
 * drafts from the first decode step and proposes, draft by draft, what a cold run's does. Without
 * its window in the snapshot the hit leaves a hole in the drafter's own cache, and draft refill
 * ends it at an interval snapshot at least that window before the prompt's end, recomputing what
 * the hit had cached: the drafts are a cold run's, but the hit is not whole. With the snapshot
 * saved before the context pass, it would propose from rows that pass had not yet written; the
 * drafts would differ and, rejected, change no token. The warm server runs --prefix-resume
 * nearest, which takes the tail snapshot a block short of the prompt's end; exact takes it where
 * the prompt's last chunk starts, more than the drafter's window short here. */
TEST(a_block_drafter_after_a_prefix_hit_proposes_what_a_cold_run_does) {
    REQUIRE(world().ok);
    const std::vector<int32_t> first = prompt_ids(41, 300), repeat = prompt_ids(43, 200);
    std::vector<int32_t> follow = first;
    json warm[2], cold[2];
    std::vector<std::vector<std::string>> warm_p, cold_p;
    {
        Server s;
        REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "7",
                                           "--checkpoint-interval", "64", "--max-num-seqs", "4",
                                           "--prefix-resume", "nearest", "-v" }));
        for (int32_t t : tokens_of(post(s.port, "/completion", completion(first, 16))))
            follow.push_back(t);
        for (int32_t t : prompt_ids(42, 8)) follow.push_back(t);
        (void)post(s.port, "/completion", completion(repeat, 16));
        warm[0] = post(s.port, "/completion", completion(follow, 24));
        warm[1] = post(s.port, "/completion", completion(repeat, 24));
        CHECK_EQ(s.stop(), 0);
        warm_p = proposals(s.output(), 4);
    }
    {
        Server s;
        REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "7", "--no-prefix-cache",
                                           "--max-num-seqs", "4", "-v" }));
        cold[0] = post(s.port, "/completion", completion(follow, 24));
        cold[1] = post(s.port, "/completion", completion(repeat, 24));
        CHECK_EQ(s.stop(), 0);
        cold_p = proposals(s.output(), 2);
    }
    /* The warm server's third and fourth requests are the cold one's first and second. */
    const char* what[2] = { "follow-up turn", "repeated prompt" };
    const int64_t n_prompt[2] = { (int64_t)follow.size(), (int64_t)repeat.size() };
    for (int i = 0; i < 2; ++i) {
        const int64_t cached = timing(warm[i], "cache_n");
        /* Whole: draft refill would end the hit at least the drafter's 64-token window short. */
        const bool whole = cached > n_prompt[i] - 64;
        const int64_t d = timing(warm[i], "draft_n"), dc = timing(cold[i], "draft_n");
        const std::vector<std::string>& wp = warm_p[(size_t)i + 2];
        const std::vector<std::string>& cp = cold_p[(size_t)i];
        if (!(whole && dc > 0 && d == dc && wp == cp))
            fprintf(stderr, "    %s: %lld of %lld tokens cached, %lld drafted (cold %lld), %zu "
                    "proposals (cold %zu), %s\n", what[i], (long long)cached,
                    (long long)n_prompt[i], (long long)d, (long long)dc, wp.size(), cp.size(),
                    wp == cp ? "the same" : "not the same");
        CHECK(whole);
        CHECK(dc > 0);
        CHECK_EQ(d, dc);
        CHECK(wp == cp);
        CHECK(tokens_of(warm[i]) == tokens_of(cold[i]));
    }
}

/* A prompt resumed from a window snapshot, on the tiny 31B: gemma4_bf16 declares the sliding layers
 * windowed, and the cache does not index them (arch/gemma4's tiny model declares them full and takes
 * no snapshot). A 600-token prompt takes a snapshot a block short of its end at the default
 * 2048-token interval, and a longer prompt that shares it resumes there: the sliding layers from
 * the snapshot, the global ones from the cached blocks, the rest of the prompt as a prefill from the
 * snapshot. The reply, and every probability in it, equals a cold run's; so does a repeat of the
 * longer prompt, which resumes from its own snapshot. Under a 64-token window the snapshot holds the
 * window behind its position, and under a 1024-token one (the 31B's) every row from 0; with the
 * drafter off and on. The snapshot floor (Scheduler::kWindowSnapshotMin) is --prefix-resume
 * nearest's: under exact, a prompt shorter than one prefill chunk takes no tail snapshot. */
TEST(a_prompt_resumed_from_a_window_snapshot_returns_what_a_cold_run_does) {
    REQUIRE(world().ok);
    const std::vector<int32_t> a = prompt_ids(51, 600);
    std::vector<int32_t> b = a;
    for (int32_t t : prompt_ids(52, 60)) b.push_back(t);
    for (const std::string* model : { &world().g31_df2, &world().g31w_df2 }) {
        for (const char* spec : { "0", "7" }) {
            json cold;
            {
                Server s;
                REQUIRE(s.start(*model, { "--num-speculative-tokens", spec, "--no-prefix-cache" }));
                cold = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
                CHECK_EQ(s.stop(), 0);
            }
            Server s;
            REQUIRE(s.start(*model, { "--num-speculative-tokens", spec,
                                      "--prefix-resume", "nearest" }));
            (void)post(s.port, "/completion", completion(a, 24, 0.0, 0, 3));
            const json shared = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
            const json again = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
            const int64_t c1 = timing(shared, "cache_n"), c2 = timing(again, "cache_n");
            /* The snapshot sits at Scheduler::kWindowSnapshotMin (512) or above. */
            const bool same = tokens_of(shared) == tokens_of(cold) &&
                              tokens_of(again) == tokens_of(cold) &&
                              shared["completion_probabilities"] == cold["completion_probabilities"] &&
                              again["completion_probabilities"] == cold["completion_probabilities"];
            if (!(c1 >= 512 && c1 < 600 && c2 > c1 && same))
                fprintf(stderr, "    %s, %s drafts: cached %lld then %lld, %s a cold run's\n",
                        model->c_str(), spec, (long long)c1, (long long)c2,
                        same ? "equal to" : "NOT equal to");
            CHECK(c1 >= 512);
            CHECK(c1 < 600);
            CHECK(c2 > c1);
            REQUIRE(cold.contains("completion_probabilities"));
            CHECK_EQ(tokens_of(cold).size(), (size_t)24);
            CHECK(same);
            CHECK_EQ(s.stop(), 0);
        }
    }
}

/* tp8 loop D23 (fn4 draft_short_blk) on a live server: the tiny 31B's DFlash2 (block 8) declares no short block, so the
 * server registers none and refuses every length by name (the switch then stays 0), and the text stays the plain greedy
 * one with four requests in flight before and after the refusals; 0 is always taken. (DSpark on deepseek41 declares 2
 * and 3 under RADIANCE_DS41_DSPARK_SHORT=2,3 -- the positive path's rule is sched_test's draft_short_blk cases; on cards
 * the start line names the lengths and GET "short_blk" counts the passes.) */
TEST(draft_short_blk_is_refused_where_no_short_block_is_served_and_the_text_stays) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> prompts;
    for (uint64_t i = 0; i < 4; ++i) prompts.push_back(prompt_ids(311 + i, 80 + 19 * i));
    std::vector<std::vector<int32_t>> plain;
    {
        Server s;
        REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "0", "--no-prefix-cache" }));
        for (const auto& p : prompts) plain.push_back(tokens_of(post(s.port, "/completion", completion(p, 40))));
        CHECK_EQ(s.stop(), 0);
    }
    Server s;
    REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "7", "--no-prefix-cache", "--max-num-seqs", "4",
                                       "--draft-short-from", "1" }));
    auto fn4get = [&]() {
        Call c;
        std::string out;
        CHECK_EQ(c.send(s.port, "GET", "/admin/fn4", "") ? c.read(&out) : -1, 200);
        return json::parse(out, nullptr, false);
    };
    auto four = [&](const char* what) {
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            REQUIRE(calls[i].send(s.port, "POST", "/completion", completion(prompts[(size_t)i], 40).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
            if (t != plain[(size_t)i])
                fprintf(stderr, "    %s, prompt %d\n    plain %s\n    got   %s\n", what, i, show(plain[(size_t)i]).c_str(),
                        show(t).c_str());
            CHECK(t == plain[(size_t)i]);
        }
    };
    const json g0 = fn4get();
    CHECK_EQ(g0["switches"].value("draft_short_blk", -9), 0);
    CHECK_EQ(g0["short_blk"].value("declared_mask", (int64_t)-9), (int64_t)0);
    four("before");
    for (const int v : { 4, 2, 3 }) {
        int st = 0;
        const json r = post(s.port, "/admin/fn4", json{ { "draft_short_blk", v } }, &st);
        CHECK_EQ(st, 400);
        const bool named = r.dump().find("serves no short block") != std::string::npos;
        if (!named) fprintf(stderr, "    POST draft_short_blk %d: %d %s\n", v, st, r.dump().c_str());
        CHECK(named);
    }
    int st = 0;
    (void)post(s.port, "/admin/fn4", json{ { "draft_short_blk", 0 } }, &st);
    CHECK_EQ(st, 200);
    four("after the refusals");
    const json g1 = fn4get();
    CHECK_EQ(g1["switches"].value("draft_short_blk", -9), 0);
    CHECK_EQ(g1["short_blk"].value("passes", (int64_t)-1), (int64_t)0);
    CHECK_EQ(s.stop(), 0);
    CHECK(!has(s.output(), "fn4 draft_short_blk may run"));
}

/* The verify-path harness beside a draft head (DFlash2's block drafter here; DSpark's block of 5 on
 * deepseek41, where --spec-ngram is refused beside the head): the harness's ids, a plain greedy run's
 * reply with 30% of the drafts corrupted, replace each proposal the head publishes, at the head's own
 * count, so every verify runs at the head's shape and accepts and rejects where the harness says. The
 * text must stay the plain run's, the harness must have been both accepted and rejected, and the
 * serve log says the head's proposals are replaced, no step is issued ahead and no tree is asked. */
TEST(the_draft_oracle_replaces_a_draft_heads_proposals_and_keeps_the_plain_text) {
    REQUIRE(world().ok);
    const std::vector<int32_t> p = prompt_ids(61, 160);
    std::vector<int32_t> plain;
    {
        Server s;
        REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "0", "--no-prefix-cache" }));
        plain = tokens_of(post(s.port, "/completion", completion(p, 48)));
        CHECK_EQ(s.stop(), 0);
    }
    REQUIRE_EQ(plain.size(), (size_t)48);
    const std::string oracle = radtest::tmp_path("oracle-head-g31.txt");
    {
        std::string ids;
        for (int32_t t : plain) ids += std::to_string(t) + " ";
        REQUIRE(tiny::write_text(oracle, ids));
    }
    Server s;
    REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "7", "--no-prefix-cache",
                                       "--debug-draft-oracle", oracle }));
    const json r = post(s.port, "/completion", completion(p, 48));
    /* The head can run the adaptive window: switched on in process, the same text and the harness
     * still drafting; GET reports the scheduler's window; -1 returns to the configured (fixed) one. */
    auto fn4get = [&]() {
        Call c;
        std::string out;
        CHECK_EQ(c.send(s.port, "GET", "/admin/fn4", "") ? c.read(&out) : -1, 200);
        return json::parse(out, nullptr, false);
    };
    CHECK_EQ(fn4get().value("draft_capable", -9), 1);
    CHECK_EQ(fn4get()["switches"].value("draft_adaptive", -9), 0);
    int st = 0;
    (void)post(s.port, "/admin/fn4", json{ { "draft_adaptive", 1 } }, &st);
    CHECK_EQ(st, 200);
    const json ra = post(s.port, "/completion", completion(p, 48));
    CHECK_EQ(fn4get()["switches"].value("draft_adaptive", -9), 1);
    (void)post(s.port, "/admin/fn4", json{ { "draft_adaptive", -1 } }, &st);
    CHECK_EQ(st, 200);
    const json rf = post(s.port, "/completion", completion(p, 48));
    CHECK_EQ(fn4get()["switches"].value("draft_adaptive", -9), 0);
    CHECK_EQ(s.stop(), 0);
    CHECK(tokens_of(ra) == plain);
    CHECK(tokens_of(rf) == plain);
    CHECK(timing(ra, "draft_n") > 0);
    const std::vector<int32_t> got = tokens_of(r);
    if (got != plain)
        fprintf(stderr, "    plain  %s\n    oracle %s\n", show(plain).c_str(), show(got).c_str());
    CHECK(got == plain);
    const int64_t drafted = timing(r, "draft_n"), accepted = timing(r, "draft_n_accepted");
    fprintf(stderr, "    dflash2 + harness: drafted %lld, accepted %lld\n", (long long)drafted,
            (long long)accepted);
    CHECK(drafted > accepted);
    CHECK(accepted > 0);
    CHECK(has(s.output(), "every proposal of the draft head"));
    CHECK(has(s.output(), "beside the draft head 'dflash2': no step is issued ahead"));
    /* DFlash2 proposes trees where its plugin measured a gain; under the harness it proposes a chain. */
    CHECK(has(s.output(), "draft trees: not asked"));
}

/* RADIANCE_DRAFT_FORCE_AL (core/sched/force_al.h; Qwen loop round 46, QUEUE Q88: AgentX's synthetic acceptance),
 * MEASUREMENT ONLY. DFlash2's block head drafts 7 a step and the forced table sets the acceptance length: the card's
 * acceptance (here the host backend running sched/advance_impl.h, positioning every draft pass and the step issued
 * ahead) and the host's collect agree on every forced count with four sequences in flight (the engine refuses a step
 * where they do not, and the reply would be short or the server would stop), the realized AL at depth 7 is the
 * table's within 3 % over the run, the text is not the plain run's (drafts the target did not draw are emitted), the
 * tree-capable head proposes a chain under it, and a value out of range stops the start. Prompt lookup without a head
 * serves under it too. Unset, every other test in this file is the control. */
TEST(force_al_sets_the_acceptance_length_and_the_card_agrees_with_the_host) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> prompts;
    for (uint64_t i = 0; i < 4; ++i) prompts.push_back(prompt_ids(300 + i, 60 + 29 * i));
    std::vector<int32_t> plain0;
    {
        Server s;
        REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "7", "--no-prefix-cache" }));
        plain0 = tokens_of(post(s.port, "/completion", completion(prompts[0], 64)));
        /* Unset RADIANCE_SPEC_DECODE_METRICS: no record on the OpenAI body. */
        const json v = post(s.port, "/v1/completions",
                            json{ { "prompt", prompts[1] }, { "max_tokens", 32 }, { "ignore_eos", true } });
        CHECK(v.is_object() && v.contains("choices") && !v.contains("metrics"));
        CHECK_EQ(s.stop(), 0);
    }
    REQUIRE_EQ(plain0.size(), (size_t)64);
    Server s;
    REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "7", "--no-prefix-cache", "--max-num-seqs", "4" },
                    { "RADIANCE_DRAFT_FORCE_AL=1:1.65,2:2.06,3:2.32,4:2.47,5:2.59,6:2.66,7:2.9",
                      "RADIANCE_SPEC_DECODE_METRICS=1" }));
    {
        /* vLLM's per-request record (metrics.speculative_decoding) with the invariants AgentX's harness checks. */
        const json v = post(s.port, "/v1/completions",
                            json{ { "prompt", prompts[1] }, { "max_tokens", 96 }, { "ignore_eos", true } });
        const json m = v.is_object() ? v.value("metrics", json::object()).value("speculative_decoding", json::object())
                                     : json::object();
        CHECK(m.contains("acceptance_histogram") && m["acceptance_histogram"].is_array());
        const int64_t steps = m.value("num_spec_steps", (int64_t)-1), drafts = m.value("num_draft_tokens", (int64_t)-1),
                      acc = m.value("num_accepted_draft_tokens", (int64_t)-1), k = m.value("num_spec_tokens", (int64_t)-1);
        int64_t hs = 0, hw = 0;
        if (m.contains("acceptance_histogram"))
            for (size_t j = 0; j < m["acceptance_histogram"].size(); ++j) {
                hs += m["acceptance_histogram"][j].get<int64_t>();
                hw += (int64_t)j * m["acceptance_histogram"][j].get<int64_t>();
            }
        fprintf(stderr, "    spec record: %s\n", m.dump().c_str());
        CHECK(steps > 10);
        CHECK_EQ(k, 7);
        CHECK_EQ(m.contains("acceptance_histogram") ? (int64_t)m["acceptance_histogram"].size() : -1, k + 1);
        CHECK_EQ(hs, steps);
        CHECK_EQ(hw, acc);
        CHECK(acc > 0 && acc <= drafts);
        CHECK(std::fabs(m.value("mean_acceptance_length", 0.0) - (1.0 + (double)acc / (double)std::max<int64_t>(steps, 1))) < 1e-9);
    }
    int64_t drafted = 0, accepted = 0;
    std::vector<int32_t> forced0;
    for (int round = 0; round < 3; ++round) {
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            REQUIRE(calls[i].send(s.port, "POST", "/completion", completion(prompts[(size_t)i], 160).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            const json r = json::parse(body, nullptr, false);
            const std::vector<int32_t> t = tokens_of(r);
            CHECK_EQ(t.size(), (size_t)160);
            drafted += std::max<int64_t>(timing(r, "draft_n"), 0);
            accepted += std::max<int64_t>(timing(r, "draft_n_accepted"), 0);
            if (round == 0 && i == 0) forced0 = t;
        }
    }
    CHECK_EQ(s.stop(), 0);
    const std::string log = s.output();
    CHECK(has(log, "RADIANCE_DRAFT_FORCE_AL=1:1.65,2:2.06,3:2.32,4:2.47,5:2.59,6:2.66,7:2.9: MEASUREMENT ONLY"));
    CHECK(has(log, "draft trees: not asked -- RADIANCE_DRAFT_FORCE_AL"));
    CHECK(!has(log, "the card accepted"));
    /* The stop line's depth-7 entry: "depth 7: N verifies, AL x (target 2.9000)". */
    const size_t at = log.find("RADIANCE_DRAFT_FORCE_AL (measurement only) at the stop");
    CHECK(at != std::string::npos);
    long long n7 = 0;
    double al7 = 0, want7 = 0;
    if (at != std::string::npos) {
        const size_t d7 = log.find("depth 7: ", at);
        CHECK(d7 != std::string::npos);
        if (d7 != std::string::npos)
            CHECK_EQ(std::sscanf(log.c_str() + d7, "depth 7: %lld verifies, AL %lf (target %lf)", &n7, &al7, &want7), 3);
    }
    if (at != std::string::npos)
        fprintf(stderr, "    %s\n", log.substr(at, log.find('\n', at) - at).c_str());
    fprintf(stderr, "    dflash2 forced: depth 7 %lld verifies, AL %.4f (target %.4f); drafted %lld, accepted %lld\n", n7,
            al7, want7, (long long)drafted, (long long)accepted);
    CHECK(n7 >= 200);
    /* F77: every request here runs under ignore_eos (completion()), so no drafted stop token cuts a count */
    CHECK(at != std::string::npos && has(log.substr(at, 400), ", 0 cut below their draw by a stop token"));
    CHECK(std::fabs(want7 - 2.9) < 1e-6);
    CHECK(std::fabs(al7 - 2.9) <= 0.03 * 2.9);
    CHECK(accepted > 0);
    REQUIRE(forced0.size() >= 64);
    CHECK(!std::equal(plain0.begin(), plain0.end(), forced0.begin()));
    {
        /* RADIANCE_DRAFT_FORCE_AL_CUT=0: no stop-token cut inside a forced verify; card = host still, 0 cuts counted. */
        Server nc;
        REQUIRE(nc.start(world().g31_df2, { "--num-speculative-tokens", "7", "--no-prefix-cache", "--max-num-seqs", "4" },
                         { "RADIANCE_DRAFT_FORCE_AL=7:2.9", "RADIANCE_DRAFT_FORCE_AL_CUT=0" }));
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            REQUIRE(calls[i].send(nc.port, "POST", "/completion", completion(prompts[(size_t)i], 160).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            CHECK_EQ(tokens_of(json::parse(body, nullptr, false)).size(), (size_t)160);
        }
        CHECK_EQ(nc.stop(), 0);
        const std::string ln = nc.output();
        CHECK(has(ln, "RADIANCE_DRAFT_FORCE_AL_CUT=0: no stop-token cut inside a forced verify"));
        CHECK(has(ln, ", 0 cut below their draw by a stop token -- depth 7: "));
        CHECK(!has(ln, "the card accepted"));
        const size_t z = ln.find("RADIANCE_DRAFT_FORCE_AL (measurement only) at the stop");
        if (z != std::string::npos) fprintf(stderr, "    %s\n", ln.substr(z, ln.find('\n', z) - z).c_str());
    }
    {
        Server bad;
        CHECK(!bad.start(world().g31_df2, { "--num-speculative-tokens", "7", "--no-prefix-cache" },
                         { "RADIANCE_DRAFT_FORCE_AL=4:6.0" }));
        CHECK(has(bad.output(), "is not DEPTH:AL"));
    }
    {
        Server pl;
        REQUIRE(pl.start(world().qwen35_spec, { "--spec-ngram", "4", "--no-prefix-cache" },
                         { "RADIANCE_DRAFT_FORCE_AL=2.47" }));
        int status = 0;
        const json r = post(pl.port, "/completion", completion(repetitive_prompt(), 48), &status);
        CHECK_EQ(status, 200);
        CHECK_EQ(tokens_of(r).size(), (size_t)48);
        CHECK_EQ(pl.stop(), 0);
        CHECK(has(pl.output(), "RADIANCE_DRAFT_FORCE_AL=2.47: MEASUREMENT ONLY"));
        CHECK(!has(pl.output(), "the card accepted"));
    }
}

/* Lever FAC (DRAFTER round 189; core/sched/draft_conf.h): dspark_conf + 10^9 under RADIANCE_DRAFT_FORCE_AL reads the
 * forced table's logits in place of the plane's (here the hashed test source, which differs row by row): with four
 * sequences in flight every budget cycle (VLV form 2, 2.0 drafts a row) spreads its drafts evenly (the stop line counts
 * 0 budgets with rows more than one apart); the switch shows the value as set. Without FORCE_AL the same value warns
 * once and runs its base value, the greedy text the plain run's. */
TEST(fac_reads_the_forced_table_and_spreads_a_budget_evenly) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> prompts;
    for (uint64_t i = 0; i < 4; ++i) prompts.push_back(prompt_ids(411 + i, 70 + 19 * i));
    auto four = [&](int port, std::vector<std::vector<int32_t>>* out) {
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            REQUIRE(calls[i].send(port, "POST", "/completion", completion(prompts[(size_t)i], 96).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
            CHECK_EQ(t.size(), (size_t)96);
            if (out) out->push_back(t);
        }
    };
    {
        Server s;
        REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "7", "--no-prefix-cache", "--max-num-seqs", "4" },
                        { "RADIANCE_DEBUG_DRAFT_CONF=1", "RADIANCE_FN4_DSPARK_CONF=1000000320",
                          "RADIANCE_DRAFT_FORCE_AL=1:1.81,2:2.43,3:2.90,4:3.26,5:3.51,6:3.70,7:3.85" }));
        Call c;
        std::string out;
        CHECK_EQ(c.send(s.port, "GET", "/admin/fn4", "") ? c.read(&out) : -1, 200);
        CHECK_EQ(json::parse(out, nullptr, false)["switches"].value("dspark_conf", -9), 1000000320);
        for (int round = 0; round < 2; ++round) four(s.port, nullptr);
        /* dspark_conf_rows 1: four in flight read no plane -> FAC re-spreads the rows' adaptive windows evenly */
        int st = 0;
        (void)post(s.port, "/admin/fn4", json{ { "dspark_conf_rows", 1 }, { "draft_adaptive", 1 } }, &st);
        CHECK_EQ(st, 200);
        for (int round = 0; round < 2; ++round) four(s.port, nullptr);
        CHECK_EQ(s.stop(), 0);
        const std::string log = s.output();
        const size_t at = log.find("lever FAC (dspark_conf + 1000000000, DRAFTER round 189) at the stop: ");
        CHECK(at != std::string::npos);
        long long n = -1, b = -1, u = -1, w = -1, np = -1, mv = -1, dr = -1;
        if (at != std::string::npos) {
            fprintf(stderr, "    %s\n", log.substr(at, log.find('\n', at) - at).c_str());
            CHECK_EQ(std::sscanf(log.c_str() + at + std::strlen("lever FAC (dspark_conf + 1000000000, DRAFTER round 189) at the stop: "),
                                 "%lld confidence cycles read the forced table's logits, %lld of them a budget, %lld budgets "
                                 "with rows' counts more than one apart (on the drafter's own confidences %lld would have "
                                 "been); %lld cycles without a plane re-spread their windows evenly, %lld rows moved, %lld drafts",
                                 &n, &b, &u, &w, &np, &mv, &dr), 7);
        }
        CHECK(np > 0);   /* the dspark_conf_rows 1 rounds */
        CHECK(dr > 0);
        CHECK(n > 0);
        CHECK(b > 0);
        CHECK_EQ(u, 0LL);
        CHECK(w > 0);   /* the hashed plane alone would have spread unevenly: FAC changed the counts */
        CHECK(!has(log, "the card accepted"));
    }
    {
        /* no FORCE_AL: the base value (320) runs; the plain greedy text */
        std::vector<std::vector<int32_t>> plain, fac;
        Server p;
        REQUIRE(p.start(world().g31_df2, { "--num-speculative-tokens", "0", "--no-prefix-cache" }));
        for (const auto& q : prompts) plain.push_back(tokens_of(post(p.port, "/completion", completion(q, 96))));
        CHECK_EQ(p.stop(), 0);
        Server s;
        REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "7", "--no-prefix-cache", "--max-num-seqs", "4" },
                        { "RADIANCE_DEBUG_DRAFT_CONF=1", "RADIANCE_FN4_DSPARK_CONF=1000000320" }));
        four(s.port, &fac);
        CHECK_EQ(s.stop(), 0);
        CHECK(fac == plain);
        CHECK(has(s.output(), "dspark_conf 320 + 1000000000 (lever FAC) without RADIANCE_DRAFT_FORCE_AL"));
        CHECK(!has(s.output(), "lever FAC (dspark_conf + 1000000000"));
    }
}

/* ds41-acc's confidence gate (dspark_conf; core/sched/draft_conf.h) on DFlash2's block head, with
 * the test source of logits (RADIANCE_DEBUG_DRAFT_CONF: a hashed logit a proposal, so the gate cuts
 * some sequences to nothing, some to a prefix, some not at all): the gate waits for the query pass
 * before the step issued ahead is built and every site that caps a proposal takes its count. The
 * greedy text must stay the plain run's alone and with four sequences in flight, under the
 * reference rule, a threshold capped by the adaptive window and the observe mode; the counts must
 * show cuts of several lengths; dspark_alt is refused where no branches are declared. */
TEST(the_confidence_gate_cuts_a_block_heads_chain_and_keeps_the_plain_text) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> prompts;
    for (uint64_t i = 0; i < 4; ++i) prompts.push_back(prompt_ids(211 + i, 90 + 23 * i));
    std::vector<std::vector<int32_t>> plain;
    {
        Server s;
        REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "0", "--no-prefix-cache" }));
        for (const auto& p : prompts) plain.push_back(tokens_of(post(s.port, "/completion", completion(p, 40))));
        CHECK_EQ(s.stop(), 0);
    }
    Server s;
    REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "7", "--no-prefix-cache", "--max-num-seqs", "4" },
                    { "RADIANCE_DEBUG_DRAFT_CONF=1", "RADIANCE_FN4_DSPARK_CONF=1" }));
    auto fn4get = [&]() {
        Call c;
        std::string out;
        CHECK_EQ(c.send(s.port, "GET", "/admin/fn4", "") ? c.read(&out) : -1, 200);
        return json::parse(out, nullptr, false);
    };
    auto stats = [&]() {
        Call c;
        std::string out;
        if (!c.send(s.port, "GET", "/stats", "") || c.read(&out) != 200) return json();
        return json::parse(out, nullptr, false);
    };
    auto same = [&](const char* what) {
        const std::vector<int32_t> t = tokens_of(post(s.port, "/completion", completion(prompts[0], 40)));
        if (t != plain[0]) fprintf(stderr, "    %s\n    plain %s\n    gated %s\n", what, show(plain[0]).c_str(), show(t).c_str());
        CHECK(t == plain[0]);
    };
    CHECK_EQ(fn4get()["switches"].value("dspark_conf", -9), 1);
    same("dspark_conf 1, one sequence");
    /* four in flight: each row cut on its own */
    {
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            REQUIRE(calls[i].send(s.port, "POST", "/completion", completion(prompts[(size_t)i], 40).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
            if (t != plain[(size_t)i])
                fprintf(stderr, "    gate, four in flight, prompt %d\n    plain %s\n    gated %s\n", i,
                        show(plain[(size_t)i]).c_str(), show(t).c_str());
            CHECK(t == plain[(size_t)i]);
        }
    }
    const json g1 = stats()["draft_conf"]["conf"];
    const int64_t cuts1 = g1.value("cuts", (int64_t)0);
    int lengths = 0;
    for (const auto& h : g1["cut_hist"]) lengths += h.get<int64_t>() > 0;
    fprintf(stderr, "    gate: %lld cuts, histogram %s\n", (long long)cuts1, g1["cut_hist"].dump().c_str());
    CHECK(cuts1 > 0);
    CHECK(lengths >= 3);
    /* the rule capped by the adaptive window, at 0.6 */
    int st = 0;
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", 160 }, { "draft_adaptive", 1 } }, &st);
    CHECK_EQ(st, 200);
    same("dspark_conf 160, adaptive");
    CHECK_EQ(fn4get()["switches"].value("dspark_conf", -9), 160);
    /* lever VLV form 2 (DRAFTER round 117): a fixed budget of 1.0 / 0.5 / 2.0 verified drafts a row over the cycle's
     * rows, to the highest cumulative confidences -- one sequence and four in flight keep the plain text; cuts grow */
    /* + lever VF1 (DRAFTER round 223): the cumulative cut at 0.17 / 0.5, the same checks */
    for (const int v : { 310, 305, 320, 417, 450 }) {
        (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", v }, { "draft_adaptive", -1 } }, &st);
        CHECK_EQ(st, 200);
        const int64_t c0 = stats()["draft_conf"]["conf"].value("cuts", (int64_t)0);
        const std::string what = "dspark_conf " + std::to_string(v) + (v > 400 ? " (VF1)" : " (form 2)");
        same(what.c_str());   /* the switch moves at a step release: read it after a request */
        CHECK_EQ(fn4get()["switches"].value("dspark_conf", -9), v);
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            REQUIRE(calls[i].send(s.port, "POST", "/completion", completion(prompts[(size_t)i], 40).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
            if (t != plain[(size_t)i])
                fprintf(stderr, "    %s, four in flight, prompt %d\n    plain %s\n    gated %s\n", what.c_str(), i,
                        show(plain[(size_t)i]).c_str(), show(t).c_str());
            CHECK(t == plain[(size_t)i]);
        }
        const json g = stats()["draft_conf"]["conf"];
        fprintf(stderr, "    %s: cuts %lld -> %lld, histogram %s\n", what.c_str(), (long long)c0,
                (long long)g.value("cuts", (int64_t)0), g["cut_hist"].dump().c_str());
        CHECK(g.value("cuts", (int64_t)0) > c0);
    }
    /* observe: logits counted, nothing cut */
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", 2 }, { "draft_adaptive", -1 } }, &st);
    CHECK_EQ(st, 200);
    const int64_t cuts2 = stats()["draft_conf"]["conf"].value("cuts", (int64_t)0);
    same("dspark_conf 2 (observe)");
    const json g3 = stats()["draft_conf"]["conf"];
    CHECK_EQ(g3.value("cuts", (int64_t)-1), cuts2);
    CHECK(g3["calib"].size() >= 2);
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", 0 } }, &st);
    CHECK_EQ(st, 200);
    same("dspark_conf 0");
    /* ds41-small: the load gate (dspark_conf_rows 1) -- one sequence is gated as before; four in flight
     * read no plane (rows_gated grows, no cut), the text the plain run's either way */
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", 1 }, { "dspark_conf_rows", 1 } }, &st);
    CHECK_EQ(st, 200);
    same("dspark_conf 1, dspark_conf_rows 1, one sequence");   /* applied at that request's first step */
    CHECK_EQ(fn4get()["switches"].value("dspark_conf_rows", -9), 1);
    const json r1 = stats()["draft_conf"]["conf"];
    CHECK(r1.value("rows_bounded", (int64_t)0) > 0);
    {
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            REQUIRE(calls[i].send(s.port, "POST", "/completion", completion(prompts[(size_t)i], 40).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
            if (t != plain[(size_t)i])
                fprintf(stderr, "    load gate 1, four in flight, prompt %d\n    plain %s\n    gated %s\n", i,
                        show(plain[(size_t)i]).c_str(), show(t).c_str());
            CHECK(t == plain[(size_t)i]);
        }
    }
    const json r2 = stats()["draft_conf"]["conf"];
    fprintf(stderr, "    load gate: bounded %lld -> %lld, gated %lld -> %lld cycles\n",
            (long long)r1.value("rows_bounded", (int64_t)0), (long long)r2.value("rows_bounded", (int64_t)0),
            (long long)r1.value("rows_gated", (int64_t)0), (long long)r2.value("rows_gated", (int64_t)0));
    CHECK(r2.value("rows_gated", (int64_t)0) > r1.value("rows_gated", (int64_t)0));
    /* lever VLH (DRAFTER round 126): the load split 4320 -- one sequence runs the reference gate under dspark_conf_rows 1,
     * four in flight the budget 2.0 (VLV form 2) from 4 decoded sequences; the plain text either way, split_hi grows */
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", 4320 }, { "draft_adaptive", -1 } }, &st);
    CHECK_EQ(st, 200);
    same("dspark_conf 4320 (load split), one sequence");
    same("dspark_conf 4320 (load split), one sequence again");   /* the first may have started under the earlier value */
    CHECK_EQ(fn4get()["switches"].value("dspark_conf", -9), 4320);
    const json h1 = stats()["draft_conf"]["conf"];
    CHECK(h1.value("split_cycles", (int64_t)0) > 0);
    {
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            REQUIRE(calls[i].send(s.port, "POST", "/completion", completion(prompts[(size_t)i], 40).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
            if (t != plain[(size_t)i])
                fprintf(stderr, "    load split 4320, four in flight, prompt %d\n    plain %s\n    split %s\n", i,
                        show(plain[(size_t)i]).c_str(), show(t).c_str());
            CHECK(t == plain[(size_t)i]);
        }
    }
    const json h2 = stats()["draft_conf"]["conf"];
    fprintf(stderr, "    load split: cycles %lld -> %lld, budget side %lld -> %lld, cuts %lld -> %lld\n",
            (long long)h1.value("split_cycles", (int64_t)0), (long long)h2.value("split_cycles", (int64_t)0),
            (long long)h1.value("split_hi", (int64_t)0), (long long)h2.value("split_hi", (int64_t)0),
            (long long)h1.value("cuts", (int64_t)0), (long long)h2.value("cuts", (int64_t)0));
    CHECK(h2.value("split_hi", (int64_t)0) > h1.value("split_hi", (int64_t)0));
    CHECK(h2.value("cuts", (int64_t)0) > h1.value("cuts", (int64_t)0));
    for (const int bad : { 1320, 65320, 4400, 4299 }) {
        (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", bad } }, &st);
        CHECK_EQ(st, 400);
    }
    /* lever VLH2 (DRAFTER round 128): the two-tier value 83002320 -- 3.0 drafts from 8 decoded sequences, 2.0 from 2 to 7, the
     * reference gate below 2: one sequence = the gate side, four in flight = the LOWER tier's budget; the plain text either way */
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", 83002320 } }, &st);
    CHECK_EQ(st, 200);
    same("dspark_conf 83002320 (two tiers), one sequence");
    same("dspark_conf 83002320 (two tiers), one sequence again");
    CHECK_EQ(fn4get()["switches"].value("dspark_conf", -9), 83002320);
    const json h3 = stats()["draft_conf"]["conf"];
    {
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            REQUIRE(calls[i].send(s.port, "POST", "/completion", completion(prompts[(size_t)i], 40).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
            if (t != plain[(size_t)i])
                fprintf(stderr, "    two tiers 83002320, four in flight, prompt %d\n    plain %s\n    split %s\n", i,
                        show(plain[(size_t)i]).c_str(), show(t).c_str());
            CHECK(t == plain[(size_t)i]);
        }
    }
    const json h4 = stats()["draft_conf"]["conf"];
    fprintf(stderr, "    two tiers: cycles %lld -> %lld, budget side %lld -> %lld, cuts %lld -> %lld\n",
            (long long)h3.value("split_cycles", (int64_t)0), (long long)h4.value("split_cycles", (int64_t)0),
            (long long)h3.value("split_hi", (int64_t)0), (long long)h4.value("split_hi", (int64_t)0),
            (long long)h3.value("cuts", (int64_t)0), (long long)h4.value("cuts", (int64_t)0));
    CHECK(h4.value("split_hi", (int64_t)0) > h3.value("split_hi", (int64_t)0));
    CHECK(h4.value("cuts", (int64_t)0) > h3.value("cuts", (int64_t)0));
    for (const int bad : { 122012330, 20002300, 652006330, 122006299, 10000000 }) {
        (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", bad } }, &st);
        CHECK_EQ(st, 400);
    }
    /* lever VF1L (DRAFTER round 237): dspark_conf_rows 17001 = the bound 1 + VF1 at 0.17 on the two-tier value's LOW side --
     * one sequence (below N1 = 2) runs VF1's cumulative cut in place of the gate (split_vf1 grows), four in flight still run the
     * lower tier's budget 2.0 (split_hi grows, split_vf1 only by the cycles below 2); the plain text either way */
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf_rows", 17001 } }, &st);
    CHECK_EQ(st, 200);
    same("dspark_conf 83002320 + dspark_conf_rows 17001 (VF1L), one sequence");
    same("dspark_conf 83002320 + dspark_conf_rows 17001 (VF1L), one sequence again");
    CHECK_EQ(fn4get()["switches"].value("dspark_conf_rows", -9), 17001);
    const json v1 = stats()["draft_conf"]["conf"];
    CHECK(v1.value("split_vf1", (int64_t)0) > h4.value("split_vf1", (int64_t)0));
    {
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            REQUIRE(calls[i].send(s.port, "POST", "/completion", completion(prompts[(size_t)i], 40).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
            if (t != plain[(size_t)i])
                fprintf(stderr, "    VF1L 17001 on 83002320, four in flight, prompt %d\n    plain %s\n    vf1l  %s\n", i,
                        show(plain[(size_t)i]).c_str(), show(t).c_str());
            CHECK(t == plain[(size_t)i]);
        }
    }
    const json v2 = stats()["draft_conf"]["conf"];
    fprintf(stderr, "    VF1L: cycles %lld -> %lld -> %lld, budget side %lld -> %lld -> %lld, low-side VF1 %lld -> %lld -> %lld\n",
            (long long)h4.value("split_cycles", (int64_t)0), (long long)v1.value("split_cycles", (int64_t)0),
            (long long)v2.value("split_cycles", (int64_t)0), (long long)h4.value("split_hi", (int64_t)0),
            (long long)v1.value("split_hi", (int64_t)0), (long long)v2.value("split_hi", (int64_t)0),
            (long long)h4.value("split_vf1", (int64_t)0), (long long)v1.value("split_vf1", (int64_t)0),
            (long long)v2.value("split_vf1", (int64_t)0));
    CHECK(v2.value("split_hi", (int64_t)0) > v1.value("split_hi", (int64_t)0));
    for (const int bad : { 65, 17065, 100000, -1 }) {
        (void)post(s.port, "/admin/fn4", json{ { "dspark_conf_rows", bad } }, &st);
        CHECK_EQ(st, 400);
    }
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf_rows", 1 } }, &st);   /* back to the bound the cases below assume */
    CHECK_EQ(st, 200);
    same("dspark_conf 83002320 + dspark_conf_rows 1, one sequence (VF1L off again)");
    CHECK_EQ(fn4get()["switches"].value("dspark_conf_rows", -9), 1);
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf_rows", 65 } }, &st);
    CHECK_EQ(st, 400);
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", 0 }, { "dspark_conf_rows", 0 } }, &st);
    CHECK_EQ(st, 200);
    /* refused: a value outside the set, and branches the drafter does not declare */
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", 3 } }, &st);
    CHECK_EQ(st, 400);
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", 400 } }, &st);
    CHECK_EQ(st, 400);
    (void)post(s.port, "/admin/fn4", json{ { "dspark_alt", 1 } }, &st);
    CHECK_EQ(st, 400);
    CHECK_EQ(s.stop(), 0);
    CHECK(has(s.output(), "draft trees: not asked -- RADIANCE_DEBUG_DRAFT_CONF"));
    CHECK(has(s.output(), "hashed confidence logits"));
}

/* Lever VLH3 (DRAFTER round 128): under lever DHD's head cut (RADIANCE_DRAFT_HEAD_CUT=1, fn4 draft_head_cut 1, the adaptive
 * window choosing D), a cycle that runs VLV form 2's budget keeps the whole block (the budget chooses among all its
 * positions); a gate cycle is cut as before. The greedy text stays the plain run's either way. */
TEST(a_budget_cycle_keeps_the_whole_block_under_the_head_cut) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> prompts;
    for (uint64_t i = 0; i < 4; ++i) prompts.push_back(prompt_ids(311 + i, 80 + 19 * i));
    std::vector<std::vector<int32_t>> plain;
    {
        Server s;
        REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "0", "--no-prefix-cache" }));
        for (const auto& p : prompts) plain.push_back(tokens_of(post(s.port, "/completion", completion(p, 40))));
        CHECK_EQ(s.stop(), 0);
    }
    Server s;
    REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "7", "--no-prefix-cache", "--max-num-seqs", "4" },
                    { "RADIANCE_DEBUG_DRAFT_CONF=1", "RADIANCE_FN4_DSPARK_CONF=1", "RADIANCE_DRAFT_HEAD_CUT=1" }));
    int st = 0;
    (void)post(s.port, "/admin/fn4", json{ { "draft_adaptive", 1 }, { "draft_head_cut", 1 } }, &st);
    CHECK_EQ(st, 200);
    auto four = [&](const char* what) {
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            REQUIRE(calls[i].send(s.port, "POST", "/completion", completion(prompts[(size_t)i], 40).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
            if (t != plain[(size_t)i])
                fprintf(stderr, "    %s, prompt %d\n    plain %s\n    got   %s\n", what, i, show(plain[(size_t)i]).c_str(),
                        show(t).c_str());
            CHECK(t == plain[(size_t)i]);
        }
    };
    four("gate 1 under the head cut, four in flight");
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", 330 } }, &st);
    CHECK_EQ(st, 200);
    four("budget 3.0 under the head cut, four in flight");
    (void)post(s.port, "/admin/fn4", json{ { "dspark_conf", 2330 } }, &st);   /* VLH: the budget from 2 decoded sequences */
    CHECK_EQ(st, 200);
    four("load split 2330 under the head cut, four in flight");
    CHECK_EQ(s.stop(), 0);
    const std::string out = s.output();
    const size_t at = out.rfind("lever DHD: ");
    if (!has(out, "lever DHD (RADIANCE_DRAFT_HEAD_CUT)") || at == std::string::npos) {
        fprintf(stderr, "    the test drafter takes no head cut here (no DHD line): only the plain text is checked\n");
        return;
    }
    const std::string line = out.substr(at, out.find('\n', at) - at);
    fprintf(stderr, "    %s\n", line.c_str());
    const size_t b = line.find(" budget cycles ran the whole block");
    REQUIRE(b != std::string::npos);
    size_t a = line.rfind(' ', b - 1);
    const long long kept = std::atoll(line.substr(a + 1, b - a - 1).c_str());
    CHECK(kept > 0);
}

/* Prompt lookup alone on a container that carries a draft head (DFlash2 here; DSpark on
 * deepseek41): --spec-ngram K leaves the head out -- the plugin is told (RadBuildCtx::
 * draft_head_off) and declares none of it, so the serve declares exactly the weights a plain one
 * does, and no tree is asked -- and lookup drafts alone, fixed window and adaptive. Greedy text
 * must equal one-token-a-step decoding, on a repetitive prompt and a code edit. */
TEST(spec_ngram_alone_leaves_a_draft_head_out_and_returns_the_plain_tokens) {
    REQUIRE(world().ok);
    const std::vector<int32_t> edit = tiny::byte_ids(
        "Rename total to acc in this function and keep the rest as it is.\n"
        "def add_all(xs):\n    total = 0\n    for x in xs:\n        total = total + x\n"
        "    return total\n\ndef add_all(xs):\n    acc = 0\n    for x in xs:\n");
    /* "declare: N ops, W weights, ..." -- W, the weights the plugin declared */
    auto weights = [](const std::string& log) {
        const size_t at = log.find("declare: ");
        if (at == std::string::npos) return std::string();
        const size_t w = log.find(" weights", at), c = log.rfind(", ", w);
        return (w == std::string::npos || c == std::string::npos || c < at) ? std::string()
                                                                            : log.substr(c + 2, w - c - 2);
    };
    Server plain;
    REQUIRE(plain.start(world().g31_df2, { "--num-speculative-tokens", "0", "--no-prefix-cache" }));
    const std::vector<std::string> kArms[] = {
        { "--spec-ngram", "4", "--no-prefix-cache" },
        { "--spec-ngram", "4", "--draft-window", "adaptive", "--no-prefix-cache" } };
    for (const std::vector<std::string>& arm : kArms) {
        Server ng;
        REQUIRE(ng.start(world().g31_df2, arm));
        const std::string log = ng.output();
        CHECK(has(log, "speculation: prompt lookup only (--spec-ngram 4) -- the container's draft head is left out"));
        CHECK(!has(log, "'dflash2' proposes"));
        CHECK(!has(log, "draft trees: asked"));
        CHECK(!weights(log).empty());
        CHECK_EQ(weights(log), weights(plain.output()));
        int64_t drafted = 0, accepted = 0;
        for (const std::vector<int32_t>* p : { &repetitive_prompt(), &edit }) {
            const std::vector<int32_t> ta = tokens_of(post(plain.port, "/completion", completion(*p, 48)));
            int status = 0;
            const json b = post(ng.port, "/completion", completion(*p, 48), &status);
            CHECK_EQ(status, 200);
            const std::vector<int32_t> tb = tokens_of(b);
            CHECK_EQ(ta.size(), (size_t)48);
            if (ta != tb)
                fprintf(stderr, "    g31_df2 %s plain %s\n    ngram %s\n", arm.size() > 3 ? arm[3].c_str() : "fixed",
                        show(ta).c_str(), show(tb).c_str());
            CHECK(ta == tb);
            drafted += std::max<int64_t>(timing(b, "draft_n"), 0);
            accepted += std::max<int64_t>(timing(b, "draft_n_accepted"), 0);
        }
        fprintf(stderr, "    g31_df2 lookup alone (%s): drafted %lld, accepted %lld\n",
                arm.size() > 3 ? arm[3].c_str() : "fixed", (long long)drafted, (long long)accepted);
        CHECK(drafted > 0);
        CHECK_EQ(ng.stop(), 0);
    }
    CHECK_EQ(plain.stop(), 0);
}

/* Depth 0 beside a draft head (sched/draft.h): the adaptive window may choose to draft nothing and
 * verify nothing where a measured plain step pays more, with probes at the drafting depth. It
 * changes only what a step verifies, so greedy text equals one-token-a-step decoding: started from
 * the environment with a probe every 2 cycles, so the head moves between 0 and its window within a
 * reply; switched off and on again in process. GET /admin/fn4 reports it as the scheduler runs it,
 * and the counters show the probes ran. DFlash2 drafts trees, which the hybrid cannot take (a tree
 * is verified only on a step issued ahead): refused by name. */
TEST(depth_zero_beside_a_draft_head_keeps_the_plain_text) {
    REQUIRE(world().ok);
    const std::vector<int32_t> edit = tiny::byte_ids(
        "Rename total to acc in this function and keep the rest as it is.\n"
        "def add_all(xs):\n    total = 0\n    for x in xs:\n        total = total + x\n"
        "    return total\n\ndef add_all(xs):\n    acc = 0\n    for x in xs:\n");
    const std::vector<int32_t> rnd = prompt_ids(61, 160);
    const std::vector<const std::vector<int32_t>*> prompts = { &repetitive_prompt(), &edit, &rnd };
    std::vector<std::vector<int32_t>> plain;
    {
        Server s;
        REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "0", "--no-prefix-cache" }));
        for (const std::vector<int32_t>* p : prompts)
            plain.push_back(tokens_of(post(s.port, "/completion", completion(*p, 48))));
        CHECK_EQ(s.stop(), 0);
    }
    Server s;
    REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "7", "--draft-window", "adaptive",
                                       "--no-prefix-cache" },
                    { "RADIANCE_DRAFT_DEPTH0=1", "RADIANCE_DRAFT_PROBE=2" }));
    CHECK(has(s.output(), "draft depth 0: a step drafts nothing and verifies nothing"));
    auto fn4get = [&]() {
        Call c;
        std::string out;
        CHECK_EQ(c.send(s.port, "GET", "/admin/fn4", "") ? c.read(&out) : -1, 200);
        return json::parse(out, nullptr, false);
    };
    const json g0 = fn4get();
    CHECK_EQ(g0["switches"].value("draft_adaptive", -9), 1);
    CHECK_EQ(g0["switches"].value("draft_depth0", -9), 1);
    CHECK_EQ(g0["switches"].value("draft_probe", -9), 2);
    CHECK_EQ(g0["switches"].value("draft_hybrid", -9), 0);
    auto run_all = [&](const char* arm) {
        for (size_t i = 0; i < prompts.size(); ++i) {
            int status = 0;
            const std::vector<int32_t> got = tokens_of(post(s.port, "/completion", completion(*prompts[i], 48),
                                                            &status));
            CHECK_EQ(status, 200);
            if (got != plain[i])
                fprintf(stderr, "    %s prompt %zu\n    plain %s\n    got   %s\n", arm, i, show(plain[i]).c_str(),
                        show(got).c_str());
            CHECK(got == plain[i]);
        }
    };
    run_all("depth0 (env)");
    const json g1 = fn4get();
    const int64_t probes = g1["draft"].value("probe_cycles", (int64_t)-1);
    fprintf(stderr, "    g31_df2 depth 0: %lld cycles at 0, %lld probe cycles, %lld moves\n",
            (long long)g1["draft"].value("zero_cycles", (int64_t)-1), (long long)probes,
            (long long)g1["draft"].value("zero_moves", (int64_t)-1));
    CHECK(probes > 0);
    int st = 0;
    (void)post(s.port, "/admin/fn4", json{ { "draft_depth0", 0 } }, &st);
    CHECK_EQ(st, 200);
    run_all("depth0 off");
    CHECK_EQ(fn4get()["switches"].value("draft_depth0", -9), 0);
    (void)post(s.port, "/admin/fn4", json{ { "draft_depth0", 1 }, { "draft_probe", 3 } }, &st);
    CHECK_EQ(st, 200);
    run_all("depth0 on again");
    CHECK_EQ(fn4get()["switches"].value("draft_depth0", -9), 1);
    CHECK_EQ(fn4get()["switches"].value("draft_probe", -9), 3);
    std::string body;
    {
        Call c;
        st = c.send(s.port, "POST", "/admin/fn4", R"({"draft_hybrid":1})") ? c.read(&body) : -1;
    }
    CHECK_EQ(st, 400);
    CHECK(has(body, "no draft head that drafts chains"));
    CHECK_EQ(s.stop(), 0);
}

/* The depth-0 context skip (fn4 draft_ctxskip, core/engine_draft.cpp) beside DFlash2's windowed block
 * drafter, under depth 0 forced (draft_depth0 2, a probe every 4 cycles): a plain step's context pass is
 * skipped and its tapped rows kept, and the drafter's window is refilled from them before each probe.
 * Greedy text equals one-token-a-step decoding with the skip on and off. Two fresh servers, the skip set
 * up on (1) and off (0), run the same requests in the same order, so their probes fall on the same steps:
 * every proposal the drafter publishes (-v, "proposes") is the same in both, i.e. the refilled window
 * is the window the per-step context passes write; the counters show steps skipped and refills run in
 * the first and none in the second, until the switch turns it on in process. Unset, nothing is set up:
 * no log line, no "ctxskip" report, and 1 is refused. */
TEST(the_depth_zero_context_skip_keeps_the_plain_text_and_the_drafters_window) {
    REQUIRE(world().ok);
    const std::vector<int32_t> edit = tiny::byte_ids(
        "Rename total to acc in this function and keep the rest as it is.\n"
        "def add_all(xs):\n    total = 0\n    for x in xs:\n        total = total + x\n"
        "    return total\n\ndef add_all(xs):\n    acc = 0\n    for x in xs:\n");
    const std::vector<int32_t> rnd = prompt_ids(61, 160);
    const std::vector<const std::vector<int32_t>*> prompts = { &repetitive_prompt(), &edit, &rnd };
    std::vector<std::vector<int32_t>> plain;
    {
        Server s;
        REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "0", "--no-prefix-cache" }));
        for (const std::vector<int32_t>* p : prompts)
            plain.push_back(tokens_of(post(s.port, "/completion", completion(*p, 64))));
        CHECK_EQ(s.stop(), 0);
    }
    const std::vector<std::string> args = { "--num-speculative-tokens", "7", "--draft-window", "adaptive",
                                            "--no-prefix-cache", "-v" };
    {
        Server u;
        REQUIRE(u.start(world().g31_df2, args, { "RADIANCE_DRAFT_DEPTH0=2", "RADIANCE_DRAFT_PROBE=4" }));
        CHECK(!has(u.output(), "draft context skip"));
        CHECK(has(u.output(), "draft depth 0 FORCED"));
        Call c;
        std::string out;
        CHECK_EQ(c.send(u.port, "GET", "/admin/fn4", "") ? c.read(&out) : -1, 200);
        CHECK(!has(out, "\"ctxskip\": {"));
        int st = 0;
        (void)post(u.port, "/admin/fn4", json{ { "draft_ctxskip", 1 } }, &st);
        CHECK_EQ(st, 400);
        CHECK_EQ(u.stop(), 0);
    }
    struct Arm { int64_t drafted = 0, accepted = 0, skipped = 0, refills = 0, rows = 0; std::string proposals; };
    auto fn4get = [](Server& s) {
        Call c;
        std::string out;
        CHECK_EQ(c.send(s.port, "GET", "/admin/fn4", "") ? c.read(&out) : -1, 200);
        return json::parse(out, nullptr, false);
    };
    auto proposals = [](const std::string& log, size_t from) {
        std::string o;
        size_t at = from;
        for (;;) {
            const size_t k = log.find(" proposes", at);
            if (k == std::string::npos) break;
            const size_t b = log.rfind('\n', k), e = log.find('\n', k);
            const size_t s0 = log.find("sequence ", b == std::string::npos ? 0 : b);
            o += log.substr(s0, (e == std::string::npos ? log.size() : e) - s0) + "\n";
            at = k + 9;
        }
        return o;
    };
    auto run_all = [&](Server& s, const char* arm) {
        const json a = fn4get(s);
        const size_t from = s.output().size();
        for (size_t i = 0; i < prompts.size(); ++i) {
            int status = 0;
            const std::vector<int32_t> got = tokens_of(post(s.port, "/completion", completion(*prompts[i], 64),
                                                            &status));
            CHECK_EQ(status, 200);
            if (got != plain[i])
                fprintf(stderr, "    %s prompt %zu\n    plain %s\n    got   %s\n", arm, i, show(plain[i]).c_str(),
                        show(got).c_str());
            CHECK(got == plain[i]);
        }
        const json b = fn4get(s);
        Arm r;
        r.drafted  = b["accept"].value("head_drafted", (int64_t)0) - a["accept"].value("head_drafted", (int64_t)0);
        r.accepted = b["accept"].value("head_accepted", (int64_t)0) - a["accept"].value("head_accepted", (int64_t)0);
        if (b.contains("ctxskip")) {
            r.skipped = b["ctxskip"].value("skipped_steps", (int64_t)0) - a["ctxskip"].value("skipped_steps", (int64_t)0);
            r.refills = b["ctxskip"].value("refill_passes", (int64_t)0) - a["ctxskip"].value("refill_passes", (int64_t)0);
            r.rows    = b["ctxskip"].value("refill_rows", (int64_t)0) - a["ctxskip"].value("refill_rows", (int64_t)0);
        }
        r.proposals = proposals(s.output(), from);
        fprintf(stderr, "    g31_df2 %s: head drafted %lld, accepted %lld; context passes skipped %lld, refills %lld "
                        "(%lld rows); %zu proposals\n", arm, (long long)r.drafted, (long long)r.accepted,
                (long long)r.skipped, (long long)r.refills, (long long)r.rows,
                (size_t)std::count(r.proposals.begin(), r.proposals.end(), '\n'));
        return r;
    };
    Server s1;
    REQUIRE(s1.start(world().g31_df2, args,
                     { "RADIANCE_DRAFT_DEPTH0=2", "RADIANCE_DRAFT_PROBE=4", "RADIANCE_DRAFT_CTXSKIP=1" }));
    CHECK(has(s1.output(), "draft context skip (RADIANCE_DRAFT_CTXSKIP=1"));
    const json g0 = fn4get(s1);
    CHECK_EQ(g0["switches"].value("draft_ctxskip", -9), 1);
    CHECK_EQ(g0["switches"].value("draft_depth0", -9), 2);
    CHECK_EQ(g0["ctxskip"].value("capable", -9), 1);
    const Arm on = run_all(s1, "ctxskip 1");
    CHECK(on.skipped > 0);
    CHECK(on.refills > 0);
    CHECK(on.rows > 0);
    CHECK(on.drafted > 0);
    CHECK_EQ(s1.stop(), 0);

    Server s0;
    REQUIRE(s0.start(world().g31_df2, args,
                     { "RADIANCE_DRAFT_DEPTH0=2", "RADIANCE_DRAFT_PROBE=4", "RADIANCE_DRAFT_CTXSKIP=0" }));
    CHECK(has(s0.output(), "draft context skip (RADIANCE_DRAFT_CTXSKIP=0"));
    CHECK_EQ(fn4get(s0)["switches"].value("draft_ctxskip", -9), 0);
    const Arm off = run_all(s0, "ctxskip 0");
    CHECK_EQ(off.skipped, 0);
    CHECK_EQ(off.refills, 0);
    /* The same probes over the same text: the refilled window proposes what the per-step one did. Each
     * proposal is the drafter's whole block whatever window the step then verifies (the adaptive D moves
     * with measured step times, so the drafted counts may differ); with no draft accepted every step
     * emits one token, so the probes fall on the same steps in both. */
    CHECK(!on.proposals.empty());
    if (on.accepted == 0 && off.accepted == 0) {
        if (on.proposals != off.proposals)
            fprintf(stderr, "    proposals differ:\n    on:\n%s    off:\n%s", on.proposals.substr(0, 2000).c_str(),
                    off.proposals.substr(0, 2000).c_str());
        CHECK(on.proposals == off.proposals);
    } else {
        fprintf(stderr, "    drafts were accepted (%lld / %lld): the probes may fall on other steps, proposals not "
                        "compared\n", (long long)on.accepted, (long long)off.accepted);
    }
    /* In process: on, and back to measured depth 0. */
    int st = 0;
    (void)post(s0.port, "/admin/fn4", json{ { "draft_ctxskip", 1 } }, &st);
    CHECK_EQ(st, 200);
    const Arm flip = run_all(s0, "ctxskip 0 -> 1");
    CHECK(flip.skipped > 0);
    CHECK_EQ(fn4get(s0)["switches"].value("draft_ctxskip", -9), 1);
    (void)post(s0.port, "/admin/fn4", json{ { "draft_depth0", 1 } }, &st);
    CHECK_EQ(st, 200);
    (void)run_all(s0, "ctxskip 1, depth0 1");
    CHECK_EQ(fn4get(s0)["switches"].value("draft_depth0", -9), 1);
    CHECK_EQ(s0.stop(), 0);
}

/* The runtime switches through a running server (POST /admin/fn4, runtime/fn4_switch.h): a change
 * is queued, applied at the next step release with every rank parked, and moves the epoch the
 * recorded passes are keyed by, so the passes before it are not played after it; the text stays
 * the same across the changes. GET reports what is applied, from its owner: a server with no draft
 * head reports the fixed window and refuses an adaptive one in the response; gg_gemv is libr4d's
 * (-1 where no loaded object serves it), and a value it does not know (3) is refused. */
TEST(the_runtime_switches_apply_at_a_step_release_and_keep_the_text) {
    REQUIRE(world().ok);
    Server s;
    REQUIRE(s.start(world().qwen35, kPlain));
    auto get = [&]() {
        Call c;
        std::string out;
        const int st = c.send(s.port, "GET", "/admin/fn4", "") ? c.read(&out) : -1;
        CHECK_EQ(st, 200);
        return json::parse(out, nullptr, false);
    };
    const json req = completion(prompt_ids(71, 120), 32);
    const json g0 = get();
    CHECK_EQ(g0.value("epoch", -1), 0);
    CHECK_EQ(g0.value("draft_capable", -9), 0);
    CHECK_EQ(g0["switches"].value("draft_adaptive", -9), 0);
    CHECK_EQ(g0["switches"].value("aql_acq", -9), 0);
    const int gg0 = g0["switches"].value("gg_gemv", -9);
    const bool gg = gg0 >= 0;   /* a loaded libr4d serves it */
    CHECK(gg0 == -1 || gg0 == 0);
    const std::vector<int32_t> a = tokens_of(post(s.port, "/completion", req));
    int st = 0;
    std::string body;
    {
        Call c;
        st = c.send(s.port, "POST", "/admin/fn4", R"({"draft_adaptive":1})") ? c.read(&body) : -1;
    }
    CHECK_EQ(st, 400);
    CHECK(has(body, "cannot run the adaptive window"));
    (void)post(s.port, "/admin/fn4", json{ { "gg_gemv", 3 } }, &st);
    CHECK_EQ(st, 400);
    /* Depth 0 and the hybrid need a drafting head: refused here, reported off. */
    (void)post(s.port, "/admin/fn4", json{ { "draft_depth0", 1 } }, &st);
    CHECK_EQ(st, 400);
    (void)post(s.port, "/admin/fn4", json{ { "draft_hybrid", 1 } }, &st);
    CHECK_EQ(st, 400);
    CHECK_EQ(g0["switches"].value("draft_depth0", -9), 0);
    CHECK_EQ(g0["switches"].value("draft_hybrid", -9), 0);
    CHECK_EQ(g0["switches"].value("draft_hybrid_match", -9), 8);
    json on = { { "epoch_bump", 1 }, { "aql_acq", 1 } };
    if (gg) on["gg_gemv"] = 1;
    const json p = post(s.port, "/admin/fn4", on, &st);
    CHECK_EQ(st, 200);
    CHECK_EQ(p["pending"].value("aql_acq", -9), 1);
    const std::vector<int32_t> b = tokens_of(post(s.port, "/completion", req));
    const json g1 = get();
    CHECK_EQ(g1.value("epoch", -1), 1);
    CHECK(g1.value("applied_step", -1) >= 0);
    CHECK(g1["pending"].empty());
    CHECK_EQ(g1["switches"].value("aql_acq", -9), 1);
    CHECK_EQ(g1["switches"].value("gg_gemv", -9), gg ? 1 : -1);
    json off = { { "aql_acq", 0 } };
    if (gg) off["gg_gemv"] = 0;
    (void)post(s.port, "/admin/fn4", off, &st);
    CHECK_EQ(st, 200);
    const std::vector<int32_t> c = tokens_of(post(s.port, "/completion", req));
    const json g2 = get();
    CHECK_EQ(g2.value("epoch", -1), 2);
    CHECK_EQ(g2["switches"].value("aql_acq", -9), 0);
    CHECK_EQ(g2["switches"].value("gg_gemv", -9), gg ? 0 : -1);
    CHECK_EQ(a.size(), (size_t)32);
    CHECK(a == b);
    CHECK(a == c);
    (void)post(s.port, "/admin/fn4", json{ { "no_such_switch", 1 } }, &st);
    CHECK_EQ(st, 400);
    CHECK_EQ(s.stop(), 0);
    CHECK(has(s.output(), "fn4: switches"));
    fprintf(stderr, "    runtime switches: gg_gemv %s on this host\n", gg ? "served (libr4d loaded)" : "not served");
}

/* The row a running server's /diagnostics reports for `option`, or null. */
json config_row(int port, const std::string& option) {
    Call c;
    std::string out;
    if (!c.send(port, "GET", "/diagnostics", "") || c.read(&out) != 200) return json();
    const json d = json::parse(out, nullptr, false);
    if (!d.is_object() || !d.contains("configuration")) return json();
    for (const json& r : d["configuration"])
        if (r.value("option", "") == option) return r;
    return json();
}

/* --checkpoint-slots auto, the default, sizes the snapshot store from --max-num-seqs and what the
 * retention policy keeps for a --max-model-len session (the tiny hybrid's 4096 tokens are two
 * 2048-token intervals: 2 snapshots, 3 a sequence), says so on its startup line and reports the
 * count it chose with the reason. A count given on the command line is taken as it stands; a model
 * with nothing to snapshot, or a server without a prefix cache, resolves to none. */
TEST(the_snapshot_store_is_sized_by_auto_unless_a_count_is_given) {
    REQUIRE(world().ok);
    const struct Case {
        std::string World::*model;
        std::vector<std::string> args;
        const char* value;
        const char* source;
        const char* why;
        const char* line;
    } kCases[] = {
        { &World::qwen35, {}, "768", "auto", "3 a sequence for --max-num-seqs 256",
          "checkpoint slots: auto: 768 linear-state snapshot(s) of " },
        { &World::qwen35, { "--max-num-seqs", "4" }, "12", "auto",
          "geometric-backoff keeps 2 for a 4096-token session at a 2048-token interval",
          "checkpoint slots: auto: 12 linear-state snapshot(s) of " },
        { &World::qwen35, { "--max-num-seqs", "4", "--checkpoint-slots", "auto" }, "12",
          "command line", "3 a sequence", "checkpoint slots: auto: 12 " },
        { &World::qwen35,
          { "--max-num-seqs", "4", "--checkpoint-policy", "keep-all", "--checkpoint-interval", "256" },
          "68", "auto", "keep-all keeps 16 for a 4096-token session at a 256-token interval",
          "checkpoint slots: auto: 68 " },
        { &World::qwen35, { "--max-num-seqs", "4", "--checkpoint-slots", "5" }, "5", "command line",
          "", "checkpoint slots: 5 linear-state snapshot(s) of " },
        { &World::qwen35, { "--max-num-seqs", "4", "--no-prefix-cache" }, "0", "auto",
          "prefix caching is off", "" },
        { &World::llama, { "--max-num-seqs", "4" }, "0", "auto",
          "the model keeps no linear or sliding-window state", "" },
        { &World::lfm2, { "--max-num-seqs", "4" }, "12", "auto", "3 a sequence for --max-num-seqs 4",
          "checkpoint slots: auto: 12 linear-state snapshot(s) of 512 B " },
    };
    for (const Case& k : kCases) {
        Server s;
        REQUIRE(s.start(world().*k.model, k.args));
        const json row = config_row(s.port, "--checkpoint-slots");
        const std::string log = s.output();
        std::string args;
        for (const std::string& a : k.args) args += " " + a;
        const bool ok = row.is_object() && row.value("value", "") == k.value &&
                        row.value("source", "") == k.source &&
                        row.value("why", "").find(k.why) != std::string::npos &&
                        has(log, k.line);
        if (!ok)
            fprintf(stderr, "    %s:%s\n    row %s\n%s\n", (world().*k.model).c_str(), args.c_str(),
                    row.dump().c_str(), tail(log, 12).c_str());
        CHECK(ok);
        CHECK_EQ(s.stop(), 0);
    }
}

/* A snapshot store that cannot be had stops the start, naming --checkpoint-slots, the size and
 * what to change; served without it, every prefix hit on a hybrid model would prefill from the
 * start. The largest count the flag takes is more bytes than a 64-bit size says, whatever a slot's
 * size, so this needs no host short of memory. */
TEST(a_snapshot_store_that_cannot_be_had_stops_the_start) {
    REQUIRE(world().ok);
    const std::string n = "9223372036854775807";
    const Ran r = radiance(world().qwen35, { "--host", "127.0.0.1", "--port", "0",
                                             "--checkpoint-slots", n }, {}, 60);
    const std::string want = "checkpoint slots: " + n + " linear-state snapshot(s) of ";
    if (r.status == 0 || r.status == 124 || !has(r.log, want))
        fprintf(stderr, "    exited %d:\n%s\n", r.status, tail(r.log, 20).c_str());
    CHECK(r.status != 0);
    CHECK(r.status != 124);
    CHECK(has(r.log, want));
    CHECK(has(r.log, "more than 8 EiB of pinned host memory, which no host has"));
    CHECK(has(r.log, "pass --checkpoint-slots 0"));
}

/* Without a drafter the scheduler issues each step's forward pass behind the previous one, before
 * that one commits (Scheduler::step_next), so the decode in the cases above ran through it. This
 * pins that it did, and that prompt lookup, which reads the committed sequence, turns it off. */
TEST(decoding_without_a_drafter_issues_steps_ahead) {
    REQUIRE(world().ok);
    Server plain, spec;
    REQUIRE(plain.start(world().lfm2, kPlain));
    REQUIRE(spec.start(world().lfm2, kSpec));
    const std::vector<int32_t> p = prompt_ids(5, 80);
    CHECK(tokens_of(post(plain.port, "/completion", completion(p, 32))) ==
          tokens_of(post(spec.port, "/completion", completion(p, 32))));
    const double ahead = metric(plain.port, "radiance:engine_steps_ahead_total");
    if (!(ahead > 0)) fprintf(stderr, "    steps ahead %g\n", ahead);
    CHECK(ahead > 0);
    CHECK_EQ(metric(spec.port, "radiance:engine_steps_ahead_total"), 0.0);
    CHECK_EQ(plain.stop(), 0);
    CHECK_EQ(spec.stop(), 0);
}

/* The step that emits a request's last token issues nothing behind it: a step issued ahead for a
 * request the commit then finishes verifies nothing, and the next request would wait out its
 * forward pass. A reply of 32 tokens is the prefill's token and 31 decode steps, each
 * issued ahead of the one before it, and no 32nd. Twice, so the second request starts behind the
 * first's last step. */
TEST(a_requests_last_step_issues_no_step_ahead) {
    REQUIRE(world().ok);
    Server plain;
    REQUIRE(plain.start(world().lfm2, kPlain));
    for (uint64_t seed : { 6, 7 }) {
        const std::vector<int32_t> t =
            tokens_of(post(plain.port, "/completion", completion(prompt_ids(seed, 80), 32)));
        CHECK_EQ(t.size(), (size_t)32);
    }
    const double decode = metric(plain.port, "radiance:engine_steps_decode_total");
    const double ahead = metric(plain.port, "radiance:engine_steps_ahead_total");
    if (decode != 62.0 || ahead != 62.0)
        fprintf(stderr, "    decode steps %g, issued ahead %g\n", decode, ahead);
    CHECK_EQ(decode, 62.0);
    CHECK_EQ(ahead, 62.0);
    CHECK_EQ(plain.stop(), 0);
}

/* Decoding a token runs the recurrent kernels over one row; prefilling it runs the chunked ones
 * over the whole prompt. Each decoded position's probabilities must be what a cold prefill of the
 * prompt and the tokens before it gives: exactly where both paths compute each row the same way
 * (attention, the short convolution, the fp8 linears), and within rounding for the gated delta
 * net, whose chunked scan is another algorithm than the recurrence and keeps its within-chunk
 * inverse in bf16 (up to about 0.03 in a log-probability on this model). A state never cleared,
 * written to another slot or read before its chunk boundary is off by far more. */
TEST(a_decoded_token_has_the_probabilities_prefilling_it_gives) {
    REQUIRE(world().ok);
    const struct { const char* name; std::string World::*model; double tol; } kRuns[] = {
        { "lfm2", &World::lfm2, 0.0 }, { "gemma4", &World::gemma4, 0.0 },
        { "llama_fp8", &World::llama_rad, 0.0 }, { "qwen35", &World::qwen35, 0.1 } };
    const std::vector<int32_t> p = prompt_ids(31, 120);
    for (const auto& run : kRuns) {
        Server s;
        REQUIRE(s.start(world().*run.model, kPlain));
        const json solo = post(s.port, "/completion", completion(p, 24, 0.0, 0, 2));
        const std::vector<int32_t> out = tokens_of(solo);
        REQUIRE_EQ(out.size(), (size_t)24);
        for (size_t k : { 1, 9, 23 }) {
            std::vector<int32_t> q = p;
            q.insert(q.end(), out.begin(), out.begin() + (long)k);
            const json cold = post(s.port, "/completion", completion(q, 1, 0.0, 0, 2));
            const json& a = solo["completion_probabilities"][k]["top_logprobs"];
            const json& b = cold["completion_probabilities"][0]["top_logprobs"];
            REQUIRE(a.size() == 2 && b.size() == 2);
            const double d =
                std::fabs(a[0]["logprob"].get<double>() - b[0]["logprob"].get<double>());
            const bool same_top = a[0]["id"] == b[0]["id"];
            const double gap = a[0]["logprob"].get<double>() - a[1]["logprob"].get<double>();
            if (!(d <= run.tol && (same_top || gap < 2 * run.tol)))
                fprintf(stderr, "    %s at %zu: decoded %s, prefilled %s\n", run.name, k,
                        a.dump().c_str(), b.dump().c_str());
            CHECK(d <= run.tol);
            CHECK(same_top || gap < 2 * run.tol);
        }
        CHECK_EQ(s.stop(), 0);
    }
}

/* A pool that holds the longest request but fewer tokens than four reach together preempts by
 * recompute: the victim is prefilled again from prompt ++ its output so far and continues. Its
 * stream must neither repeat nor skip a token, and no request may fail while the pool could hold
 * it alone. Gemma 4, because there the prefill that replays decoded tokens computes them exactly
 * as decoding did (see a_decoded_token_has_the_probabilities_prefilling_it_gives). */
TEST(preemption_by_recompute_continues_each_stream_exactly) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> prompts;
    for (uint64_t i = 0; i < 4; ++i) prompts.push_back(prompt_ids(200 + i, 220 + 20 * i));
    std::vector<std::vector<int32_t>> alone;
    {
        Server s;
        REQUIRE(s.start(world().gemma4_kv, kPlain));
        for (const auto& p : prompts)
            alone.push_back(tokens_of(post(s.port, "/completion", completion(p, 48))));
        CHECK_EQ(s.stop(), 0);
    }
    std::vector<std::string> args = kPlain;
    for (const std::string& a : small_pool_args()) args.push_back(a);
    /* This case exists to exercise preemption-by-recompute itself, so the fresh-room gate (which
     * deliberately admits a whole prompt and avoids that preemption) is off here. */
    args.push_back("--prefill-room-gate"); args.push_back("off");
    auto pool_at = [&](int mib) -> int64_t {
        Server probe;
        probe.quiet = true;
        if (!probe.start(world().gemma4_kv, args, device_env(mib))) return -1;
        return pool_tokens(probe.output());   /* killed on scope exit; it served nothing */
    };
    int64_t longest = 0, together = 0;
    for (const auto& p : prompts) {
        longest = std::max<int64_t>(longest, (int64_t)p.size() + 48);
        together += (int64_t)p.size() + 48;
    }
    int64_t pool = 0;
    std::string why;
    const int mib = small_device(pool_at, longest, together, true, &pool, &why);
    if (!mib) fprintf(stderr, "    no small pool: %s\n", why.c_str());
    REQUIRE(mib > 0);
    Server s;
    REQUIRE(s.start(world().gemma4_kv, args, device_env(mib)));
    Call calls[4];
    for (int i = 0; i < 4; ++i)
        REQUIRE(calls[i].send(s.port, "POST", "/completion", completion(prompts[i], 48).dump()));
    for (int i = 0; i < 4; ++i) {
        std::string body;
        CHECK_EQ(calls[i].read(&body), 200);
        const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
        if (t != alone[(size_t)i])
            fprintf(stderr, "    prompt %d\n    alone    %s\n    together %s\n", i,
                    show(alone[(size_t)i]).c_str(), show(t).c_str());
        CHECK(t == alone[(size_t)i]);
    }
    const double n = metric(s.port, "vllm:num_preemptions_total");
    if (!(n > 0))
        fprintf(stderr, "    %d MiB, a pool of %lld tokens, preempted %g times\n", mib,
                (long long)pool, n);
    CHECK(n > 0);
    CHECK_EQ(s.stop(), 0);
}

/* ================================================================== image generation */

namespace {

/* The tiny Qwen-Image pipeline (tiny_model.h: QwenImage) as rad-convert makes it containers, the
 * bf16 one and the one whose DiT linears are block fp8, written once per process. Empty when a
 * step fails. */
struct QwenImageContainers {
    tiny::TempDir dir{ "e2e_qimg", std::getenv("RAD_E2E_KEEP") != nullptr };
    std::string pipeline, bf16, fp8;   /* the diffusers folder, and its two containers */
    QwenImageContainers() {
        const std::string p = dir / "qwen_image";
        if (!dir.ok() || mkdir(p.c_str(), 0755) != 0 || !tiny::write_qwen_image(p, {}) ||
            !tiny::write_text(dir / "fp8.recipe", tiny::kQwenImageFp8Recipe))
            return;
        for (const bool q : { false, true }) {
            const std::string rad = dir / (q ? "qwen_image_fp8.rad" : "qwen_image.rad");
            std::vector<std::string> argv = { RAD_E2E_CONVERT, p, "-o", rad };
            if (q) { argv.push_back("--recipe"); argv.push_back(dir / "fp8.recipe"); }
            std::string log;
            const int st = tiny::run(argv, engine_env(), &log);
            if (st != 0) {
                fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(log).c_str());
                return;
            }
            (q ? fp8 : bf16) = rad;
        }
        pipeline = p;
    }
};

const QwenImageContainers& qwen_image() {
    static QwenImageContainers c;
    return c;
}

/* One picture through the images API, and its pixels. */
struct Picture {
    int status = -1;
    std::string why;
    std::string png;
    std::vector<uint8_t> rgba;
    std::string log;
};

/* A 64 x 64 picture of `prompt` from a server on `kernels`: as a deployment runs it (no reference
 * library) unless `reference`, on a host device large enough for the buffers the plugin sizes for
 * its largest picture. */
Picture generate(const std::string& model, const std::vector<std::string>& kernels,
                 bool reference, uint64_t seed, int steps, double cfg = 0.0) {
    Picture p;
    Server s;
    s.serving = !reference;
    std::vector<std::string> args = { "--kernels" };
    std::string ks;
    for (const std::string& k : kernels) ks += (ks.empty() ? "" : ",") + k;
    args.push_back(ks);
    if (!s.start(model, args, device_env(2048))) {
        p.log = s.output();
        return p;
    }
    json req = { { "prompt", "a red cat on a blue mat" }, { "size", "64x64" }, { "seed", seed },
                 { "num_inference_steps", steps }, { "output_format", "png" } };
    if (cfg > 0) {
        req["negative_prompt"] = "a dark river";
        req["true_cfg_scale"] = cfg;
    }
    const json r = post(s.port, "/v1/images/generations", req, &p.status, &p.why);
    if (p.status == 200 && r.is_object() && r.contains("data") && r["data"].size() == 1) {
        std::vector<uint8_t> bytes;
        if (rad::server::base64_decode(r["data"][0].value("b64_json", std::string()), &bytes)) {
            p.png.assign(bytes.begin(), bytes.end());
            rad::mm::FrameRGBA f;
            std::string why;
            if (rad::mm::decode_image_rgba(bytes.data(), bytes.size(), 1 << 20, &f, &why) == RAD_OK &&
                f.w == 64 && f.h == 64)
                p.rgba = std::move(f.rgba);
        }
    }
    s.stop();
    p.log = s.output();
    if (p.status != 200 || p.rgba.empty())
        fprintf(stderr, "    %s: status %d%s%s, %zu pixel bytes:\n%s\n", ks.c_str(), p.status,
                p.why.empty() ? "" : " -- ", p.why.c_str(), p.rgba.size(), tail(p.log, 20).c_str());
    return p;
}

/* Peak signal to noise of two pictures' bytes, in dB (infinite when equal). */
double psnr(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double se = 0;
    for (size_t i = 0; i < a.size(); ++i) se += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
    return se == 0 ? INFINITY : 10.0 * std::log10(255.0 * 255.0 * (double)a.size() / se);
}

}  /* namespace */

/* Qwen-Image on the host backend with libavx alone, no reference library loaded: every op the
 * generator declares has a libavx row, the picture comes back, a seed repeats it byte for byte, and
 * it agrees with libref's within rounding (the two libraries round the DiT's and the decoder's
 * products in different orders). Another seed gives another picture, so the agreement is not two
 * constant images. Guidance runs a second, negative conditioning beside the first; the fp8
 * container takes the fused fp8 norm, the fp8 GEMMs and the int8 attention scores. */
TEST(qwen_image_generates_on_libavx_alone_as_on_libref) {
#if defined(__x86_64__)
    NEED_ARTIFACT(RAD_E2E_HOME "/kernels/libavx.so");
#else
    SKIP("libavx is x86-64 only");
#endif
    if (!rad::mm::decoder_available()) SKIP("this build has no image codec");
    const QwenImageContainers& q = qwen_image();
    REQUIRE(!q.bf16.empty() && !q.fp8.empty());
    for (const std::string* model : { &q.bf16, &q.fp8 })
        for (const double cfg : { 0.0, 3.0 }) {
            const Picture a = generate(*model, { "libavx" }, false, 7, 3, cfg);
            const Picture b = generate(*model, { "libavx" }, false, 7, 3, cfg);
            const Picture c = generate(*model, { "libavx" }, false, 8, 3, cfg);
            const Picture ref = generate(*model, { "libref" }, true, 7, 3, cfg);
            REQUIRE(!a.rgba.empty() && !b.rgba.empty() && !c.rgba.empty() && !ref.rgba.empty());
            CHECK(a.png == b.png);
            const double same = psnr(a.rgba, ref.rgba), other = psnr(a.rgba, c.rgba);
            fprintf(stderr, "    %s, cfg %.0f: libavx against libref %.1f dB, against another "
                    "seed %.1f dB\n", model == &q.fp8 ? "fp8" : "bf16", cfg, same, other);
            CHECK(same > 40.0);
            CHECK(other < 30.0);
        }
}

/* A diffusers pipeline served as it is, unconverted: its tokenizer sits in the pipeline's own
 * folder, not beside the model's config, and the picture is the bf16 container's byte for byte,
 * since the container holds the same bf16 weights the loader reads from the pipeline. */
TEST(an_unconverted_qwen_image_pipeline_serves_the_containers_picture) {
#if defined(__x86_64__)
    NEED_ARTIFACT(RAD_E2E_HOME "/kernels/libavx.so");
#else
    SKIP("libavx is x86-64 only");
#endif
    if (!rad::mm::decoder_available()) SKIP("this build has no image codec");
    const QwenImageContainers& q = qwen_image();
    REQUIRE(!q.pipeline.empty() && !q.bf16.empty());
    const Picture direct = generate(q.pipeline, { "libavx" }, false, 7, 3);
    const Picture conv = generate(q.bf16, { "libavx" }, false, 7, 3);
    REQUIRE(!direct.rgba.empty() && !conv.rgba.empty());
    CHECK(direct.png == conv.png);
}

namespace {
json nemotron_fixture(const char* name) {
    return json::parse(tiny::read_text(std::string(RAD_GOLDEN_FIXTURES) + "/" + name));
}

/* The same BF16 parameters as the component oracle, now read by the real checkpoint loader.
 * Extra vocabulary rows only make the byte tokenizer usable for HTTP input; the oracle cases
 * use the original 32 rows. No test executor or media adapter participates in these tests. */
bool write_nemotron(const std::string& dir, bool rerank = false) {
    json weights = nemotron_fixture("nemotron35.json")["weights"];
    weights.update(nemotron_fixture("nemotron35_vision.json")["weights"]);
    if (rerank)
        weights["language_model.score.weight"] = nemotron_fixture("nemotron35_rerank.json")["head"];
    std::vector<tiny::Tensor> ts;
    for (auto it = weights.begin(); it != weights.end(); ++it) {
        auto shape = it.value()["shape"].get<std::vector<int64_t>>();
        auto bits = it.value()["bf16"].get<std::vector<uint16_t>>();
        if (it.key() == "language_model.embed_tokens.weight") {
            shape[0] = 320;
            const auto original = bits;
            for (int row = 32; row < 320; ++row)
                bits.insert(bits.end(), original.begin() + row % 32 * 16,
                            original.begin() + (row % 32 + 1) * 16);
        }
        const std::string key =
            (rerank && it.key() != "language_model.score.weight" ? "model." : "") + it.key();
        tiny::Tensor t{key, "BF16", shape, {}};
        t.bytes.resize(bits.size() * 2);
        std::memcpy(t.bytes.data(), bits.data(), t.bytes.size());
        ts.push_back(std::move(t));
    }
    json rope = {{"rope_type", "yarn"},
                 {"rope_theta", 1e6},
                 {"factor", 16.0},
                 {"original_max_position_embeddings", 16384},
                 {"beta_fast", 32.0},
                 {"beta_slow", 1.0},
                 {"mscale", 1.0},
                 {"mscale_all_dim", 1.0},
                 {"llama_4_scaling_beta", 0.1}};
    json tc = {{"model_type", "ministral3"},
               {"hidden_size", 16},
               {"intermediate_size", 32},
               {"num_hidden_layers", 2},
               {"num_attention_heads", 4},
               {"num_key_value_heads", 1},
               {"head_dim", 128},
               {"vocab_size", 320},
               {"max_position_embeddings", 262144},
               {"rms_norm_eps", 1e-5},
               {"hidden_act", "silu"},
               {"is_causal", false},
               {"use_cache", false},
               {"sliding_window", nullptr},
               {"rope_parameters", rope},
               {"bos_token_id", 1},
               {"eos_token_id", 2},
               {"pad_token_id", 11}};
    json vc = {{"model_type", "pixtral"},
               {"hidden_size", 64},
               {"intermediate_size", 96},
               {"num_hidden_layers", 2},
               {"num_attention_heads", 1},
               {"head_dim", 64},
               {"patch_size", 14},
               {"image_size", 1540},
               {"num_channels", 3},
               {"hidden_act", "silu"},
               {"rope_parameters", {{"rope_type", "default"}, {"rope_theta", 10000.0}}}};
    json config = {{"architectures", {"Mistral3Model"}},
                   {"model_type", "mistral3"},
                   {"is_causal", false},
                   {"text_config", tc},
                   {"vision_config", vc},
                   {"image_token_index", 10},
                   {"spatial_merge_size", 2},
                   {"multimodal_projector_bias", false},
                   {"projector_hidden_act", "gelu"},
                   {"vision_feature_layer", -1}};
    if (rerank) {
        config["architectures"] = {"Mistral3ForSequenceClassification"};
        config["pooling"] = "avg";
        config["text_config"]["pooling"] = "avg";
    }
    json tok = json::parse(tiny::tokenizer_json());
    json vocab = json::object();
    for (int c = 0; c < 256; ++c)
        vocab[tiny::byte_symbol(c)] = 32 + c;
    vocab[tiny::byte_symbol(' ')] = 5;
    const int letter_ids[] = {3, 4, 7, 8, 9, 6};
    for (int i = 0; i < 6; ++i)
        vocab[std::string(1, 'A' + i)] = letter_ids[i];
    tok["added_tokens"] = json::array();
    for (const auto& [s, id] : std::vector<std::pair<std::string, int>>{{"<s>", 1},
                                                                        {"</s>", 2},
                                                                        {"<pad>", 11},
                                                                        {"[IMG]", 10},
                                                                        {"[IMG_BREAK]", 12},
                                                                        {"[IMG_END]", 13}}) {
        vocab[s] = id;
        tok["added_tokens"].push_back({{"id", id},
                                       {"content", s},
                                       {"special", true},
                                       {"single_word", false},
                                       {"lstrip", false},
                                       {"rstrip", false},
                                       {"normalized", false}});
    }
    tok["model"]["vocab"] = std::move(vocab);
    return tiny::write_text(dir + "/config.json", config.dump()) &&
           tiny::write_safetensors(dir + "/model.safetensors", ts) &&
           tiny::write_text(dir + "/tokenizer.json", tok.dump()) &&
           tiny::write_text(dir + "/config_sentence_transformers.json",
                            R"({"prompts":{"query":"AB","document":"CE"}})");
}

// Opt-in hardware checks reuse the same endpoint fixtures and gates. The default suite stays
// on CPU; no unrelated test sees this switch.
bool nemotron_device() {
    const char* e = std::getenv("RAD_NEMOTRON_DEVICE");
    return e && *e && *e != '0';
}
std::vector<const char*> nemotron_kernels() {
    return nemotron_device() ? std::vector<const char*>{"libr4d,libavx"}
                             : std::vector<const char*>{"libref", "libavx"};
}
std::string nemotron_device_env() {
    const char* index = std::getenv("RAD_NEMOTRON_DEVICE_INDEX");
    return std::string("ROCR_VISIBLE_DEVICES=") + (index && *index ? index : "0");
}
std::vector<std::string> nemotron_env() {
    return nemotron_device() ? std::vector<std::string>{nemotron_device_env()}
                             : std::vector<std::string>{};
}

const std::vector<std::string> nemotron_args = {
    "--max-num-seqs",  "4",  "--max-num-batched-tokens", "64",
    "--max-model-len", "64", "--mm-max-patches",         "64"};

std::vector<float> embedding_reply(int port, const json& body, int row = 0) {
    int status = 0;
    const auto reply = post(port, "/v1/embeddings", body, &status);
    if (status != 200) fprintf(stderr, "    embedding HTTP %d: %s\n", status, reply.dump().c_str());
    CHECK_EQ(status, 200);
    if (status != 200 || !reply.contains("data") || row >= (int)reply["data"].size()) return {};
    return reply["data"][row]["embedding"].get<std::vector<float>>();
}

void check_embedding(const std::vector<float>& got, std::vector<float> want, int dims = 16,
                     double max_l2 = 0.01) {
    REQUIRE_EQ(got.size(), (size_t)dims);
    want.resize((size_t)dims);
    double n = 0, dot = 0, err = 0, gn = 0;
    for (float v : want)
        n += (double)v * v;
    for (int i = 0; i < dims; ++i) {
        want[(size_t)i] /= (float)std::sqrt(n);
        dot += (double)got[(size_t)i] * want[(size_t)i];
        const double d = got[(size_t)i] - want[(size_t)i];
        err += d * d;
        gn += (double)got[(size_t)i] * got[(size_t)i];
    }
    CHECK(std::abs(gn - 1) < 1e-5);
    if (dot / std::sqrt(gn) < 0.9995 || std::sqrt(err) > max_l2)
        fprintf(stderr, "    embedding cosine %.9g, normalized L2 error %.9g\n",
                dot / std::sqrt(gn), std::sqrt(err));
    CHECK(dot / std::sqrt(gn) >= 0.9995);
    CHECK(std::sqrt(err) <= max_l2);
}

json nemotron_image(const json& spec) {
    const int f = spec["f"], h = spec["h"], w = spec["w"];
    std::vector<uint8_t> rgb((size_t)h * w * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c) {
                uint64_t z = (uint64_t)f * 0x9E3779B97F4A7C15ull +
                             (uint64_t)y * 0xBF58476D1CE4E5B9ull +
                             (uint64_t)x * 0x94D049BB133111EBull +
                             (uint64_t)c * 0x2545F4914F6CDD1Dull + 12345ull;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                rgb[((size_t)y * w + x) * 3 + c] = (uint8_t)((z ^ (z >> 31)) & 255);
            }
    std::vector<uint8_t> png;
    std::string why;
    if (rad::mm::encode_image(rgb.data(), w, h, 3, "png", 0, &png, &why) < 0) return nullptr;
    return {
        {"type", "image_url"},
        {"image_url",
         {{"url", "data:image/png;base64," + rad::server::base64_encode(png.data(), png.size())}}}};
}
} // namespace

TEST(nemotron35_endpoint_refuses_custom_template_overrides) {
    tiny::TempDir d("e2e_nemotron_template");
    REQUIRE(d.ok());
    REQUIRE(write_nemotron(d.path));
    const std::string path = d.path + "/override.jinja";
    REQUIRE(tiny::write_text(path, "{{ messages[0]['content'] }}"));
    for (const char* kernels : nemotron_kernels()) {
#if !defined(__x86_64__)
        if (std::string(kernels) == "libavx") continue;
#endif
        Server s;
        s.quiet = true;
        auto args = nemotron_args;
        args.insert(args.end(), {"--kernels", kernels, "--override-chat-template", path});
        CHECK(!s.start(d.path, args, nemotron_env()));
        CHECK(s.output().find("--override-chat-template is not supported for this model") !=
              std::string::npos);
        CHECK(s.stop() != 0);
    }
}

TEST(nemotron35_endpoint_loads_the_oracle_weights_and_pools_ragged_inputs) {
    tiny::TempDir d("e2e_nemotron");
    REQUIRE(d.ok());
    REQUIRE(write_nemotron(d.path));
    const auto fixture = nemotron_fixture("nemotron35.json");
    for (const char* kernels : nemotron_kernels()) {
#if !defined(__x86_64__)
        if (std::string(kernels) == "libavx") continue;
#endif
        Server s;
        auto args = nemotron_args;
        args.insert(args.end(), {"--kernels", kernels});
        if (!s.start(d.path, args, nemotron_env())) {
            fprintf(stderr, "    complete Nemotron startup log:\n%s\n", s.output().c_str());
            REQUIRE(false);
        }
        for (const auto& c : fixture["cases"]) {
            if (c["name"] == "q_scale_boundary")
                continue; // HTTP starts each input at position zero
            const json req = {{"input", c["inputs"]}};
            for (int row = 0; row < (int)c["inputs"].size(); ++row)
                check_embedding(embedding_reply(s.port, req, row), c["pooled"][row]);
        }
        const auto raw = embedding_reply(s.port, {{"input", {3, 4, 5, 7}}});
        check_embedding(embedding_reply(s.port, {{"input", "C"}, {"prompt_name", "query"}}), raw);
        const json messages = {{{"role", "system"}, {"content", "AB   "}},
                               {{"role", "user"}, {"content", "C"}}};
        check_embedding(embedding_reply(s.port, {{"messages", messages}}), raw);
        check_embedding(embedding_reply(s.port, {{"input", {3, 4, 5, 7}}, {"dimensions", 8}}), raw,
                        8);
        int status = 0;
        // Whole-input encoders need no generation slot after the last encoded token.
        const auto boundary =
            post(s.port, "/v1/embeddings", {{"input", std::vector<int>(64, 3)}}, &status);
        REQUIRE_EQ(status, 200);
        const auto values = boundary["data"][0]["embedding"].get<std::vector<float>>();
        CHECK_EQ(values.size(), (size_t)16);
        double norm = 0;
        for (float v : values) {
            CHECK(std::isfinite(v));
            norm += (double)v * v;
        }
        CHECK_NEAR(norm, 1.0, 1e-5);
        post(s.port, "/v1/embeddings", {{"input", std::vector<int>(65, 3)}}, &status);
        CHECK_EQ(status, 400);
        post(s.port, "/v1/chat/completions", {{"messages", {{{"role", "user"}, {"content", "A"}}}}},
             &status);
        CHECK_EQ(status, 501);
        REQUIRE_EQ(s.stop(), 0);
    }
}

// Small model dimensions isolate configured engine capacity from the available model-weight VRAM.
TEST(nemotron35_configured_combined_capacity_exceeds_old_gemm_ceiling) {
    if (!nemotron_device()) SKIP("explicit RAD_NEMOTRON_DEVICE capacity validation only");
    tiny::TempDir d("e2e_nemotron_capacity");
    REQUIRE(d.ok());
    REQUIRE(write_nemotron(d.path));
    Server s;
    const std::vector<std::string> args = {"--kernels",
                                           "libr4d,libavx",
                                           "--max-num-seqs",
                                           "512",
                                           "--max-num-batched-tokens",
                                           "131073",
                                           "--max-model-len",
                                           "257",
                                           "--mm-max-patches",
                                           "64"};
    if (!s.start(d.path, args, nemotron_env())) {
        fprintf(stderr, "    capacity startup log:\n%s\n", s.output().c_str());
        REQUIRE(false);
    }
    std::vector<int> a(256), b(257);
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = 3 + i % 6;
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = 8 - i % 6;
    const auto alone_a = embedding_reply(s.port, {{"input", a}});
    const auto alone_b = embedding_reply(s.port, {{"input", b}});
    json inputs = json::array();
    for (int i = 0; i < 511; ++i)
        inputs.push_back(a);
    inputs.push_back(b);
    auto stats = [&]() {
        Call c;
        std::string body;
        if (!c.send(s.port, "GET", "/stats", "") || c.read(&body) != 200) return json();
        return json::parse(body);
    };
    const auto before = stats();
    int status = 0;
    const auto reply = post(s.port, "/v1/embeddings", {{"input", inputs}}, &status);
    REQUIRE_EQ(status, 200);
    REQUIRE_EQ(reply["data"].size(), (size_t)512);
    const auto after = stats();
    CHECK_EQ(after["steps"].get<int64_t>() - before["steps"].get<int64_t>(), 1);
    CHECK_EQ(reply["usage"]["prompt_tokens"].get<int64_t>(), 131073);
    double worst = 0;
    for (int r = 0; r < 512; ++r) {
        const auto got = reply["data"][r]["embedding"].get<std::vector<float>>();
        const auto& expected = r == 511 ? alone_b : alone_a;
        REQUIRE_EQ(got.size(), expected.size());
        double err = 0;
        for (size_t j = 0; j < got.size(); ++j)
            err += std::pow((double)got[j] - expected[j], 2);
        worst = std::max(worst, std::sqrt(err));
    }
    fprintf(
        stderr,
        "    131073 combined tokens / 512 sequences / one completed step; worst individual L2 %.9g\n",
        worst);
    CHECK(worst <= 1e-5);
    post(s.port, "/v1/embeddings", {{"input", std::vector<int>(258, 3)}}, &status);
    CHECK_EQ(status, 400);
    if (const char* path = std::getenv("RAD_NEMOTRON_CAPACITY_SERVER_LOG"))
        tiny::write_text(path, s.output());
    REQUIRE_EQ(s.stop(), 0);
}

TEST(nemotron35_endpoint_decodes_images_and_matches_the_multimodal_oracle) {
    if (!rad::mm::decoder_available()) SKIP("this build has no image codec");
    tiny::TempDir d("e2e_nemotron_mm");
    REQUIRE(d.ok());
    REQUIRE(write_nemotron(d.path));
    const auto vision = nemotron_fixture("nemotron35_vision.json");
    const auto mm = nemotron_fixture("nemotron35_multimodal.json");
    const json im1 = nemotron_image(vision["images"][1]);
    REQUIRE(im1.is_object());
    const json im2 = nemotron_image(vision["images"][2]);
    REQUIRE(im2.is_object());
    const json im3 = nemotron_image(vision["images"][3]);
    REQUIRE(im3.is_object());
    for (const char* kernels : nemotron_kernels()) {
#if !defined(__x86_64__)
        if (std::string(kernels) == "libavx") continue;
#endif
        Server s;
        auto args = nemotron_args;
        args.insert(args.end(), {"--kernels", kernels});
        if (!s.start(d.path, args, nemotron_env())) {
            fprintf(stderr, "    complete Nemotron startup log:\n%s\n", s.output().c_str());
            REQUIRE(false);
        }
        const json only = {{"input", json::array({im1})}};
        // Text originally before its image must reach the reference's image-before-text order.
        const json combined = {{"input", json::array({{{"type", "text"}, {"text", "CDF"}}, im2})}};
        const json messages = {
            {{"role", "system"}, {"content", "AB"}},
            {{"role", "user"},
             {"content", json::array({{{"type", "text"}, {"text", "CE"}}, im1, im3})}}};
        for (const auto& c : mm["cases"]) {
            json req;
            if (c["name"] == "image_only")
                req = only;
            else if (c["name"] == "http_image_text")
                req = combined;
            else if (c["name"] == "http_two_images")
                req = {{"messages", messages}};
            else
                continue;
            check_embedding(embedding_reply(s.port, req), c["pooled"][0]);
        }
        const auto alone = embedding_reply(s.port, only);
        const json mixed = {{"input", json::array({"ABC", json::array({im1})})}};
        check_embedding(embedding_reply(s.port, mixed, 1), alone);
        REQUIRE_EQ(s.stop(), 0);
    }
}

/* Opt-in for native 1B/8B checkpoints; weights remain external assets. The offline Python oracle writes this JSON;
 * neither the ordinary suite nor the engine downloads models or invokes Python. */
TEST(nemotron35_real_weights_match_the_offline_transformers_reference) {
    const char* fixture = std::getenv("RAD_NEMOTRON_REAL_FIXTURE");
    if (!fixture || !*fixture)
        SKIP("set RAD_NEMOTRON_REAL_FIXTURE to the offline real-weight oracle JSON");
#if !defined(__x86_64__)
    SKIP("this real-weight check uses libavx on x86-64");
#endif
    const auto reference = json::parse(tiny::read_text(fixture));
    const int dims = reference.value("dimensions", (int)reference["cases"][0]["embedding"].size());
    REQUIRE(dims == 2048 || dims == 4096);
    const auto validation = reference.value("validation", json::object());
    REQUIRE(rad::mm::decoder_available());
    Server s;
    REQUIRE(
        s.start(reference["checkpoint"],
                {"--kernels", nemotron_device() ? "libr4d,libavx" : "libavx", "--max-num-seqs", "4",
                 "--max-model-len", std::to_string(validation.value("context", 128)),
                 "--max-num-batched-tokens", std::to_string(validation.value("batch_tokens", 256)),
                 "--mm-max-patches", std::to_string(validation.value("patches", 64))},
                {"RADIANCE_HOST_VRAM_MIB=24576", "OMP_NUM_THREADS=8",
                 nemotron_device() ? nemotron_device_env() : "ROCR_VISIBLE_DEVICES=99"}));
    json actual = json::array();
    for (const auto& c : reference["cases"]) {
        int status = 0;
        const auto reply = post(s.port, "/v1/embeddings", c["request"], &status);
        if (status != 200)
            fprintf(stderr, "    %s HTTP %d: %s\n", c["name"].get<std::string>().c_str(), status,
                    reply.dump().c_str());
        REQUIRE_EQ(status, 200);
        const auto got = reply["data"][0]["embedding"].get<std::vector<float>>();
        actual.push_back({{"name", c["name"]}, {"embedding", got}, {"usage", reply["usage"]}});
        const auto want = c["embedding"].get<std::vector<float>>();
        double dot = 0, err = 0, n = 0;
        REQUIRE_EQ(want.size(), (size_t)dims);
        REQUIRE_EQ(got.size(), want.size());
        for (size_t i = 0; i < got.size(); ++i) {
            dot += (double)got[i] * want[i];
            n += (double)got[i] * got[i];
            const double d = got[i] - want[i];
            err += d * d;
        }
        fprintf(stderr, "    %s: %zu tokens, cosine %.9g, normalized L2 %.9g\n",
                c["name"].get<std::string>().c_str(), c["tokens"].size(), dot / std::sqrt(n),
                std::sqrt(err));
        CHECK_EQ(reply["usage"]["prompt_tokens"].get<size_t>(), c["tokens"].size());
        // Full-model gates differ from tiny fixtures: PyTorch eager vs SDPA alone reaches
        // 2.8% normalized L2 on these weights. 3.2% corresponds to the 0.9995 cosine gate.
        check_embedding(got, want, (int)want.size(), 0.032);
    }
    auto cosine = [](const std::vector<float>& x, const std::vector<float>& y) {
        double dot = 0, xn = 0, yn = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            dot += (double)x[i] * y[i];
            xn += (double)x[i] * x[i];
            yn += (double)y[i] * y[i];
        }
        return dot / std::sqrt(xn * yn);
    };
    double score_error = 0;
    for (size_t i = 0; i < actual.size(); ++i)
        for (size_t j = 0; j < i; ++j) {
            const double got = cosine(actual[i]["embedding"], actual[j]["embedding"]);
            const double want =
                cosine(reference["cases"][i]["embedding"], reference["cases"][j]["embedding"]);
            score_error = std::max(score_error, std::abs(got - want));
        }
    fprintf(stderr, "    maximum pairwise similarity score error %.9g\n", score_error);
    CHECK(score_error <= 0.005);
    for (const auto& group : reference.value("ranking_groups", json::array())) {
        const int q = group["query"], a = group["documents"][0], b = group["documents"][1];
        const double native =
            cosine(reference["cases"][q]["embedding"], reference["cases"][a]["embedding"]) -
            cosine(reference["cases"][q]["embedding"], reference["cases"][b]["embedding"]);
        const double candidate = cosine(actual[q]["embedding"], actual[a]["embedding"]) -
                                 cosine(actual[q]["embedding"], actual[b]["embedding"]);
        fprintf(stderr, "    retrieval %s native margin %.9g candidate %.9g\n",
                group["language"].get<std::string>().c_str(), native, candidate);
        if (std::abs(native) > .01) CHECK(native * candidate > 0);
    }

    // The real scheduler must preserve a ragged mixed text/image batch's row identities.
    const auto& cases = reference["cases"];
    const json mixed = {
        {"input", json::array({cases[1]["request"]["input"], cases[3]["request"]["input"]})}};
    check_embedding(embedding_reply(s.port, mixed, 0), cases[1]["embedding"], dims, 0.032);
    check_embedding(embedding_reply(s.port, mixed, 1), cases[3]["embedding"], dims, 0.032);
    if (nemotron_device()) {
        auto stats = [&]() {
            Call c;
            std::string body;
            if (!c.send(s.port, "GET", "/stats", "") || c.read(&body) != 200) return json();
            return json::parse(body);
        };
        const auto before = stats();
        int status = 0;
        const auto reply =
            post(s.port, "/v1/embeddings",
                 {{"input", json::array({cases[0]["tokens"], cases[2]["tokens"]})}}, &status);
        REQUIRE_EQ(status, 200);
        check_embedding(reply["data"][0]["embedding"], cases[0]["embedding"], dims, 0.032);
        check_embedding(reply["data"][1]["embedding"], cases[2]["embedding"], dims, 0.032);
        const auto after = stats();
        REQUIRE(before.is_object() && after.is_object());
        fprintf(stderr, "    whole-input batch: steps %lld -> %lld, prompt_tokens %zu\n",
                before["steps"].get<long long>(), after["steps"].get<long long>(),
                reply["usage"]["prompt_tokens"].get<size_t>());
        CHECK_EQ(after["steps"].get<long long>() - before["steps"].get<long long>(), 1);
        CHECK_EQ(reply["usage"]["prompt_tokens"].get<size_t>(),
                 cases[0]["tokens"].size() + cases[2]["tokens"].size());
        // A disconnected client must not poison the next embedding, including pooled-row reuse.
        Call abandoned;
        REQUIRE(abandoned.send(s.port, "POST", "/v1/embeddings",
                               json({{"input", std::vector<int>(120, 3)}}).dump()));
        ::close(abandoned.fd);
        abandoned.fd = -1;
        check_embedding(embedding_reply(s.port, cases[0]["request"]), cases[0]["embedding"], dims,
                        0.032);
    }
    // Repeated identical geometry reaches cold, recording, audit and playback paths. Changing
    // input contents at that geometry catches a tape retaining stale metadata or image rows.
    if (nemotron_device()) {
        for (int repeat = 0; repeat < 6; ++repeat)
            for (int i : {0, 1, 3, 4})
                check_embedding(embedding_reply(s.port, cases[i]["request"]), cases[i]["embedding"],
                                dims, 0.032);
    }
    if (nemotron_device()) {
        Call c;
        std::string stats;
        REQUIRE(c.send(s.port, "GET", "/stats", ""));
        REQUIRE_EQ(c.read(&stats), 200);
        const auto state = json::parse(stats);
        fprintf(stderr, "    device stats: %s\n", stats.c_str());
        if (const char* output = std::getenv("RAD_NEMOTRON_STATS_OUTPUT"))
            REQUIRE(tiny::write_text(output, state.dump(2) + "\n"));
    }
    if (const char* output = std::getenv("RAD_NEMOTRON_REAL_OUTPUT"))
        REQUIRE(tiny::write_text(output, actual.dump(2) + "\n"));
    REQUIRE_EQ(s.stop(), 0);
    if (const char* output = std::getenv("RAD_NEMOTRON_SERVER_LOG"))
        REQUIRE(tiny::write_text(output, s.output()));
}

TEST(nemotron35_rerank_endpoint_loads_the_native_head_and_returns_text_image_scores) {
    tiny::TempDir d("e2e_nemotron_rerank");
    REQUIRE(d.ok());
    REQUIRE(write_nemotron(d.path, true));
    const auto fixture = nemotron_fixture("nemotron35_rerank.json");
    const auto vision = nemotron_fixture("nemotron35_vision.json");
    for (const char* kernels : nemotron_kernels()) {
#if !defined(__x86_64__)
        if (std::string(kernels) == "libavx")
            continue;
#endif
        Server s;
        auto args = nemotron_args;
        args.insert(args.end(), {"--kernels", kernels});
        if (!s.start(d.path, args, nemotron_env())) {
            fprintf(stderr, "    reranker startup log:\n%s\n", s.output().c_str());
            REQUIRE(false);
        }
        for (const auto& c : fixture["http"]) {
            const bool image = !c["image"].is_null();
            if (image && !rad::mm::decoder_available())
                continue;
            json doc = c["document"];
            if (image) {
                json parts = json::array();
                if (!doc.is_null())
                    parts.push_back({{"type", "text"}, {"text", doc}});
                parts.push_back(nemotron_image(vision["images"][c["image"].get<size_t>()]));
                doc = {{"content", parts}};
            }
            const json body = {{"query", c["query"]}, {"documents", json::array({doc})}};
            int status = 0;
            const auto reply = post(s.port, "/rerank", body, &status);
            if (status != 200)
                fprintf(stderr, "    rerank HTTP %d: %s\n", status, reply.dump().c_str());
            REQUIRE_EQ(status, 200);
            REQUIRE_EQ(reply["results"].size(), (size_t)1);
            const double actual = reply["results"][0]["relevance_score"];
            CHECK_NEAR(actual, c["scores"][0].get<double>(), .01);
            CHECK_EQ(reply["usage"]["prompt_tokens"].get<size_t>(),
                     c["inputs"][0]["tokens"].size());
            CHECK_EQ(reply["results"][0]["index"].get<int>(), 0);
            json batch = body;
            batch["documents"] = json::array({doc, doc, doc});
            const auto many = post(s.port, "/v1/rerank", batch, &status);
            REQUIRE_EQ(status, 200);
            REQUIRE_EQ(many["results"].size(), (size_t)3);
            for (int i = 0; i < 3; ++i) {
                CHECK_EQ(many["results"][i]["index"].get<int>(), i);
                CHECK_NEAR(many["results"][i]["relevance_score"].get<double>(), actual, 1e-5);
            }
        }
        int status = 0;
        post(s.port, "/v1/embeddings", {{"input", "A"}}, &status);
        CHECK_EQ(status, 501);
        const auto valid = json({{"query", "C"}, {"documents", {"A"}}});
        post(s.port, "/rerank", {{"query", "C"}, {"documents", {"A"}}, {"use_activation", true}},
             &status);
        CHECK_EQ(status, 400);
        post(s.port, "/rerank", valid, &status);
        CHECK_EQ(status, 200);
        REQUIRE_EQ(s.stop(), 0);
    }
}

TEST(nemotron35_rerank_real_weights_match_native_scores_and_rankings) {
    const char* path = std::getenv("RAD_NEMOTRON_RERANK_REAL_FIXTURE");
    if (!path || !*path)
        SKIP("set RAD_NEMOTRON_RERANK_REAL_FIXTURE for pinned native weights");
    const auto fixture = json::parse(tiny::read_text(path));
    const auto validation = fixture["validation"];
    for (const char* kernels : nemotron_kernels()) {
#if !defined(__x86_64__)
        if (std::string(kernels) == "libavx")
            continue;
#endif
        if (!nemotron_device() && std::string(kernels) != "libavx")
            continue;
        std::vector<std::string> args = {"--max-model-len",
                                         validation["context"].dump(),
                                         "--max-num-batched-tokens",
                                         validation["batch_tokens"].dump(),
                                         "--max-num-seqs",
                                         "4",
                                         "--mm-max-patches",
                                         validation["patches"].dump(),
                                         "--kernels",
                                         kernels};
        Server s;
        const std::string checkpoint = fixture["checkpoint"];
        auto env = nemotron_env();
        env.insert(env.end(), {"RADIANCE_HOST_VRAM_MIB=24576", "OMP_NUM_THREADS=4"});
        if (!s.start(checkpoint, args, env)) {
            fprintf(stderr, "    real reranker startup log:\n%s\n", s.output().c_str());
            REQUIRE(false);
        }
        std::vector<double> actual;
        double maximum = 0, squared = 0;
        for (const auto& c : fixture["cases"]) {
            int status = 0;
            const auto reply = post(s.port, "/rerank", c["request"], &status);
            if (status != 200)
                fprintf(stderr, "    rerank HTTP %d: %s\n", status, reply.dump().c_str());
            REQUIRE_EQ(status, 200);
            REQUIRE_EQ(reply["results"].size(), (size_t)1);
            const double score = reply["results"][0]["relevance_score"];
            const double expected = c["score"];
            actual.push_back(score);
            const double delta = std::abs(score - expected);
            maximum = std::max(maximum, delta);
            squared += delta * delta;
            CHECK(std::isfinite(score));
            CHECK(delta <= .05);
            CHECK_EQ(reply["usage"]["prompt_tokens"].get<size_t>(), c["tokens"].size());
            fprintf(stderr, "    %s native=%.9g actual=%.9g error=%.9g\n",
                    c["name"].get<std::string>().c_str(), expected, score, delta);
        }
        CHECK(std::sqrt(squared / actual.size()) <= .02);
        const auto stats = [&]() {
            Call c;
            std::string body;
            if (!c.send(s.port, "GET", "/stats", "") || c.read(&body) != 200)
                return json();
            return json::parse(body);
        };
        for (const auto& group : fixture["ranking_groups"]) {
            const auto indices = group["cases"].get<std::vector<int>>();
            json body = fixture["cases"][indices[0]]["request"];
            body["documents"] = json::array();
            for (int i : indices)
                body["documents"].push_back(fixture["cases"][i]["request"]["documents"][0]);
            int status = 0;
            const auto before = stats();
            const double tokens_before = metric(s.port, "radiance:prefill_tokens_total");
            const auto batch = post(s.port, "/v1/rerank", body, &status);
            REQUIRE_EQ(status, 200);
            REQUIRE_EQ(batch["results"].size(), indices.size());
            const auto after = stats();
            REQUIRE(before.is_object() && after.is_object());
            const int64_t steps = after["steps"].get<int64_t>() - before["steps"].get<int64_t>();
            // Ready text can run while image documents wait for their encoder pass.
            CHECK_EQ(steps, group.value("steps", (int64_t)1));
            CHECK_EQ(after["total_requests"].get<int64_t>() -
                         before["total_requests"].get<int64_t>(),
                     (int64_t)indices.size());
            CHECK_EQ(metric(s.port, "radiance:prefill_tokens_total") - tokens_before,
                     batch["usage"]["prompt_tokens"].get<double>());
            fprintf(stderr,
                    "    %s: %zu pairs completed in %lld whole-input step(s), %lld tokens\n",
                    group["language"].get<std::string>().c_str(), indices.size(), (long long)steps,
                    batch["usage"]["prompt_tokens"].get<long long>());
            for (const auto& row : batch["results"]) {
                const int i = row["index"];
                REQUIRE(i >= 0 && (size_t)i < indices.size());
                CHECK_NEAR(row["relevance_score"].get<double>(), actual[indices[i]], 1e-5);
            }
            for (int a : indices)
                for (int b : indices) {
                    const double margin = fixture["cases"][a]["score"].get<double>() -
                                          fixture["cases"][b]["score"].get<double>();
                    if (margin > .10)
                        CHECK(actual[a] > actual[b]);
                }
        }
        if (nemotron_device()) {
            // Repeated geometries with changed contents exercise recording, audit and playback;
            // no model-specific replay disable or debug synchronization changes the pass.
            for (int repeat = 0; repeat < 6; ++repeat)
                for (int i : {0, 1, 12, 13}) {
                    int status = 0;
                    const auto reply =
                        post(s.port, "/rerank", fixture["cases"][i]["request"], &status);
                    REQUIRE_EQ(status, 200);
                    CHECK_NEAR(reply["results"][0]["relevance_score"].get<double>(), actual[i],
                               1e-5);
                }
            Call abandoned;
            REQUIRE(
                abandoned.send(s.port, "POST", "/rerank", fixture["cases"][11]["request"].dump()));
            ::close(abandoned.fd);
            abandoned.fd = -1;
            int status = 0;
            const auto recovered = post(s.port, "/rerank", fixture["cases"][0]["request"], &status);
            REQUIRE_EQ(status, 200);
            CHECK_NEAR(recovered["results"][0]["relevance_score"].get<double>(), actual[0], 1e-5);
        }
        const auto final = stats();
        if (nemotron_device()) {
            REQUIRE(final.contains("passes"));
            CHECK(final["passes"]["recorded"].get<int64_t>() > 0);
            CHECK(final["passes"]["audited"].get<int64_t>() > 0);
            CHECK(final["passes"]["played"].get<int64_t>() > 0);
            fprintf(stderr, "    replay counters: %s\n", final["passes"].dump().c_str());
        }
        if (const char* output = std::getenv("RAD_NEMOTRON_RERANK_OUTPUT"))
            REQUIRE(tiny::write_text(output, json({{"scores", actual},
                                                   {"stats", final},
                                                   {"max_abs_error", maximum},
                                                   {"RMSE", std::sqrt(squared / actual.size())}})
                                                     .dump(2) +
                                                 "\n"));
        fprintf(stderr, "    native rerank maxAbs=%.9g RMSE=%.9g\n", maximum,
                std::sqrt(squared / actual.size()));
        REQUIRE_EQ(s.stop(), 0);
        if (const char* output = std::getenv("RAD_NEMOTRON_RERANK_SERVER_LOG"))
            REQUIRE(tiny::write_text(output, s.output()));
    }
}

/* Lever DLW (ds41-dlw, 11.11.2026): rad-sidecar quantises some of a container's plain weights into a sidecar, and
 * RADIANCE_WEIGHT_SIDECAR serves its entries in place of the container's. The sidecar of llama.rad's bf16 head under
 * the int8 rule llama_i8head.rad was converted with must give exactly that container's numbers: the same quantiser
 * over the same values writes the same planes, and the loader reads them from the sidecar into the same stored form.
 * Refused: a rule over a quantised entry (rad-sidecar), a sidecar written from another container, an entry the
 * container does not hold, one of another shape. */
TEST(lever_dlw_weight_sidecar) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_dlw");
    REQUIRE(d.ok());
    const std::string rule = "output.weight=rtn:codes=i8,group=128,scale=bf16,clamp=sym";
    std::string slog;
    const int st = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "head_i8.rad", "--quant", rule }, engine_env(),
                             &slog);
    if (st != 0) fprintf(stderr, "    rad-sidecar exited %d:\n%s\n", st, tail(slog).c_str());
    REQUIRE_EQ(st, 0);
    CHECK(has(slog, "1 entries of llama.rad"));
    std::string rlog;
    const std::string ref = w.reference(w.llama_i8head, w.corpus_short, &rlog);
    REQUIRE(!ref.empty());
    std::vector<std::string> a = { "--kld-record", d / "s1", "--kld-corpus", w.corpus_short, "--max-num-batched-tokens",
                                   "512", "--max-num-seqs", "1" };
    Ran s1 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "head_i8.rad") });
    REQUIRE_RAN(s1);
    CHECK(has(s1.log, "weight sidecar: 1 entries"));
    CHECK(has(s1.log, "read from the weight sidecar"));
    std::string why;
    const bool same = same_recording(ref, d / "s1", &why);
    if (!same) fprintf(stderr, "    sidecar vs llama_i8head.rad: %s\n", why.c_str());
    CHECK(same);
    /* unset: llama.rad's own numbers, which differ from the int8 head's */
    const std::string ref0 = w.reference(w.llama_rad, w.corpus_short, &rlog);
    REQUIRE(!ref0.empty());
    CHECK(!same_recording(ref0, d / "s1", &why));

    /* a quantised entry is not quantised again */
    const int st2 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "bad.rad", "--quant",
                                "blk.0.attn_qkv.weight=rtn:codes=i8,group=128,scale=bf16" }, engine_env(), &slog);
    CHECK(st2 != 0);
    CHECK(has(slog, "not a quantised one again"));
    /* tp8 loop P30 (b): under --requant the same entry (E4M3 codes, a bf16 scale a 128x128 block: affine planes) is decoded and
     * quantised again by the rule -- here the rule it was converted with, so the sidecar holds the container's own codes and scales
     * and the engine serves llama.rad's numbers exactly (a decode -> re-encode round trip at the same grid) */
    const int st2r = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "requant.rad", "--requant", "--quant",
                                 "blk.0.attn_qkv.weight=rtn:codes=fp8_e4m3,block=128x128,scale=bf16" }, engine_env(), &slog);
    if (st2r != 0) fprintf(stderr, "    rad-sidecar --requant exited %d:\n%s\n", st2r, tail(slog).c_str());
    CHECK_EQ(st2r, 0);
    CHECK(has(slog, "1 entries of llama.rad"));
    a[1] = d / "s1r";
    Ran s1r = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "requant.rad") });
    REQUIRE_RAN(s1r);
    CHECK(has(s1r.log, "weight sidecar: 1 entries"));
    {
        const std::string refq = w.reference(w.llama_rad, w.corpus_short, &rlog);
        REQUIRE(!refq.empty());
        std::string whyq;
        const bool sameq = same_recording(refq, d / "s1r", &whyq);
        if (!sameq) fprintf(stderr, "    --requant round trip vs llama.rad: %s\n", whyq.c_str());
        CHECK(sameq);
    }
    /* a sidecar written from another container (llama_mxfp4.rad's plain head) */
    const int st3 = tiny::run({ RAD_E2E_SIDECAR, w.llama_mxfp4, "-o", d / "other.rad", "--quant", rule }, engine_env(),
                              &slog);
    REQUIRE_EQ(st3, 0);
    a[1] = d / "s2";
    Ran s2 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "other.rad") });
    CHECK(s2.status != 0);
    CHECK(has(s2.log, "a sidecar serves only the container rad-sidecar read"));
    /* hand-made sidecars: an entry the container does not hold, and its head at another shape */
    rad::RadFile f;
    REQUIRE_EQ(f.open(w.llama_rad.c_str()), 0);
    const RadFileEntry* head = f.find("output.weight");
    REQUIRE(head != nullptr);
    auto handmade = [&](const std::string& path, const std::string& name, int64_t rows) {
        rad::RadWriter wr;
        if (wr.begin(path.c_str()) != 0) return false;
        wr.set_arch(f.str(f.header().arch_id));
        wr.meta_i("sidecar.container_bytes", f.size());
        rad::RadWriter::Weight ww;
        ww.name = name;
        ww.enc = rad_enc_plain(RAD_BF16);
        ww.rank = 2;
        ww.shape[0] = rows;
        ww.shape[1] = head->shape[1];
        std::vector<uint8_t> zeros((size_t)(rows * head->shape[1] * 2), 0);
        const void* pl[1] = { zeros.data() };
        if (wr.add_weight(ww, pl) < 0) { wr.abort(); return false; }
        return wr.finish() == 0;
    };
    REQUIRE(handmade(d / "noname.rad", "no.such.weight", head->shape[0]));
    a[1] = d / "s3";
    Ran s3 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "noname.rad") });
    CHECK(s3.status != 0);
    CHECK(has(s3.log, "is not an entry of"));
    REQUIRE(handmade(d / "reshape.rad", "output.weight", head->shape[0] / 2));
    a[1] = d / "s4";
    Ran s4 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "reshape.rad") });
    CHECK(s4.status != 0);
    CHECK(has(s4.log, "it does not reshape it"));

    /* tp8 loop P30 (b): --keep -- the engine opens ONE sidecar, and the pair already serves the drafter's DLW sidecar; a second
     * set joins it as one file. head_i8.rad kept + the --requant round trip of blk.0.attn_qkv made beside it: the kept entry's
     * planes are head_i8.rad's byte for byte, the made one is the container's own codes (the round trip above), so the engine
     * serves exactly llama_i8head.rad's recording -- what head_i8.rad alone serves. */
    const int st5 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "both.rad", "--requant", "--keep", d / "head_i8.rad",
                                "--quant", "blk.0.attn_qkv.weight=rtn:codes=fp8_e4m3,block=128x128,scale=bf16" },
                              engine_env(), &slog);
    if (st5 != 0) fprintf(stderr, "    rad-sidecar --keep exited %d:\n%s\n", st5, tail(slog).c_str());
    REQUIRE_EQ(st5, 0);
    CHECK(has(slog, "1 entries kept from head_i8.rad"));
    {
        rad::RadFile kf, bf;
        REQUIRE_EQ(kf.open((d / "head_i8.rad").c_str()), 0);
        REQUIRE_EQ(bf.open((d / "both.rad").c_str()), 0);
        CHECK_EQ(bf.entry_count(), (int64_t)2);
        const RadFileEntry* ke = kf.find("output.weight");
        const RadFileEntry* be = bf.find("output.weight");
        REQUIRE(ke != nullptr);
        REQUIRE(be != nullptr);
        CHECK(bf.find("blk.0.attn_qkv.weight") != nullptr);
        char e1[160], e2[160];
        rad_enc_format(&kf.encoding(*ke), e1, sizeof e1);
        rad_enc_format(&bf.encoding(*be), e2, sizeof e2);
        CHECK_EQ(std::string(e1), std::string(e2));
        CHECK_EQ(std::string(kf.str(ke->quantizer)), std::string(bf.str(be->quantizer)));
        bool planes_same = ke->n_planes == be->n_planes;
        for (uint32_t k = 0; planes_same && k < ke->n_planes; ++k) {
            const RadFilePlane& p = kf.plane(*ke, (int)k);
            const RadFilePlane& q = bf.plane(*be, (int)k);
            planes_same = p.bytes == q.bytes && std::memcmp(kf.data(p), bf.data(q), (size_t)p.bytes) == 0;
        }
        CHECK(planes_same);
        int64_t cb = -1;
        CHECK(bf.get_i("sidecar.container_bytes", &cb));
        CHECK_EQ(cb, (int64_t)f.size());
    }
    a[1] = d / "s5";
    Ran s5 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "both.rad") });
    REQUIRE_RAN(s5);
    CHECK(has(s5.log, "weight sidecar: 2 entries"));
    {
        std::string why5;
        const bool same5 = same_recording(ref, d / "s5", &why5);
        if (!same5) fprintf(stderr, "    --keep head_i8.rad + the qkv round trip vs llama_i8head.rad: %s\n", why5.c_str());
        CHECK(same5);
    }
    /* refused: a kept sidecar of another container; an entry both kept and made */
    const int st6 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "bad2.rad", "--requant", "--keep", d / "other.rad",
                                "--quant", "blk.0.attn_qkv.weight=rtn:codes=fp8_e4m3,block=128x128,scale=bf16" },
                              engine_env(), &slog);
    CHECK(st6 != 0);
    CHECK(has(slog, "a kept sidecar must come from the container read here"));
    const int st7 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "bad3.rad", "--keep", d / "head_i8.rad", "--quant",
                                rule }, engine_env(), &slog);
    CHECK(st7 != 0);
    CHECK(has(slog, "an entry is kept or made, not both"));
    /* tp8 loop P30o: --keep-only GLOB copies only the kept entries it matches (both.rad holds output.weight +
     * blk.0.attn_qkv.weight): a glob that matches one keeps one, byte for byte; a glob that matches none keeps none (and the
     * rule's own entry is written); the filter runs before the kept-or-made check, so a rule may make an entry the
     * kept file holds when the glob leaves it out; --keep-only without --keep is refused */
    const int st8 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "only.rad", "--requant", "--keep", d / "both.rad",
                                "--keep-only", "output.*", "--quant", "blk.0.attn_qkv.weight=rtn:codes=fp8_e4m3,block=128x128,scale=bf16" },
                              engine_env(), &slog);
    if (st8 != 0) fprintf(stderr, "    rad-sidecar --keep-only exited %d:\n%s\n", st8, tail(slog).c_str());
    REQUIRE_EQ(st8, 0);
    CHECK(has(slog, "1 entries kept from both.rad"));
    {
        rad::RadFile kf, of;
        REQUIRE_EQ(kf.open((d / "both.rad").c_str()), 0);
        REQUIRE_EQ(of.open((d / "only.rad").c_str()), 0);
        CHECK_EQ(of.entry_count(), (int64_t)2);
        CHECK(of.find("output.weight") != nullptr);
        CHECK(of.find("blk.0.attn_qkv.weight") != nullptr);   /* made by the rule: the kept copy was filtered out first */
        const RadFileEntry* ke = kf.find("output.weight");
        const RadFileEntry* oe = of.find("output.weight");
        bool same = ke && oe && ke->n_planes == oe->n_planes;
        for (uint32_t k = 0; same && k < ke->n_planes; ++k) {
            const RadFilePlane& p = kf.plane(*ke, (int)k);
            const RadFilePlane& q = of.plane(*oe, (int)k);
            same = p.bytes == q.bytes && std::memcmp(kf.data(p), of.data(q), (size_t)p.bytes) == 0;
        }
        CHECK(same);
    }
    const int st9 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "none.rad", "--requant", "--keep", d / "both.rad",
                                "--keep-only", "nothing.*", "--quant", "blk.0.attn_qkv.weight=rtn:codes=fp8_e4m3,block=128x128,scale=bf16" },
                              engine_env(), &slog);
    REQUIRE_EQ(st9, 0);
    {
        rad::RadFile nf;
        REQUIRE_EQ(nf.open((d / "none.rad").c_str()), 0);
        CHECK_EQ(nf.entry_count(), (int64_t)1);
    }
    const int st10 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "bad4.rad", "--keep-only", "output.*", "--quant",
                                 rule }, engine_env(), &slog);
    CHECK(st10 != 0);
    CHECK(has(slog, "--keep-only without --keep"));
    /* --keep repeatable, no rule: only.rad narrowed to output.weight + none.rad's blk.0.attn_qkv (the same rule as both.rad's,
     * so the same bytes) -> two.rad holds both.rad's two entries and the engine serves llama_i8head.rad's recording again; a
     * name two kept files hold is refused */
    const int st11 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "two.rad", "--keep", d / "only.rad", "--keep-only",
                                 "output.*", "--keep", d / "none.rad" }, engine_env(), &slog);
    if (st11 != 0) fprintf(stderr, "    rad-sidecar --keep x2 exited %d:\n%s\n", st11, tail(slog).c_str());
    REQUIRE_EQ(st11, 0);
    CHECK(has(slog, "2 entries kept from only.rad,none.rad"));
    {
        rad::RadFile tf;
        REQUIRE_EQ(tf.open((d / "two.rad").c_str()), 0);
        CHECK_EQ(tf.entry_count(), (int64_t)2);
        CHECK(tf.find("output.weight") != nullptr);
        CHECK(tf.find("blk.0.attn_qkv.weight") != nullptr);
    }
    a[1] = d / "s11";
    Ran s11 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "two.rad") });
    REQUIRE_RAN(s11);
    {
        std::string why11;
        const bool same11 = same_recording(ref, d / "s11", &why11);
        if (!same11) fprintf(stderr, "    --keep only.rad (output.*) + --keep none.rad vs llama_i8head.rad: %s\n", why11.c_str());
        CHECK(same11);
    }
    const int st12 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "bad5.rad", "--keep", d / "only.rad", "--keep",
                                 d / "none.rad" }, engine_env(), &slog);
    CHECK(st12 != 0);
    CHECK(has(slog, "an entry is kept once"));
}

/* tp8 loop P30t: a TWIN entry -- rad-sidecar --twin GLOB writes a matching entry (made or kept) as '<name>#pf', and the engine
 * opens it BESIDE the container's <name> instead of in its place (checked against <name>'s rank and shape; both resident, an
 * architecture that knows twins declares it as its own weight -- deepseek41 under RADIANCE_DS41_TWIN). The llama plugin
 * declares no twin, so a twin sidecar leaves llama.rad's recording as it is; a made entry beside a kept twin is served as
 * before. Refused: a twin whose base the container does not hold, a sidecar holding a name and its twin both. */
TEST(p30t_twin_sidecar_entries_stand_beside_the_container) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_twin");
    REQUIRE(d.ok());
    const std::string rule = "output.weight=rtn:codes=i8,group=128,scale=bf16,clamp=sym";
    std::string slog, rlog;
    const int st = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "twin.rad", "--quant", rule, "--twin", "output.*" },
                             engine_env(), &slog);
    if (st != 0) fprintf(stderr, "    rad-sidecar --twin exited %d:\n%s\n", st, tail(slog).c_str());
    REQUIRE_EQ(st, 0);
    CHECK(has(slog, "output.weight#pf"));
    rad::RadFile f;
    REQUIRE_EQ(f.open(w.llama_rad.c_str()), 0);
    const RadFileEntry* head = f.find("output.weight");
    REQUIRE(head != nullptr);
    {
        rad::RadFile tf;
        REQUIRE_EQ(tf.open((d / "twin.rad").c_str()), 0);
        CHECK_EQ(tf.entry_count(), (int64_t)1);
        CHECK(tf.find("output.weight") == nullptr);
        const RadFileEntry* te = tf.find("output.weight#pf");
        REQUIRE(te != nullptr);
        CHECK_EQ(te->rank, head->rank);
        CHECK_EQ(te->shape[0], head->shape[0]);
        CHECK_EQ(te->shape[1], head->shape[1]);
        CHECK_EQ(std::string(tf.encoding(*te).scheme), std::string("affine"));
        CHECK_EQ(std::string(tf.get_s("sidecar.twin", "")), std::string("output.*"));
    }
    const std::string ref0 = w.reference(w.llama_rad, w.corpus_short, &rlog);
    REQUIRE(!ref0.empty());
    std::vector<std::string> a = { "--kld-record", d / "t1", "--kld-corpus", w.corpus_short, "--max-num-batched-tokens",
                                   "512", "--max-num-seqs", "1" };
    Ran t1 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "twin.rad") });
    REQUIRE_RAN(t1);
    CHECK(has(t1.log, "1 twin(s) '<name>#pf'"));
    {
        std::string why;
        const bool same = same_recording(ref0, d / "t1", &why);
        if (!same) fprintf(stderr, "    a twin sidecar (unused by llama) vs llama.rad: %s\n", why.c_str());
        CHECK(same);
    }
    /* a kept entry twinned (twin.rad's verbatim, the name kept) beside a made entry in its place: the made one is the --requant
     * round trip of blk.0.attn_qkv (the container's own codes), so the engine serves llama.rad's numbers */
    const int st2 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "mix.rad", "--requant", "--keep", d / "twin.rad",
                                "--twin", "output.*", "--quant", "blk.0.attn_qkv.weight=rtn:codes=fp8_e4m3,block=128x128,scale=bf16" },
                              engine_env(), &slog);
    if (st2 != 0) fprintf(stderr, "    rad-sidecar --keep --twin exited %d:\n%s\n", st2, tail(slog).c_str());
    REQUIRE_EQ(st2, 0);
    {
        rad::RadFile mf;
        REQUIRE_EQ(mf.open((d / "mix.rad").c_str()), 0);
        CHECK_EQ(mf.entry_count(), (int64_t)2);
        CHECK(mf.find("output.weight#pf") != nullptr);
        CHECK(mf.find("output.weight") == nullptr);
        CHECK(mf.find("blk.0.attn_qkv.weight") != nullptr);
    }
    a[1] = d / "t2";
    Ran t2 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "mix.rad") });
    REQUIRE_RAN(t2);
    CHECK(has(t2.log, "weight sidecar: 2 entries"));
    CHECK(has(t2.log, "1 twin(s) '<name>#pf'"));
    {
        std::string why;
        const bool same = same_recording(ref0, d / "t2", &why);
        if (!same) fprintf(stderr, "    a kept twin + the qkv round trip vs llama.rad: %s\n", why.c_str());
        CHECK(same);
    }
    /* refused at open: a twin of a name the container does not hold; a name and its twin both are served (DRAFTER round 96,
     * lever A8K: the twin stands beside the sidecar's own replacement of its base, each under its own name) */
    auto handmade = [&](const std::string& path, const std::vector<std::string>& names) {
        rad::RadWriter wr;
        if (wr.begin(path.c_str()) != 0) return false;
        wr.set_arch(f.str(f.header().arch_id));
        wr.meta_i("sidecar.container_bytes", f.size());
        std::vector<uint8_t> zeros((size_t)(head->shape[0] * head->shape[1] * 2), 0);
        for (const std::string& n : names) {
            rad::RadWriter::Weight ww;
            ww.name = n;
            ww.enc = rad_enc_plain(RAD_BF16);
            ww.rank = 2;
            ww.shape[0] = head->shape[0];
            ww.shape[1] = head->shape[1];
            const void* pl[1] = { zeros.data() };
            if (wr.add_weight(ww, pl) < 0) { wr.abort(); return false; }
        }
        return wr.finish() == 0;
    };
    REQUIRE(handmade(d / "nobase.rad", { "no.such.weight#pf" }));
    a[1] = d / "t3";
    Ran t3 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "nobase.rad") });
    CHECK(t3.status != 0);
    CHECK(has(t3.log, "'no.such.weight' is not an entry of"));
    REQUIRE(handmade(d / "both.rad", { "output.weight", "output.weight#pf" }));
    a[1] = d / "t4";
    Ran t4 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "both.rad") });
    /* (the zero head replacing output.weight is then refused for llama's mapped tier: a separate rule; the open itself passes) */
    CHECK(has(t4.log, "1 of them beside a base this sidecar replaces (lever A8K)"));
    CHECK(!has(t4.log, "a weight is replaced or twinned, not both"));
    /* served: blk.0.attn_qkv made in its place (mix.rad's --requant round trip of the container's codes) + its twin kept from a
     * first file -> llama.rad's numbers (llama never asks for the twin) */
    const int st3 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "qtw.rad", "--requant", "--twin", "blk.0.attn_qkv.*", "--quant",
                                "blk.0.attn_qkv.weight=rtn:codes=fp8_e4m3,block=128x128,scale=bf16" },
                              engine_env(), &slog);
    if (st3 != 0) fprintf(stderr, "    rad-sidecar --twin (qkv) exited %d:\n%s\n", st3, tail(slog).c_str());
    REQUIRE_EQ(st3, 0);
    const int st4 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "both2.rad", "--requant", "--keep", d / "qtw.rad", "--quant",
                                "blk.0.attn_qkv.weight=rtn:codes=fp8_e4m3,block=128x128,scale=bf16" },
                              engine_env(), &slog);
    if (st4 != 0) fprintf(stderr, "    rad-sidecar --keep (qkv twin) exited %d:\n%s\n", st4, tail(slog).c_str());
    REQUIRE_EQ(st4, 0);
    {
        rad::RadFile bf;
        REQUIRE_EQ(bf.open((d / "both2.rad").c_str()), 0);
        CHECK_EQ(bf.entry_count(), (int64_t)2);
        CHECK(bf.find("blk.0.attn_qkv.weight") != nullptr);
        CHECK(bf.find("blk.0.attn_qkv.weight#pf") != nullptr);
    }
    a[1] = d / "t5";
    Ran t5 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "both2.rad") });
    REQUIRE_RAN(t5);
    CHECK(has(t5.log, "1 of them beside a base this sidecar replaces (lever A8K)"));
    {
        std::string why;
        const bool same = same_recording(ref0, d / "t5", &why);
        if (!same) fprintf(stderr, "    a replaced qkv + its twin vs llama.rad: %s\n", why.c_str());
        CHECK(same);
    }
}

/* tp8 loop P108 (lever SLC): rad-sidecar --slice writes '<name>@s<k>of<n><r|c>' (a twin's '<base>@s<k>of<n><r|c>#pf') -- the
 * k-th of n equal row / column slices of an entry, planes byte for byte at whole blocks -- and the engine serves each BESIDE
 * the container's <name> (a rank may then hold another rank's shard of a weight it declares sharded: deepseek41's row-sharded
 * encoder attention). Checked: the slices' planes put back together are the source's bytes (rows: one run each; columns:
 * each plane row's two halves); llama asks for none, so its recording is llama.rad's; refused at write a cut inside a block,
 * at open a slice of another size and a slice of no container entry. */
TEST(p108_slice_sidecar_entries_stand_beside_the_container) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_slice");
    REQUIRE(d.ok());
    std::string slog, rlog;
    const int st0 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "twin.rad", "--quant",
                                "output.weight=rtn:codes=i8,group=128,scale=bf16,clamp=sym", "--twin", "output.*" },
                              engine_env(), &slog);
    if (st0 != 0) fprintf(stderr, "    rad-sidecar --twin exited %d:\n%s\n", st0, tail(slog).c_str());
    REQUIRE_EQ(st0, 0);
    const int st = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "slc.rad", "--keep", d / "twin.rad", "--slice",
                               "output.weight:r:2", "--slice", "output.weight#pf:r:2", "--slice", "blk.0.attn_qkv.weight:r:2",
                               "--slice", "blk.0.attn_output.weight:c:2" },
                             engine_env(), &slog);
    if (st != 0) fprintf(stderr, "    rad-sidecar --slice exited %d:\n%s\n", st, tail(slog).c_str());
    REQUIRE_EQ(st, 0);
    CHECK(has(slog, "8 slice(s) '<name>@s<k>of<n><r|c>'"));
    rad::RadFile f, tf, sf;
    REQUIRE_EQ(f.open(w.llama_rad.c_str()), 0);
    REQUIRE_EQ(tf.open((d / "twin.rad").c_str()), 0);
    REQUIRE_EQ(sf.open((d / "slc.rad").c_str()), 0);
    CHECK_EQ(sf.entry_count(), (int64_t)9);   /* the kept twin + 8 slices */
    CHECK(sf.find("output.weight#pf") != nullptr);
    CHECK_EQ(std::string(sf.get_s("sidecar.slice", "")),
             std::string("output.weight:r:2,output.weight#pf:r:2,blk.0.attn_qkv.weight:r:2,blk.0.attn_output.weight:c:2"));
    /* put back together: each plane of the source from its slices' planes */
    const auto rejoin = [&](const rad::RadFile& src, const std::string& base, const std::vector<std::string>& parts, bool cols) {
        const RadFileEntry* b = src.find(base);
        if (!b) return std::string("no source ") + base;
        std::vector<const RadFileEntry*> pe;
        for (const std::string& n : parts) {
            const RadFileEntry* e = sf.find(n);
            if (!e) return "no slice " + n;
            if (e->rank != b->rank) return "rank of " + n;
            pe.push_back(e);
        }
        const RadEncoding& enc = src.encoding(*b);
        for (int k = 0; k < enc.n_planes; ++k) {
            const RadFilePlane& bp = src.plane(*b, k);
            std::vector<uint8_t> got;
            if (!cols) {
                for (const RadFileEntry* e : pe) {
                    const RadFilePlane& q = sf.plane(*e, k);
                    got.insert(got.end(), sf.data(q), sf.data(q) + q.bytes);
                }
            } else {
                int64_t R = 0, C = 0, pr = 0, pc = 0;
                rad_enc_view(b->rank, b->shape, &R, &C);
                rad_enc_plane_dims(&enc.plane[k], R, C, &pr, &pc);
                for (int64_t r = 0; r < pr; ++r)
                    for (const RadFileEntry* e : pe) {
                        const RadFilePlane& q = sf.plane(*e, k);
                        const int64_t sb = (int64_t)q.bytes / pr;
                        got.insert(got.end(), sf.data(q) + r * sb, sf.data(q) + (r + 1) * sb);
                    }
            }
            if (got.size() != bp.bytes || std::memcmp(got.data(), src.data(bp), got.size()) != 0)
                return base + " plane " + std::to_string(k) + " differs";
        }
        return std::string();
    };
    CHECK_EQ(rejoin(f, "output.weight", { "output.weight@s0of2r", "output.weight@s1of2r" }, false), std::string());
    CHECK_EQ(rejoin(f, "blk.0.attn_qkv.weight", { "blk.0.attn_qkv.weight@s0of2r", "blk.0.attn_qkv.weight@s1of2r" }, false),
             std::string());
    CHECK_EQ(rejoin(f, "blk.0.attn_output.weight", { "blk.0.attn_output.weight@s0of2c", "blk.0.attn_output.weight@s1of2c" }, true),
             std::string());
    CHECK_EQ(rejoin(tf, "output.weight#pf", { "output.weight@s0of2r#pf", "output.weight@s1of2r#pf" }, false), std::string());
    {
        const RadFileEntry* b = f.find("output.weight");
        const RadFileEntry* e = sf.find("output.weight@s1of2r");
        REQUIRE(b != nullptr && e != nullptr);
        CHECK_EQ(e->shape[0] * 2, b->shape[0]);
        CHECK_EQ(e->shape[1], b->shape[1]);
        const RadFileEntry* t = sf.find("output.weight@s0of2r#pf");
        REQUIRE(t != nullptr);
        CHECK_EQ(t->shape[0] * 2, b->shape[0]);
        CHECK_EQ(t->shape[1], b->shape[1]);
        const RadFileEntry* o = f.find("blk.0.attn_output.weight");
        const RadFileEntry* oc = sf.find("blk.0.attn_output.weight@s1of2c");
        REQUIRE(o != nullptr && oc != nullptr);
        CHECK_EQ(oc->shape[0], o->shape[0]);
        CHECK_EQ(oc->shape[1] * 2, o->shape[1]);
    }
    /* a cut inside a 128 x 128 block is refused at write */
    const int st2 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "bad.rad", "--slice", "blk.0.attn_output.weight:c:4" },
                              engine_env(), &slog);
    CHECK(st2 != 0);
    CHECK(has(slog, "a column cut inside a block"));
    /* served beside the container: llama asks for no slice, so its numbers are llama.rad's */
    const std::string ref0 = w.reference(w.llama_rad, w.corpus_short, &rlog);
    REQUIRE(!ref0.empty());
    std::vector<std::string> a = { "--kld-record", d / "t1", "--kld-corpus", w.corpus_short, "--max-num-batched-tokens",
                                   "512", "--max-num-seqs", "1" };
    Ran t1 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "slc.rad") });
    REQUIRE_RAN(t1);
    CHECK(has(t1.log, "8 slice(s) '<name>@s<k>of<n><r|c>'"));
    CHECK(has(t1.log, "1 twin(s) '<name>#pf'"));
    {
        std::string why;
        const bool same = same_recording(ref0, d / "t1", &why);
        if (!same) fprintf(stderr, "    a slice sidecar (unused by llama) vs llama.rad: %s\n", why.c_str());
        CHECK(same);
    }
    /* refused at open: a slice of another size; a slice of no container entry */
    const RadFileEntry* head = f.find("output.weight");
    REQUIRE(head != nullptr);
    auto handmade = [&](const std::string& path, const std::string& n, int64_t rows) {
        rad::RadWriter wr;
        if (wr.begin(path.c_str()) != 0) return false;
        wr.set_arch(f.str(f.header().arch_id));
        wr.meta_i("sidecar.container_bytes", f.size());
        std::vector<uint8_t> zeros((size_t)(rows * head->shape[1] * 2), 0);
        rad::RadWriter::Weight ww;
        ww.name = n;
        ww.enc = rad_enc_plain(RAD_BF16);
        ww.rank = 2;
        ww.shape[0] = rows;
        ww.shape[1] = head->shape[1];
        const void* pl[1] = { zeros.data() };
        if (wr.add_weight(ww, pl) < 0) { wr.abort(); return false; }
        return wr.finish() == 0;
    };
    REQUIRE(handmade(d / "size.rad", "output.weight@s0of2r", head->shape[0]));
    a[1] = d / "t2";
    Ran t2 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "size.rad") });
    CHECK(t2.status != 0);
    CHECK(has(t2.log, "is not the 0-th of 2 equal row slices"));
    REQUIRE(handmade(d / "nobase.rad", "no.such.weight@s1of2r", head->shape[0] / 2));
    a[1] = d / "t3";
    Ran t3 = radiance(w.llama_rad, a, { "RADIANCE_WEIGHT_SIDECAR=" + (d / "nobase.rad") });
    CHECK(t3.status != 0);
    CHECK(has(t3.log, "'no.such.weight' is not an entry of"));
}

/* ================================================================== lever G: the tail grid (ds41-tailgrid) */
/* fn4 sched_tail_grid (RADIANCE_SCHED_TAIL_GRID at start) on the tiny hybrid (gated delta net: linear state, its conv
 * state and attention; the reference kernels), in the DS line's geometry scaled by four: --checkpoint-interval 512,
 * --prefill-span 2, --max-num-batched-tokens 1088 -- the resume grid 512 + k x 1024 -- and F = 256. A conversation: a
 * cold text, then two turns that each extend the previous prompt, then a repeat. Under the lever every request resumes
 * at the previous prompt's FINE tail (the deepest multiple of 256 at or below N - 128), off the resume grid, from the
 * snapshot the earlier request took there in the middle of its last cold chunk; with the switch at 0 at the grid point.
 * Every reply and every probability in it equals a cold run's of the same prompt (a server without a prefix cache), under
 * the lever and without it -- the cold text under the lever too (its last chunk is cut at the tail). The reference
 * kernels round a row the same in any chunk, so this proves the STATE a fine snapshot restores (linear, conv, the blocks
 * adopted below it), not the cards' form bands. */
TEST(lever_g_a_turn_resumed_at_a_fine_tail_returns_what_a_cold_run_does) {
    REQUIRE(world().ok);
    std::vector<int32_t> a = prompt_ids(61, 2000), b = a, c;
    for (int32_t t : prompt_ids(62, 500)) b.push_back(t);
    c = b;
    for (int32_t t : prompt_ids(63, 700)) c.push_back(t);
    const std::vector<std::string> geo = { "--num-speculative-tokens", "0", "--checkpoint-interval", "512",
                                           "--prefill-span", "2", "--max-num-batched-tokens", "1088",
                                           "--max-num-seqs", "2" };
    const auto grid = [](int64_t p) { return p < 512 ? (int64_t)0 : 512 + (p - 512) / 1024 * 1024; };
    const auto tail = [&](int64_t N, int64_t F) {
        const int64_t g = grid(N - 1), f = F > 0 && N > 128 ? (N - 128) / F * F : 0;
        return f > g && f > 512 ? f : g;
    };
    const int64_t Na = (int64_t)a.size(), Nb = (int64_t)b.size(), Nc = (int64_t)c.size();
    /* the lengths this test is about: each prompt's fine tail off the grid, each turn past the previous tail */
    REQUIRE(tail(Na, 256) > tail(Na, 0) && tail(Nb, 256) > tail(Nb, 0) && tail(Nc, 256) > tail(Nc, 0));
    REQUIRE(tail(Na, 256) % 1024 != 512 && tail(Nb, 256) > tail(Na, 256) && tail(Nc, 256) > tail(Nb, 256));
    std::vector<json> cold;
    for (const std::vector<int32_t>* p : { &a, &b, &c }) {
        Server s;
        std::vector<std::string> args = geo;
        args.push_back("--no-prefix-cache");
        REQUIRE(s.start(world().qwen35, args));
        cold.push_back(post(s.port, "/completion", completion(*p, 24, 0.0, 0, 3)));
        CHECK_EQ(s.stop(), 0);
        REQUIRE(cold.back().contains("completion_probabilities"));
        CHECK_EQ(tokens_of(cold.back()).size(), (size_t)24);
    }
    for (int F : { 256, 0 }) {
        Server s;
        REQUIRE(s.start(world().qwen35, geo,
                        F ? std::vector<std::string>{ "RADIANCE_SCHED_TAIL_GRID=" + std::to_string(F) }
                          : std::vector<std::string>{}));
        const json ra = post(s.port, "/completion", completion(a, 24, 0.0, 0, 3));
        const json rb = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
        const json rc = post(s.port, "/completion", completion(c, 24, 0.0, 0, 3));
        const json again = post(s.port, "/completion", completion(c, 24, 0.0, 0, 3));
        const int64_t ca = timing(ra, "cache_n"), cb = timing(rb, "cache_n"), cc = timing(rc, "cache_n"),
                      c2 = timing(again, "cache_n");
        const bool same = tokens_of(ra) == tokens_of(cold[0]) && tokens_of(rb) == tokens_of(cold[1]) &&
                          tokens_of(rc) == tokens_of(cold[2]) && tokens_of(again) == tokens_of(cold[2]) &&
                          ra["completion_probabilities"] == cold[0]["completion_probabilities"] &&
                          rb["completion_probabilities"] == cold[1]["completion_probabilities"] &&
                          rc["completion_probabilities"] == cold[2]["completion_probabilities"] &&
                          again["completion_probabilities"] == cold[2]["completion_probabilities"];
        if (!(same && cb == tail(Na, F) && cc == tail(Nb, F) && c2 == tail(Nc, F)))
            fprintf(stderr, "    sched_tail_grid %d: prompts %lld / %lld / %lld, cached %lld / %lld / %lld / %lld (want 0 / %lld / "
                            "%lld / %lld), %s a cold run's\n", F, (long long)Na, (long long)Nb, (long long)Nc, (long long)ca,
                    (long long)cb, (long long)cc, (long long)c2, (long long)tail(Na, F), (long long)tail(Nb, F),
                    (long long)tail(Nc, F), same ? "equal to" : "NOT equal to");
        CHECK(ca <= 0);
        CHECK_EQ(cb, tail(Na, F));      /* the previous prompt's tail: fine under the lever, the grid point without */
        CHECK_EQ(cc, tail(Nb, F));
        CHECK_EQ(c2, tail(Nc, F));
        CHECK(same);
        CHECK_EQ(s.stop(), 0);
        if (F) CHECK(s.log.find("lever G (fn4 sched_tail_grid 256") != std::string::npos);
        else   CHECK(s.log.find("lever G (fn4 sched_tail_grid") == std::string::npos);   /* lever TI's start line names lever G whatever the grid */
    }
}

/* tp8 loop P21 (b): sched_tail_grid 128 on the same tiny hybrid and geometry as above. The prompts are cut so that the fine
 * tails are ODD multiples of 128 (no 256 grid holds them): 2,100 -> 1,920 and 3,100 -> 2,944 rows (F 256: 1,792 / 2,816), both
 * past their resume grid points (1,536 / 2,560). A cold text, its extension and that again: every reply and every probability
 * equals a cold run's (a server without a prefix cache), and each turn resumes at the previous prompt's fine tail -- the
 * linear, conv and attention state a snapshot at a 128 multiple restores. */
TEST(lever_g_at_128_resumes_at_an_odd_multiple_and_returns_what_a_cold_run_does) {
    REQUIRE(world().ok);
    std::vector<int32_t> a = prompt_ids(71, 2100);   /* (words -> byte ids: cut to the lengths the tails are about) */
    REQUIRE(a.size() >= 2100);
    a.resize(2100);
    std::vector<int32_t> b = a;
    for (int32_t t : prompt_ids(72, 1000)) b.push_back(t);
    REQUIRE(b.size() >= 3100);
    b.resize(3100);
    const std::vector<std::string> geo = { "--num-speculative-tokens", "0", "--checkpoint-interval", "512",
                                           "--prefill-span", "2", "--max-num-batched-tokens", "1088",
                                           "--max-num-seqs", "2" };
    const int64_t ta = ((int64_t)a.size() - 128) / 128 * 128, tb = ((int64_t)b.size() - 128) / 128 * 128;
    REQUIRE_EQ(ta, (int64_t)1920);
    REQUIRE_EQ(tb, (int64_t)2944);
    REQUIRE((ta / 128) % 2 == 1 && (tb / 128) % 2 == 1);
    std::vector<json> cold;
    for (const std::vector<int32_t>* p : { &a, &b }) {
        Server s;
        std::vector<std::string> args = geo;
        args.push_back("--no-prefix-cache");
        REQUIRE(s.start(world().qwen35, args));
        cold.push_back(post(s.port, "/completion", completion(*p, 24, 0.0, 0, 3)));
        CHECK_EQ(s.stop(), 0);
        REQUIRE(cold.back().contains("completion_probabilities"));
        CHECK_EQ(tokens_of(cold.back()).size(), (size_t)24);
    }
    Server s;
    REQUIRE(s.start(world().qwen35, geo, std::vector<std::string>{ "RADIANCE_SCHED_TAIL_GRID=128" }));
    const json ra = post(s.port, "/completion", completion(a, 24, 0.0, 0, 3));
    const json rb = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
    const json again = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
    const int64_t ca = timing(ra, "cache_n"), cb = timing(rb, "cache_n"), c2 = timing(again, "cache_n");
    const bool same = tokens_of(ra) == tokens_of(cold[0]) && tokens_of(rb) == tokens_of(cold[1]) &&
                      tokens_of(again) == tokens_of(cold[1]) &&
                      ra["completion_probabilities"] == cold[0]["completion_probabilities"] &&
                      rb["completion_probabilities"] == cold[1]["completion_probabilities"] &&
                      again["completion_probabilities"] == cold[1]["completion_probabilities"];
    fprintf(stderr, "    sched_tail_grid 128: prompts %zu / %zu, cached %lld / %lld / %lld (want 0 / %lld / %lld), %s a cold run's\n",
            a.size(), b.size(), (long long)ca, (long long)cb, (long long)c2, (long long)ta, (long long)tb,
            same ? "equal to" : "NOT equal to");
    CHECK(ca <= 0);
    CHECK_EQ(cb, ta);
    CHECK_EQ(c2, tb);
    CHECK(same);
    CHECK_EQ(s.stop(), 0);
    CHECK(s.log.find("lever G (fn4 sched_tail_grid 128") != std::string::npos);
}

RAD_TEST_MAIN()
