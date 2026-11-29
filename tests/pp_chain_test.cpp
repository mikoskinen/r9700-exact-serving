/* pp_chain_test.cpp -- P3 (twelve cards, 26.11.2026): a pipeline CHAIN of 2-3 nodes whose stages hold one or more layer
 * ranges (--pp-stages), end to end on the CPU: the radiance binary as three (or two) processes over localhost TCP serving
 * the tiny synthetic LLaMA (tests/tiny_model.h, block fp8 via rad-convert) on the host backend with libref.
 *
 * The claim under test is the chain's: a step whose layers hop leader -> stage 1 -> stage 2 -> stage 1 -> stage 2 -> leader
 * (a "looped" layout, each follower stage visited twice a lane step) computes the bytes one process computes. libref's
 * arithmetic is row-independent, so any difference is the chain's (a crossing that moved the wrong rows or into the wrong
 * range, a pass issued against another lane's batch, a stage replaying a step out of order). Compared byte for byte:
 *
 *   - KL recordings (--kld-record) of one process and of chains: looped three stages, contiguous three stages, a stage of
 *     two ranges beside one of one, and two nodes written as stages (the chain's own loop on two nodes);
 *   - greedy completions over HTTP, one at a time and eight at once, one process vs the looped chain at 1, 3 and 5 lanes
 *     (the stages' passes of different lanes interleave; each pass goes to the cards when its input has landed);
 *   - the same with the stages' ranges in segments (RADIANCE_PP_SEG_LAYERS=1) and BG lanes (eight layers);
 *
 * and the failure paths: a stage killed mid-generation (the leader answers with an error and every node exits non-zero
 * within seconds), stages whose options differ (all refuse, naming the option), a clean stop of the leader (every stage
 * exits 0).
 *
 * Every child gets ROCR_VISIBLE_DEVICES=99, so a machine with a card still runs the host backend. */
#include "rad_test.h"
#include "tiny_model.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

using json = nlohmann::json;

namespace {

std::vector<std::string> engine_env(const std::vector<std::string>& more = {}) {
    std::vector<std::string> e = { "ROCR_VISIBLE_DEVICES=99", "RADIANCE_HOST_VRAM_MIB=512",
                                   "OMP_WAIT_POLICY=passive", "OMP_NUM_THREADS=2",
                                   std::string("RADIANCE_HOME=") + RAD_E2E_HOME,
                                   "RADIANCE_PP_CONNECT_MS=60000", "RADIANCE_PP_DEAD_MS=2000" };
    e.insert(e.end(), more.begin(), more.end());
    /* a sweep / negative-control knob, tests only (as pp_e2e_test's RAD_E2E_ENGINE_ENV): RAD_CHAIN_ENGINE_ENV="K=V K2=V2" is appended
     * to every engine's env */
    if (const char* x = std::getenv("RAD_CHAIN_ENGINE_ENV"); x && *x) {
        std::string w;
        for (const char* c = x;; ++c) {
            if (*c == ' ' || !*c) { if (!w.empty()) e.push_back(w); w.clear(); if (!*c) break; } else w += *c;
        }
    }
    return e;
}

std::vector<std::string> engine_argv(const std::string& model, const std::vector<std::string>& args) {
    std::vector<std::string> a = { RAD_E2E_SERVER, "--model", model, "--kernels", "libref",
                                   "--debug-accept-reference-kernels" };
    a.insert(a.end(), args.begin(), args.end());
    return a;
}

std::string tail(const std::string& log, int n = 16) {
    size_t at = log.size();
    for (int i = 0; i <= n && at != std::string::npos && at > 0; ++i) at = log.rfind('\n', at - 1);
    return at == std::string::npos || at >= log.size() ? log : log.substr(at + 1);
}

std::vector<std::string> cat(std::vector<std::string> a, const std::vector<std::string>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

/* `n` consecutive free localhost ports, the first returned (0: none found) */
int free_ports(int n) {
    for (int tries = 0; tries < 64; ++tries) {
        const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (bind(fd, (sockaddr*)&a, sizeof a) != 0) { close(fd); continue; }
        socklen_t l = sizeof a;
        getsockname(fd, (sockaddr*)&a, &l);
        close(fd);
        const int base = ntohs(a.sin_port);
        bool ok = base + n < 65000;
        for (int k = 1; ok && k < n; ++k) {
            const int f2 = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
            sockaddr_in b{};
            b.sin_family = AF_INET;
            b.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            b.sin_port = htons((uint16_t)(base + k));
            ok = bind(f2, (sockaddr*)&b, sizeof b) == 0;
            close(f2);
        }
        if (ok) return base;
    }
    return 0;
}

struct Proc {
    tiny::Child child;
    std::thread drain;
    std::mutex mu;
    std::condition_variable cv;
    std::string log;
    bool eof = false;
    int status = -1;

    bool start(const std::vector<std::string>& argv, const std::vector<std::string>& env) {
        if (!child.start(argv, env)) return false;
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
        return true;
    }
    bool wait_for(const std::string& tag, int timeout_s) {
        std::unique_lock<std::mutex> lk(mu);
        return cv.wait_for(lk, std::chrono::seconds(timeout_s), [&] { return eof || log.find(tag) != std::string::npos; }) &&
               log.find(tag) != std::string::npos;
    }
    int finish(int timeout_s) {
        if (child.pid <= 0) return status;
        {
            std::unique_lock<std::mutex> lk(mu);
            if (!cv.wait_for(lk, std::chrono::seconds(timeout_s), [&] { return eof; })) {
                lk.unlock();
                kill(child.pid, SIGKILL);
            }
        }
        if (drain.joinable()) drain.join();
        close(child.fd);
        child.fd = -1;
        std::string rest;
        status = child.wait(&rest);
        return status;
    }
    std::string output() {
        std::lock_guard<std::mutex> lk(mu);
        return log;
    }
    ~Proc() {
        if (child.pid > 0) kill(child.pid, SIGKILL);
        if (drain.joinable()) drain.join();
    }
};

std::string words(tiny::Rng& r, size_t n) {
    static const char* w[] = { "the", "a", "cat", "dog", "sat", "ran", "on", "under", "mat", "house", "tree", "river",
                               "stone", "light", "dark", "quick", "slow", "red", "blue", "and" };
    std::string s;
    while (s.size() < n) { s += w[r.next() % 20]; s += ' '; }
    s.resize(n);
    return s;
}

/* the tiny llama with `layers` layers, converted, and a two-document corpus */
struct World {
    tiny::TempDir dir;
    std::string llama, llama_rad, corpus, log;
    bool ok = false;
    /* `ng`: the 2-gram stand-in's table in the checkpoint (RADIANCE_LLAMA_TEST_NGRAM: CONV state, Engram's form).
     * `ds` (P3K round 3): a DSpark block drafter merged (rad-convert --draft-model, pp_e2e_test's WorldDs form), its one tap
     * at the last layer -- inside the chain leader's tail -- and a block of 3; the near-bigram target (branch 0.1) so a share
     * of drafts is accepted. */
    explicit World(int layers, bool ng = false, bool ds = false)
        : dir(ds ? (layers == 6 ? "pp_chain_ds6" : "pp_chain_ds8") : ng ? "pp_chain_ng" : layers == 6 ? "pp_chain6" : "pp_chain8") {
        if (!dir.ok()) return;
        llama = dir / "llama";
        llama_rad = dir / "llama.rad";
        if (mkdir(llama.c_str(), 0755) != 0) return;
        tiny::Llama s;
        s.layers = layers;
        s.ctx = 65536;
        s.test_ngram = ng;
        if (ds) {
            s.branch = 0.1f;
            const std::string draft = dir / "dspark";
            tiny::DsparkDraft d;
            d.taps = { (int64_t)layers - 1 };
            if (mkdir(draft.c_str(), 0755) != 0 || !tiny::write_llama(llama, s) || !tiny::write_dspark(draft, d) ||
                !tiny::write_text(dir / "llama.recipe", tiny::kLlamaDsparkRecipe))
                return;
            const int st = tiny::run({ RAD_E2E_CONVERT, llama, "-o", llama_rad, "--recipe", dir / "llama.recipe", "--draft-model", draft,
                                       "--max-spec", "3" }, engine_env(), &log);
            if (st != 0) { fprintf(stderr, "    rad-convert (DSpark) exited %d:\n%s\n", st, tail(log).c_str()); return; }
            tiny::Rng r(11);
            corpus = dir / "corpus.jsonl";
            if (!tiny::write_text(corpus, json{ { "prompt", words(r, 170) }, { "source", "d170" } }.dump() + "\n")) return;
            ok = true;
            return;
        }
        if (!tiny::write_llama(llama, s) || !tiny::write_text(dir / "llama.recipe", tiny::kLlamaFp8Recipe)) return;
        tiny::Rng r(11);
        std::string body;
        for (size_t n : { 170, 230 })
            body += json{ { "prompt", words(r, n) }, { "source", "d" + std::to_string(n) } }.dump() + "\n";
        corpus = dir / "corpus.jsonl";
        if (!tiny::write_text(corpus, body)) return;
        const int st = tiny::run({ RAD_E2E_CONVERT, llama, "-o", llama_rad, "--recipe", dir / "llama.recipe" },
                                 engine_env(ng ? std::vector<std::string>{ "RADIANCE_LLAMA_TEST_NGRAM=0" } : std::vector<std::string>{}), &log);
        if (st != 0) { fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(log).c_str()); return; }
        ok = true;
    }
};
World& world6() { static World w(6); return w; }
World& world8() { static World w(8); return w; }
World& world8ng() { static World w(8, true); return w; }
World& worldds6() { static World w(6, false, true); return w; }
World& worldds8() { static World w(8, false, true); return w; }

std::vector<std::string> shape() {
    return { "--max-num-seqs", "2", "--max-num-batched-tokens", "64", "--max-model-len", "1024", "--prefill-interleave", "0" };
}

int n_stages(const std::string& stages) {
    int n = 1;
    for (char ch : stages) n += ch == '/';
    return n;
}

/* every node's pipeline flags: stage k of `stages`, the mesh's ports from `base` (node b listens on base + 8 b + a) */
std::vector<std::string> chain_args(int rank, const std::string& stages, int base) {
    const int n = n_stages(stages);
    std::string peers;
    for (int k = 0; k < n; ++k) peers += (k ? "," : "") + std::string("127.0.0.1:") + std::to_string(base + 8 * k);
    return { "--pp-nodes", std::to_string(n), "--pp-rank", std::to_string(rank), "--pp-stages", stages, "--pp-peers", peers };
}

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

std::string record_single(World& w, const std::string& out, const std::vector<std::string>& extra = {}) {
    std::string log;
    const int st = tiny::run(engine_argv(w.llama_rad, cat(cat({ "--kld-record", out, "--kld-corpus", w.corpus }, shape()), extra)),
                             engine_env(), &log, 240);
    if (st != 0) { fprintf(stderr, "    single run exited %d:\n%s\n", st, tail(log).c_str()); return ""; }
    return out;
}

/* A recording by a chain: the follower stages first (they listen), then the leader. `fx` / `fenv`: stage k's own extra args /
 * env (by rank, may be short). */
struct ChainRun { int leader = -1; std::vector<int> stage; std::string llog; std::vector<std::string> slog; };
ChainRun record_chain(World& w, const std::string& out, const std::string& stages,
                      const std::vector<std::vector<std::string>>& fx = {}, const std::vector<std::string>& env = {},
                      const std::vector<std::string>& all = {}) {
    const int n = n_stages(stages);
    const int base = free_ports(8 * n);
    ChainRun cr;
    std::vector<std::unique_ptr<Proc>> st;
    for (int k = n - 1; k >= 1; --k) {
        auto p = std::make_unique<Proc>();
        std::vector<std::string> a = cat(cat(cat({ "--kld-record", out + ".s" + std::to_string(k), "--kld-corpus", w.corpus }, shape()),
                                             chain_args(k, stages, base)), all);
        if ((size_t)k < fx.size()) a = cat(a, fx[(size_t)k]);
        if (!p->start(engine_argv(w.llama_rad, a), engine_env(env))) return cr;
        p->wait_for("waits for stage 0", 60);
        st.push_back(std::move(p));
    }
    cr.leader = tiny::run(engine_argv(w.llama_rad, cat(cat(cat({ "--kld-record", out, "--kld-corpus", w.corpus }, shape()),
                                                           chain_args(0, stages, base)), all)),
                          engine_env(env), &cr.llog, 300);
    for (auto it = st.rbegin(); it != st.rend(); ++it) {
        cr.stage.push_back((*it)->finish(60));
        cr.slog.push_back((*it)->output());
    }
    return cr;
}

/* ------------------------------------------------------------------ HTTP */
struct Call {
    int fd = -1;
    bool send(int port, const std::string& path, const std::string& body) {
        fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0) return false;
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons((uint16_t)port);
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (connect(fd, (sockaddr*)&a, sizeof a) != 0) return false;
        const std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                                "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        for (size_t off = 0; off < req.size();) {
            const ssize_t k = ::send(fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
            if (k <= 0) return false;
            off += (size_t)k;
        }
        return true;
    }
    int read(std::string* body) {
        std::string raw;
        char buf[16384];
        for (;;) {
            const ssize_t k = ::recv(fd, buf, sizeof buf, 0);
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) break;
            raw.append(buf, (size_t)k);
        }
        close(fd);
        fd = -1;
        const size_t h = raw.find("\r\n\r\n");
        if (raw.compare(0, 9, "HTTP/1.1 ") != 0 || h == std::string::npos) return -1;
        *body = raw.substr(h + 4);
        return std::atoi(raw.c_str() + 9);
    }
    ~Call() { if (fd >= 0) close(fd); }
};

std::vector<int32_t> complete(int port, const std::vector<int32_t>& prompt, int n, int* status = nullptr) {
    const json b = { { "prompt", prompt }, { "n_predict", n }, { "temperature", 0.0 }, { "ignore_eos", true }, { "return_tokens", true } };
    Call c;
    std::string out;
    const int st = c.send(port, "/completion", b.dump()) ? c.read(&out) : -1;
    if (status) *status = st;
    const json j = json::parse(out, nullptr, false);
    if (!j.is_object() || !j.contains("tokens")) return {};
    return j["tokens"].get<std::vector<int32_t>>();
}

std::vector<int32_t> prompt_ids(uint64_t seed, size_t n) {
    tiny::Rng r(seed);
    return tiny::byte_ids(words(r, n));
}

/* Seven alone, then eight at once of different lengths (pp_e2e_test's lane set) */
std::vector<std::vector<int32_t>> lane_set(int port) {
    std::vector<std::vector<int32_t>> out;
    for (uint64_t s : { 3, 4, 5, 11, 12, 13, 14 }) out.push_back(complete(port, prompt_ids(s, 60 + 17 * s), 24));
    std::vector<std::future<std::vector<int32_t>>> f;
    for (uint64_t s : { 6, 7, 8, 9, 15, 16, 17, 18 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 40 + 9 * s), 20 + (int)s); }));
    for (auto& x : f) out.push_back(x.get());
    return out;
}

/* A server: one process, or a chain's leader with its stages (started first). */
struct Serving {
    std::vector<std::unique_ptr<Proc>> stage;   /* stage 1, 2, ... */
    Proc lead;
    int port = 0;
    bool start(World& w, const std::string& stages, const std::vector<std::string>& extra = {}, const std::vector<std::string>& env = {},
               const std::vector<std::vector<std::string>>& fx = {}, const std::vector<std::vector<std::string>>& fenv = {}) {
        std::vector<std::string> a = cat({ "--host", "127.0.0.1", "--port", "0", "--http-threads", "12" }, shape());
        a = cat(a, extra);
        if (!stages.empty()) {
            const int n = n_stages(stages);
            const int base = free_ports(8 * n);
            stage.resize((size_t)n - 1);
            for (int k = n - 1; k >= 1; --k) {
                auto p = std::make_unique<Proc>();
                std::vector<std::string> sa = cat(a, chain_args(k, stages, base));
                if ((size_t)k < fx.size()) sa = cat(sa, fx[(size_t)k]);
                const std::vector<std::string> se = (size_t)k < fenv.size() ? cat(env, fenv[(size_t)k]) : env;
                if (!p->start(engine_argv(w.llama_rad, sa), engine_env(se))) return false;
                if (!p->wait_for("waits for stage 0", 60)) return false;
                stage[(size_t)k - 1] = std::move(p);
            }
            a = cat(a, chain_args(0, stages, base));
        }
        if (!lead.start(engine_argv(w.llama_rad, a), engine_env(env))) return false;
        static const std::string kTag = "listening on http://127.0.0.1:";
        if (!lead.wait_for(kTag, 180)) {
            fprintf(stderr, "    the leader did not start:\n%s\n", tail(lead.output(), 60).c_str());
            for (auto& s : stage) if (s) fprintf(stderr, "    a stage:\n%s\n", tail(s->output()).c_str());
            return false;
        }
        const std::string out = lead.output();
        port = std::atoi(out.c_str() + out.find(kTag) + kTag.size());
        return port > 0;
    }
};

const std::vector<std::string> kSplitEnv = { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_PICK=rr" };

}  // namespace

/* ================================================================== the cases */
/* The looped chain (and the contiguous one, a stage of two ranges beside one of one, and two nodes written as stages) records
 * one process's bytes. */
TEST(a_chain_records_what_one_process_records_looped_and_contiguous) {
    World& w = world6();
    REQUIRE(w.ok);
    tiny::TempDir d("pp_chain_rec");
    const std::string ref = record_single(w, d / "single");
    REQUIRE(!ref.empty());
    struct Arm { const char* stages; const char* lanes; };
    for (const Arm a : { Arm{ "0:1+5:6/1:2+3:4/2:3+4:5", "1" },   /* looped: 0 -> 1 -> 2 -> 1 -> 2 -> 0 */
                         Arm{ "0:1+5:6/1:2+3:4/2:3+4:5", "2" },
                         Arm{ "0-0+5-5/1-1+3-3/2-2+4-4", "2" },   /* the same, inclusive ranges */
                         Arm{ "0:1+5:6/1:3/3:5", "2" },           /* contiguous three stages */
                         Arm{ "0:1+4:6/1:2+3:4/2:3", "2" },       /* stage 1 twice, stage 2 once */
                         Arm{ "0:2+4:6/2:4", "2" } }) {           /* two nodes, by stages (the chain's loop) */
        const std::string out = d / ("chain-" + std::to_string(std::hash<std::string>{}(std::string(a.stages) + a.lanes)));
        const ChainRun cr = record_chain(w, out, a.stages, {}, {}, { "--pp-lanes", a.lanes });
        bool ok = cr.leader == 0;
        for (int s : cr.stage) ok = ok && s == 0;
        if (!ok) {
            auto errs = [](const std::string& l) {   /* the E / W lines and the pipeline's own */
                std::string o;
                for (size_t at = 0; at < l.size();) {
                    const size_t e = l.find('\n', at);
                    const std::string ln = l.substr(at, e == std::string::npos ? std::string::npos : e - at);
                    if (ln.rfind("E ", 0) == 0 || ln.find("pipeline chain") != std::string::npos || ln.find("node link") != std::string::npos ||
                        ln.find("radiance: llama") != std::string::npos)
                        o += "      " + ln + "\n";
                    if (e == std::string::npos) break;
                    at = e + 1;
                }
                return o;
            };
            fprintf(stderr, "    %s (%s lanes): leader %d\n%s", a.stages, a.lanes, cr.leader, errs(cr.llog).c_str());
            for (size_t k = 0; k < cr.slog.size(); ++k)
                fprintf(stderr, "    stage %zu exited %d:\n%s", k + 1, cr.stage[k], errs(cr.slog[k]).c_str());
        }
        CHECK(ok);
        std::string why;
        const bool same = cr.leader == 0 && same_recording(ref, out, &why);
        if (!same) fprintf(stderr, "    %s (%s lanes): %s\n", a.stages, a.lanes, why.c_str());
        CHECK(same);
        for (size_t k = 0; k < cr.slog.size(); ++k) {
            CHECK(cr.slog[k].find("stage " + std::to_string(k + 1) + ": 1 steps run") != std::string::npos);
            CHECK(cr.slog[k].find("the leader stopped") != std::string::npos);
        }
        CHECK(cr.llog.find("rendezvous 1 with stage 1 passed") != std::string::npos);
        CHECK(cr.llog.find("pipeline chain: stage 0 of") != std::string::npos);
    }
}

/* Greedy tokens of the looped chain at one, three and five lanes (sequences alone in turn, then eight at once) are one
 * process's; a clean stop of the leader stops every stage cleanly. */
TEST(a_looped_chain_serves_the_greedy_tokens_one_process_serves_at_one_three_and_five_lanes) {
    World& w = world6();
    REQUIRE(w.ok);
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start(w, "", { "--max-num-seqs", "6" }));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    for (int lanes : { 1, 3, 5 }) {
        Serving pp;
        REQUIRE(pp.start(w, "0:1+5:6/1:2+3:4/2:3+4:5", { "--max-num-seqs", "6", "--pp-lanes", std::to_string(lanes) }, kSplitEnv));
        const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        std::vector<std::string> slogs;
        for (auto& s : pp.stage) {
            CHECK_EQ(s->finish(30), 0);
            slogs.push_back(s->output());
        }
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        const size_t at = slogs[0].rfind("passes went before an older frame's");
        fprintf(stderr, "    %d lane(s): %d of %zu prompts differ; stage 1: %s\n", lanes, differ, ref.size(),
                at == std::string::npos ? "(no line)" : tail(slogs[0].substr(0, slogs[0].find('\n', at)), 0).c_str());
        CHECK_EQ(differ, 0);
        for (size_t k = 0; k < slogs.size(); ++k) CHECK(slogs[k].find("the leader stopped") != std::string::npos);
        if (differ) fprintf(stderr, "    leader:\n%s\n", tail(pp.lead.output(), 30).c_str());
    }
}

/* Eight layers, the stages' ranges in segments of one layer (RADIANCE_PP_SEG_LAYERS=1 + _SEG_PREFILL=1) with a BG lane: the
 * passes of other lanes run between a range's segments; the tokens are one process's. */
TEST(a_looped_chain_in_segments_with_a_bg_lane_serves_one_process_tokens) {
    World& w = world8();
    REQUIRE(w.ok);
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start(w, "", { "--max-num-seqs", "6" }));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    /* RADIANCE_PP_SEG_TEST_WAIT_MS=30: a range's next segment 30 ms after the one before it (the card time the host backend does not
     * take), so other frames' passes come between and a second BG body waits for the first's open range */
    const std::vector<std::string> fseg = { "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_PREFILL=1", "RADIANCE_PP_SEG_ROWS=64",
                                            "RADIANCE_PP_SEG_TEST_WAIT_MS=30" };
    /* one BG lane, then two (two newcomers' bodies in segments at once: one segment ring a rank, one open range at a time) */
    for (const char* bg : { "1", "2" }) {
    Serving pp;
    REQUIRE(pp.start(w, "0:1+7:8/1:3+5:6/3:5+6:7", { "--max-num-seqs", "6", "--pp-lanes", std::string(bg) == "1" ? "4" : "5" },
                     cat(kSplitEnv, { std::string("RADIANCE_PP_BG_LANE=") + bg }), {}, { {}, fseg, fseg }));
    const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
    kill(pp.lead.child.pid, SIGTERM);
    CHECK_EQ(pp.lead.finish(60), 0);
    std::vector<std::string> slogs;
    for (auto& s : pp.stage) {
        CHECK_EQ(s->finish(30), 0);
        slogs.push_back(s->output());
    }
    REQUIRE_EQ(ref.size(), got.size());
    int differ = 0;
    for (size_t i = 0; i < ref.size(); ++i) differ += ref[i] != got[i];
    const size_t at = slogs[0].rfind("the leader stopped after");
    fprintf(stderr, "    segments + %s BG lane(s): %d of %zu prompts differ; stage 1: %s\n", bg, differ, ref.size(),
            at == std::string::npos ? "(no line)" : slogs[0].substr(at, slogs[0].find('\n', at) - at).c_str());
    CHECK_EQ(differ, 0);
    for (const std::string& sl : slogs) CHECK(sl.find("segment boundaries") != std::string::npos);
    /* some steps ran in segments */
    CHECK(slogs[0].rfind("steps in segments") != std::string::npos);
    if (std::string(bg) == "2") CHECK(slogs[0].find(" 0 polls held a segment's save") == std::string::npos);   /* the rule acted */
    if (differ) fprintf(stderr, "    leader:\n%s\n    stage 1:\n%s\n", tail(pp.lead.output(), 30).c_str(), tail(slogs[0], 30).c_str());
    }
}

/* P3 round 2: the two follower stages' crossings in shared rings (RADIANCE_PP_CHAIN_LINK=shm: one ring a crossing a lane, made by
 * the receiver in a shared directory, mapped by the sender; nothing copied) -- one process's tokens at three lanes and in segments
 * with a BG lane; every ring file is gone once the stages are ready; a stage without the setting refuses by the 'link' fact. */
TEST(a_looped_chain_over_shared_rings_serves_one_process_tokens) {
    tiny::TempDir shm("pp_chain_shm");
    const std::vector<std::string> fshm = { "RADIANCE_PP_CHAIN_LINK=shm", "RADIANCE_PP_CHAIN_SHM_DIR=" + shm.path };
    auto files_in = [&]() {
        int n = 0;
        if (DIR* d = opendir(shm.path.c_str())) {
            while (dirent* e = readdir(d)) n += std::strncmp(e->d_name, "rad-p3-", 7) == 0;
            closedir(d);
        }
        return n;
    };
    struct Arm { World* (*w)(); const char* stages; const char* lanes; bool seg; int rings; };
    /* 6 layers, 3 lanes: S1 -> S2 into 2 and 4, S2 -> S1 into 3 = 3 crossings x 3 lanes; 8 layers in segments, 4 lanes + BG 1 */
    for (const Arm a : { Arm{ [] { return &world6(); }, "0:1+5:6/1:2+3:4/2:3+4:5", "3", false, 9 },
                         Arm{ [] { return &world8(); }, "0:1+7:8/1:3+5:6/3:5+6:7", "4", true, 12 } }) {
        World& w = *a.w();
        REQUIRE(w.ok);
        std::vector<std::vector<int32_t>> ref;
        {
            Serving one;
            REQUIRE(one.start(w, "", { "--max-num-seqs", "6" }));
            ref = lane_set(one.port);
            kill(one.lead.child.pid, SIGTERM);
            CHECK_EQ(one.lead.finish(60), 0);
        }
        std::vector<std::string> fe = fshm;
        if (a.seg) fe = cat(fe, { "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_PREFILL=1", "RADIANCE_PP_SEG_ROWS=64",
                                  "RADIANCE_PP_SEG_TEST_WAIT_MS=30" });
        Serving pp;
        REQUIRE(pp.start(w, a.stages, { "--max-num-seqs", "6", "--pp-lanes", a.lanes },
                         a.seg ? cat(kSplitEnv, { "RADIANCE_PP_BG_LANE=1" }) : kSplitEnv, {}, { {}, fe, fe }));
        const int left = files_in();
        const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        std::vector<std::string> slogs;
        for (auto& s : pp.stage) {
            CHECK_EQ(s->finish(30), 0);
            slogs.push_back(s->output());
        }
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) differ += ref[i] != got[i];
        /* each stage maps the other's files for what it sends: S1 sends 2 crossings, S2 1 (x lanes) */
        int mapped = 0;
        for (const std::string& sl : slogs) {
            const size_t at = sl.find(" shared ring(s) in ");
            if (at == std::string::npos) continue;
            size_t b = sl.rfind(" over ", at);
            mapped += b == std::string::npos ? 0 : std::atoi(sl.c_str() + b + 6);
        }
        const size_t at = slogs[0].rfind("the leader stopped after");
        fprintf(stderr, "    shared rings, %s, %s lanes%s: %d of %zu prompts differ; %d ring(s) mapped by the senders, %d file(s) left once "
                "ready; stage 1: %s\n", a.stages, a.lanes, a.seg ? " + segments + BG 1" : "", differ, ref.size(), mapped, left,
                at == std::string::npos ? "(no line)" : slogs[0].substr(at, slogs[0].find('\n', at) - at).c_str());
        CHECK_EQ(differ, 0);
        CHECK_EQ(mapped, a.rings);
        CHECK_EQ(left, 0);
        for (const std::string& sl : slogs) CHECK(sl.find("shared ring file(s) unlinked") != std::string::npos);
        if (differ) fprintf(stderr, "    leader:\n%s\n    stage 1:\n%s\n", tail(pp.lead.output(), 30).c_str(), tail(slogs[0], 30).c_str());
    }
    /* one stage with the shared link, the other without: the second rendezvous names the link and nobody serves; no file stays */
    World& w = world6();
    Serving b;
    CHECK(!b.start(w, "0:1+5:6/1:2+3:4/2:3+4:5", {}, {}, {}, { {}, {}, fshm }));
    CHECK(b.lead.finish(30) != 0);
    bool named = false;
    for (auto& st : b.stage) {
        if (!st) continue;
        CHECK(st->finish(30) != 0);
        named = named || st->output().find("differ: link") != std::string::npos;
    }
    if (!named) for (auto& st : b.stage) if (st) fprintf(stderr, "    a stage:\n%s\n", tail(st->output()).c_str());
    CHECK(named);
    CHECK_EQ(files_in(), 0);
}

/* P3 round 2, review F1 / T1: lever SNH (pp_snap_head 1) lends a follow-up turn's next chunk past a snapshot chunk; on a looped stage
 * that next chunk runs the stage's FIRST range while the snapshot chunk is still on its way to the stage's second range. The tiny
 * llama with windowed odd layers (RADIANCE_LLAMA_TEST_SWA=24: a RAD_KV_WINDOW group) and the 2-gram stand-in at 2 and 4 (CONV state) and
 * --checkpoint-interval 64; three clients, three turns each, then probes that resume AT each 64-row snapshot of the follow-up turns
 * (tokens + probabilities), against one process. 8 layers 0:1+7:8 / 1:3+5:6 / 3:5+6:7 (both stages' first ranges hold a windowed
 * layer: 1 on stage 1, 3 on stage 2), 4 lanes BG 2, pp_snap_head 1 and 0. Every turn and probe = one process's. Before review F1's
 * fix (cf0a40ad's stage loop: the whole save behind the frame's last pass) pp_snap_head 1 gave 6 of 19 differing, 0 gives 0. */
TEST(a_looped_stage_snapshot_lent_past_keeps_its_first_ranges_state) {
    World& w = world8ng();
    REQUIRE(w.ok);
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(9), prm(9);
        std::vector<std::future<void>> cl;
        for (int c = 0; c < 3; ++c)
            cl.push_back(std::async(std::launch::async, [&, c] {
                std::vector<int32_t> p = prompt_ids(7200 + c, 300 + 40 * c);
                for (int k = 0; k < 3; ++k) {
                    std::vector<int32_t>& o = out[(size_t)(3 * c + k)];
                    prm[(size_t)(3 * c + k)] = p;
                    o = complete(port, p, 10 + 2 * c);
                    p.insert(p.end(), o.begin(), o.end());
                    const std::vector<int32_t> more = prompt_ids(7300 + 10 * c + k, 90);
                    p.insert(p.end(), more.begin(), more.end());
                }
            }));
        for (auto& f : cl) f.get();
        for (int c = 0; c < 3; ++c)
            for (int k = 1; k < 3; ++k) {
                const std::vector<int32_t>& p = prm[(size_t)(3 * c + k)];
                const size_t from = prm[(size_t)(3 * c + k - 1)].size();
                for (size_t q = (from + 63) / 64 * 64; q + 10 < p.size(); q += 64) {
                    std::vector<int32_t> pr(p.begin(), p.begin() + (std::ptrdiff_t)(q + 10));
                    for (int32_t x : prompt_ids(7400 + 100 * c + 10 * k + q / 64, 6)) pr.push_back(x);
                    const json b = { { "prompt", pr }, { "n_predict", 6 }, { "temperature", 0.0 }, { "ignore_eos", true },
                                     { "return_tokens", true }, { "n_probs", 3 } };
                    Call call;
                    std::string body;
                    const json j = call.send(port, "/completion", b.dump()) && call.read(&body) == 200 ? json::parse(body, nullptr, false)
                                                                                                      : json();
                    std::vector<int32_t> o = j.is_object() && j.contains("tokens") ? j["tokens"].get<std::vector<int32_t>>()
                                                                                    : std::vector<int32_t>{};
                    if (!o.empty())
                        o.push_back((int32_t)std::hash<std::string>{}(j.value("completion_probabilities", json::array()).dump()));
                    out.push_back(o);
                }
            }
        return out;
    };
    /* + the 2-gram stand-in at layers 0, 2 and 4 (CONV state rewritten in place by every chunk: Engram's at 14 on the real stage 2), one
     * in each stage's first range */
    const std::vector<std::string> swa = { "RADIANCE_LLAMA_TEST_SWA=24", "RADIANCE_LLAMA_TEST_NGRAM=0,2,4" };
    const std::vector<std::string> ck = { "--checkpoint-interval", "64" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start(w, "", cat({ "--max-num-seqs", "6" }, ck), swa));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    const char* only = std::getenv("RAD_CHAIN_T1_SNH");   /* a debugging aid: one arm's pp_snap_head */
    for (int snh : { 1, 0 }) {
        if (only && std::atoi(only) != snh) continue;
        std::vector<std::string> env = cat(swa, { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_BG_LANE=2",
                                                  "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=2" });
        if (snh) env.push_back("RADIANCE_PP_SNAP_HEAD=1");
        Serving pp;
        REQUIRE(pp.start(w, "0:1+7:8/1:3+5:6/3:5+6:7", cat({ "--max-num-seqs", "6", "--pp-lanes", "4" }, ck), env));
        const std::vector<std::vector<int32_t>> got = load(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        std::vector<std::string> slogs;
        for (auto& st : pp.stage) {
            CHECK_EQ(st->finish(30), 0);
            slogs.push_back(st->output());
        }
        const std::string llog = pp.lead.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            differ += ref[i] != got[i];
        }
        long long saved = -1;
        int now = -1;
        if (const size_t at = llog.rfind("lever SNH (fn4 pp_snap_head "); at != std::string::npos)
            (void)std::sscanf(llog.c_str() + at, "lever SNH (fn4 pp_snap_head %d now, tp8 loop P70): %lld", &now, &saved);
        long long rs[2] = { -1, -1 }, sa[2] = { -1, -1 }, early[2] = { -1, -1 };
        for (size_t k = 0; k < slogs.size() && k < 2; ++k) {
            const std::string tag = "stage " + std::to_string(k + 1) + ": ";
            if (const size_t at = slogs[k].find(" checkpoint restore(s) and "); at != std::string::npos) {
                const size_t ls = slogs[k].rfind(tag, at);
                if (ls != std::string::npos)
                    (void)std::sscanf(slogs[k].c_str() + ls + tag.size(), "%lld checkpoint restore(s) and %lld save(s)", &rs[k], &sa[k]);
            }
            if (const size_t at = slogs[k].find(" range save(s) right behind a range"); at != std::string::npos) {
                const size_t ls = slogs[k].rfind(tag, at);
                if (ls != std::string::npos) (void)std::sscanf(slogs[k].c_str() + ls + tag.size(), "%lld", &early[k]);
            }
        }
        fprintf(stderr, "    looped stages, pp_snap_head %d: %d of %zu turns + probes differ; leader: %lld snapshots saved by node part; "
                        "stage 1 %lld restores / %lld saves (%lld range saves early), stage 2 %lld / %lld (%lld)\n", snh, differ, ref.size(),
                saved, rs[0], sa[0], early[0], rs[1], sa[1], early[1]);
        CHECK_EQ(differ, 0);
        CHECK(rs[0] > 0 && sa[0] > 0 && rs[1] > 0 && sa[1] > 0);
        CHECK(early[0] > 0 && early[1] > 0);   /* review F1's fix acted: an earlier range's rows saved behind it */
        if (snh) CHECK(saved > 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    stage 1:\n%s\n", tail(llog, 20).c_str(), tail(slogs[0], 20).c_str());
    }
}

/* P3 round 2: the async crossing paths on every node of a chain -- RADIANCE_PP_SEND_ASYNC (a payload packed into the node's card
 * staging buffer, copied into the ring from a side stream), RADIANCE_PP_RECV_ASYNC (copied from the ring into every rank's staging
 * buffer from a side stream, unpacked on the pass's) -- over kernel TCP and over shared rings: one process's tokens, and every
 * stage moved payloads both ways through them. */
TEST(the_async_crossing_paths_on_every_stage_keep_one_process_tokens) {
    World& w = world6();
    REQUIRE(w.ok);
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start(w, "", { "--max-num-seqs", "6" }));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    for (int shared = 0; shared < 2; ++shared) {
        tiny::TempDir shm("pp_chain_async");
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_PP_SEND_ASYNC=32", "RADIANCE_PP_RECV_ASYNC=32" });
        if (shared) env = cat(env, { "RADIANCE_PP_CHAIN_LINK=shm", "RADIANCE_PP_CHAIN_SHM_DIR=" + shm.path });
        Serving pp;
        REQUIRE(pp.start(w, "0:1+5:6/1:2+3:4/2:3+4:5", { "--max-num-seqs", "6", "--pp-lanes", "3" }, env));
        const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        std::vector<std::string> logs = { pp.lead.output() };
        for (auto& st : pp.stage) {
            CHECK_EQ(st->finish(30), 0);
            logs.push_back(st->output());
        }
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) differ += ref[i] != got[i];
        /* "RADIANCE_PP_SEND_ASYNC=32 -- A of this node's B X? payloads crossed from the side stream", "RADIANCE_PP_RECV_ASYNC=32 -- A of
         * this node's B X? receives (all ranks) came through the staging buffers" */
        auto first_num = [](const std::string& l, const char* tag) -> long long {
            const size_t at = l.rfind(tag);
            return at == std::string::npos ? -1 : std::atoll(l.c_str() + at + std::strlen(tag));
        };
        std::string by;
        bool every = true;
        for (size_t k = 0; k < logs.size(); ++k) {
            const long long sa = first_num(logs[k], "RADIANCE_PP_SEND_ASYNC=32 -- ");
            const long long ra = first_num(logs[k], "RADIANCE_PP_RECV_ASYNC=32 -- ");
            char b[160];
            std::snprintf(b, sizeof b, "%s%s%zu %lld sent / %lld received async", k ? "; " : "", k ? "stage " : "leader ", k, sa, ra);
            by += b;
            every = every && sa > 0 && ra > 0;
        }
        fprintf(stderr, "    async paths, %s: %d of %zu prompts differ; %s\n", shared ? "shared rings" : "kernel TCP", differ, ref.size(),
                by.c_str());
        CHECK_EQ(differ, 0);
        CHECK(every);
        if (differ || !every) fprintf(stderr, "    stage 1:\n%s\n", tail(logs[1], 30).c_str());
    }
}

/* P3 round 2, a measurement (RAD_TEST_LEVEL >= 2; RAD_CHAIN_OVERLAP="LANES:BG ..." picks the arms, default "3:0 5:0 5:2"): the
 * looped chain's decode overlap by node. Every op takes RADIANCE_HOST_TEST_OP_US (default 300) more on its rank's thread -- the card
 * time the tiny model does not take -- so each stage's pass costs what its layers cost; S concurrent greedy requests (default 12,
 * RAD_CHAIN_OVERLAP_SEQS) decode N tokens each (default 160). Prints each node's working share over the run (RADIANCE_PP_NODE_IDLE),
 * its parts by kind, a stage's stop line (waits for a range's input with passes queued / nothing to run) and the tokens a second. */
TEST(decode_overlap_by_stage_at_three_and_five_lanes) {
    if (radtest::level() < 2) SKIP("a measurement: RAD_TEST_LEVEL=2 RAD_TEST_FILTER=decode_overlap runs it (~3 min)");
    World& w = world6();
    REQUIRE(w.ok);
    const char* arms_env = std::getenv("RAD_CHAIN_OVERLAP");
    const std::string arms = arms_env && *arms_env ? arms_env : "3:0 5:0 5:2";
    const char* op_env = std::getenv("RAD_CHAIN_OVERLAP_OP_US");
    const std::string op_us = op_env && *op_env ? op_env : "300";
    const int n_seq = std::getenv("RAD_CHAIN_OVERLAP_SEQS") ? std::atoi(std::getenv("RAD_CHAIN_OVERLAP_SEQS")) : 12;
    const int n_tok = std::getenv("RAD_CHAIN_OVERLAP_TOKENS") ? std::atoi(std::getenv("RAD_CHAIN_OVERLAP_TOKENS")) : 160;
    auto lines = [](const std::string& log, const std::string& tag) {
        std::string o;
        for (size_t at = log.find(tag); at != std::string::npos; at = log.find(tag, at + 1)) {
            const size_t b = log.rfind('\n', at);
            const size_t e = log.find('\n', at);
            o += "      " + log.substr(b == std::string::npos ? 0 : b + 1, (e == std::string::npos ? log.size() : e) - (b == std::string::npos ? 0 : b + 1)) + "\n";
        }
        return o;
    };
    std::istringstream is(arms);
    std::string arm;
    while (is >> arm) {
        const int lanes = std::atoi(arm.c_str());
        const int bg = arm.find(':') != std::string::npos ? std::atoi(arm.c_str() + arm.find(':') + 1) : 0;
        /* START 34's leader ordering (READY_FIRST: the lane whose X2 landed first; LANE_ROWS / BG_ROWS) */
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_HOST_TEST_OP_US=" + op_us, "RADIANCE_PP_NODE_IDLE=1",
                                                        "RADIANCE_PP_NODE_IDLE_PARTS=1", "RADIANCE_PP_CHAIN_LINK=shm",
                                                        "RADIANCE_PP_READY_FIRST=1" });
        if (const char* x = std::getenv("RAD_CHAIN_OVERLAP_ENV"); x && *x) {   /* more K=V for every node */
            std::istringstream xs(x);
            std::string kv;
            while (xs >> kv) env.push_back(kv);
        }
        if (bg > 0) env.push_back("RADIANCE_PP_BG_LANE=" + std::to_string(bg));
        tiny::TempDir shm("pp_chain_ovl");
        env.push_back("RADIANCE_PP_CHAIN_SHM_DIR=" + shm.path);
        Serving pp;
        REQUIRE(pp.start(w, "0:1+5:6/1:2+3:4/2:3+4:5", { "--max-num-seqs", std::to_string(n_seq), "--pp-lanes", std::to_string(lanes) },
                         env));
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::future<std::vector<int32_t>>> f;
        for (int i = 0; i < n_seq; ++i)
            f.push_back(std::async(std::launch::async, [&pp, i, n_tok] { return complete(pp.port, prompt_ids(100 + i, 30), n_tok); }));
        int64_t toks = 0;
        for (auto& x : f) toks += (int64_t)x.get().size();
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        std::vector<std::string> slogs;
        for (auto& st : pp.stage) {
            CHECK_EQ(st->finish(30), 0);
            slogs.push_back(st->output());
        }
        CHECK_EQ(toks, (int64_t)n_seq * n_tok);
        fprintf(stderr, "    === %d lanes (BG %d), %d sequences x %d tokens, op +%s us: %.0f tokens in %.2f s = %.1f tok/s\n", lanes, bg, n_seq,
                n_tok, op_us.c_str(), (double)toks, wall, (double)toks / wall);
        const std::string ll = pp.lead.output();
        fprintf(stderr, "    leader:\n%s%s", lines(ll, "node idle (RADIANCE_PP_NODE_IDLE").c_str(), lines(ll, "node parts by kind").c_str());
        for (size_t k = 0; k < slogs.size(); ++k)
            fprintf(stderr, "    stage %zu:\n%s%s%s", k + 1, lines(slogs[k], "node idle (RADIANCE_PP_NODE_IDLE").c_str(),
                    lines(slogs[k], "node parts by kind").c_str(), (lines(slogs[k], "the leader stopped after") +
                                                                       lines(slogs[k], "waits with passes queued by cause") +
                                                                       lines(slogs[k], "pre-issued to an idle card")).c_str());
    }
}

/* A stage killed under a long request: the leader fails it and exits non-zero within seconds, and so does the other stage. */
TEST(a_killed_stage_fails_the_leaders_requests_and_every_node_exits) {
    World& w = world6();
    REQUIRE(w.ok);
    const std::vector<int32_t> p = prompt_ids(21, 50);
    Serving pp;
    REQUIRE(pp.start(w, "0:1+5:6/1:2+3:4/2:3+4:5", { "--pp-lanes", "2" }));
    const std::vector<int32_t> before = complete(pp.port, p, 16);
    REQUIRE(!before.empty());
    int st = 0;
    auto long_req = std::async(std::launch::async, [&] { return complete(pp.port, p, 4000, &st); });
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    kill(pp.stage[1]->child.pid, SIGKILL);   /* stage 2 */
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<int32_t> cut = long_req.get();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "    the request ended %.2f s after the kill with status %d and %zu tokens\n", s, st, cut.size());
    CHECK(st != 200 || cut.size() < 4000);
    CHECK(s < 10.0);
    const int ls = pp.lead.finish(30);
    const int s1 = pp.stage[0]->finish(30);
    fprintf(stderr, "    the leader exited %d, stage 1 %d\n", ls, s1);
    CHECK(ls != 0 && ls != 124);
    CHECK(s1 != 0 && s1 != 124);
}

/* Stages whose options differ all refuse to start, naming the option; a stage given other stages too. */
TEST(stages_whose_options_differ_refuse_to_start) {
    World& w = world6();
    REQUIRE(w.ok);
    tiny::TempDir d("pp_chain_diff");
    const ChainRun a = record_chain(w, d / "a", "0:1+5:6/1:2+3:4/2:3+4:5", { {}, {}, { "--max-num-seqs", "3" } });
    CHECK(a.leader != 0);
    for (int s : a.stage) CHECK(s != 0);
    const bool named = a.llog.find("option --max-num-seqs") != std::string::npos;
    if (!named) fprintf(stderr, "    leader:\n%s\n", tail(a.llog).c_str());
    CHECK(named);
    const ChainRun b = record_chain(w, d / "b", "0:1+5:6/1:2+3:4/2:3+4:5", { {}, { "--pp-stages", "0:1+5:6/1:3/3:5" } });
    CHECK(b.leader != 0);
    for (int s : b.stage) CHECK(s != 0);
    CHECK(b.llog.find("option --pp-stages") != std::string::npos);
}
/* P3 round 2 (the 8-card dry check's finding 19:55: two stages on the same cards read free VRAM at once): RADIANCE_PP_COLOC_DIR +
 * stage 1's RADIANCE_PP_COLOC_AFTER=2 -- stage 1 reads its budget only once stage 2 wrote this run's marker after allocating its
 * pools (review round 2 R2-C: markers named by the leader's run nonce; another run's marker in the directory is not taken; every
 * marker is gone once the chain is ready). Then (R2-C (a)) a stage 2 that dies before its marker: stage 1 stops within seconds,
 * not after RADIANCE_PP_COLOC_MS. */
TEST(stages_sharing_cards_size_their_vram_one_after_another) {
    World& w = world6();
    REQUIRE(w.ok);
    tiny::TempDir dir("pp_chain_coloc");
    REQUIRE(tiny::write_text(dir / "p3-coloc-00000000deadbeef-stage2", "1\n"));   /* another run's marker */
    auto markers = [&]() {
        int n = 0;
        if (DIR* d = opendir(dir.path.c_str())) {
            while (dirent* e = readdir(d)) n += std::strncmp(e->d_name, "p3-coloc-", 9) == 0;
            closedir(d);
        }
        return n;
    };
    const std::vector<int32_t> p = prompt_ids(61, 70);
    std::vector<int32_t> ref;
    {
        Serving one;
        REQUIRE(one.start(w, ""));
        ref = complete(one.port, p, 12);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    {
        Serving pp;
        /* RADIANCE_PP_COLOC_STRICT=1 (the dry check's finding 20:48): a stage refuses to start when it allocated on its cards after
         * its marker beyond the hold it took for its later allocations */
        REQUIRE(pp.start(w, "0:1+5:6/1:2+3:4/2:3+4:5", { "--pp-lanes", "2" },
                         { "RADIANCE_PP_COLOC_DIR=" + dir.path, "RADIANCE_PP_COLOC_STRICT=1" }, {},
                         { {}, { "RADIANCE_PP_COLOC_AFTER=2" }, {} }));
        CHECK(complete(pp.port, p, 12) == ref);
        CHECK_EQ(markers(), 1);   /* this run's are gone; the other run's stays */
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        std::vector<std::string> sl;
        for (auto& st : pp.stage) {
            CHECK_EQ(st->finish(30), 0);
            sl.push_back(st->output());
        }
        REQUIRE_EQ(sl.size(), (size_t)2);
        CHECK(sl[0].find("stage 1 sizes its VRAM after stage 2") != std::string::npos);
        CHECK(sl[0].find("stage 1 sizes its VRAM now") != std::string::npos);
        CHECK(sl[1].find("stage 2's pools are allocated") != std::string::npos);
        CHECK(sl[1].find("releases the ") != std::string::npos);
        CHECK(sl[1].find("stage 2's card bytes after its VRAM-order marker stayed within what it held there") != std::string::npos);
        if (const size_t at = sl[1].find("stage 2's card bytes after its VRAM-order marker"); at != std::string::npos)
            fprintf(stderr, "    %s\n", sl[1].substr(at, sl[1].find('\n', at) - at).c_str());
        if (const size_t at = sl[1].find("stage 2's pools are allocated and "); at != std::string::npos)
            fprintf(stderr, "    %s\n", sl[1].substr(at, sl[1].find('\n', at) - at).c_str());
    }
    /* the check's negative control: no hold (RADIANCE_PP_COLOC_TEST_HOLD=0) -> stage 2's later allocations land after its marker
     * beyond what it held -> under RADIANCE_PP_COLOC_STRICT=1 it refuses to start, by name */
    {
        Serving nh;
        CHECK(!nh.start(w, "0:1+5:6/1:2+3:4/2:3+4:5", { "--pp-lanes", "2" },
                        { "RADIANCE_PP_COLOC_DIR=" + dir.path, "RADIANCE_PP_COLOC_STRICT=1" }, {},
                        { {}, { "RADIANCE_PP_COLOC_AFTER=2" }, { "RADIANCE_PP_COLOC_TEST_HOLD=0" } }));
        bool named = false;
        for (auto& st : nh.stage)
            if (st) {
                st->finish(30);
                named = named || st->output().find("allocated") != std::string::npos &&
                                     st->output().find("after its VRAM-order marker beyond what it held there") != std::string::npos;
            }
        if (nh.lead.child.pid > 0) nh.lead.finish(30);
        fprintf(stderr, "    without the hold: the start %s by name\n", named ? "refused" : "was NOT refused");
        CHECK(named);
    }
    /* stage 2 waits on stage 1 and stage 1 on stage 2 (a start that cannot size), then stage 2 is killed: stage 1 must stop at once */
    Serving dead;
    std::thread killer;
    std::atomic<bool> stop{ false };
    const auto t0 = std::chrono::steady_clock::now();
    killer = std::thread([&] {
        for (int i = 0; i < 600 && !stop; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (dead.stage.size() == 2 && dead.stage[1] && dead.stage[1]->output().find("sizes its VRAM after stage 1") != std::string::npos) {
                kill(dead.stage[1]->child.pid, SIGKILL);
                return;
            }
        }
    });
    CHECK(!dead.start(w, "0:1+5:6/1:2+3:4/2:3+4:5", { "--pp-lanes", "2" }, { "RADIANCE_PP_COLOC_DIR=" + dir.path, "RADIANCE_PP_COLOC_MS=600000" },
                      {}, { {}, { "RADIANCE_PP_COLOC_AFTER=2" }, { "RADIANCE_PP_COLOC_AFTER=1" } }));
    stop = true;
    killer.join();
    int s1 = -1;
    std::string o1;
    if (dead.stage.size() == 2 && dead.stage[0]) {
        s1 = dead.stage[0]->finish(30);
        o1 = dead.stage[0]->output();
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "    stage 2 killed before its marker: stage 1 exited %d after %.1f s in all (RADIANCE_PP_COLOC_MS 600 s)\n", s1, secs);
    CHECK(s1 != 0);
    CHECK(secs < 120.0);
    CHECK(o1.find("hung up while stage 1 waited for stage 2's pools") != std::string::npos);
    if (dead.lead.child.pid > 0) dead.lead.finish(30);
}

/* review round 2 R2-B: a gone start's ring files (no process holds them) are swept by the next start's stage; a live stage's files
 * are not touched (each maker holds LOCK_SH on its files for life) */
TEST(a_gone_starts_shared_ring_files_are_swept_by_the_next_start) {
    World& w = world6();
    REQUIRE(w.ok);
    tiny::TempDir shm("pp_chain_sweep");
    for (const char* f : { "rad-p3-00000000deadbeef-x2-l0", "rad-p3-00000000deadbeef-x3-l1" }) {   /* two hours old */
        REQUIRE(tiny::write_text(shm / f, std::string(4096, 'x')));
        struct timespec ts[2];
        clock_gettime(CLOCK_REALTIME, &ts[0]);
        ts[0].tv_sec -= 7200;
        ts[1] = ts[0];
        REQUIRE(utimensat(AT_FDCWD, (shm / f).c_str(), ts, 0) == 0);
    }
    Serving pp;
    REQUIRE(pp.start(w, "0:1+5:6/1:2+3:4/2:3+4:5", { "--pp-lanes", "2" }, {}, {},
                     { {}, { "RADIANCE_PP_CHAIN_LINK=shm", "RADIANCE_PP_CHAIN_SHM_DIR=" + shm.path },
                       { "RADIANCE_PP_CHAIN_LINK=shm", "RADIANCE_PP_CHAIN_SHM_DIR=" + shm.path } }));
    CHECK(!complete(pp.port, prompt_ids(71, 40), 6).empty());
    int left = 0;
    if (DIR* d = opendir(shm.path.c_str())) {
        while (dirent* e = readdir(d)) left += std::strncmp(e->d_name, "rad-p3-", 7) == 0;
        closedir(d);
    }
    kill(pp.lead.child.pid, SIGTERM);
    CHECK_EQ(pp.lead.finish(60), 0);
    std::string all;
    for (auto& st : pp.stage) {
        CHECK_EQ(st->finish(30), 0);
        all += st->output();
    }
    /* both stages sweep at their start (whichever comes first takes a file): the counts add up to the two files */
    long long swept = 0;
    const std::string tag = " ring file(s) of a start that is gone removed";
    for (size_t at = all.find(tag); at != std::string::npos; at = all.find(tag, at + 1)) {
        size_t b = at;
        while (b > 0 && std::isdigit((unsigned char)all[b - 1])) --b;
        swept += std::atoll(all.c_str() + b);
    }
    fprintf(stderr, "    %d ring file(s) left while serving; %lld swept\n", left, swept);
    CHECK_EQ(left, 0);
    CHECK_EQ(swept, 2LL);
}

/* review F5 / T11: a stage whose checkpoint store is smaller than the leader's (--checkpoint-slots 4 against 8, the option let
 * through RADIANCE_PP_ALLOW_DIFF) is refused at the second rendezvous by name, as the two-node follower is, instead of failing
 * the chain at its first save past the store. The windowed llama (RADIANCE_LLAMA_TEST_SWA): snapshots exist. */
TEST(a_stage_with_fewer_checkpoint_slots_than_the_leader_refuses_to_start) {
    World& w = world8();
    REQUIRE(w.ok);
    const std::vector<std::string> env = { "RADIANCE_LLAMA_TEST_SWA=24", "RADIANCE_PP_ALLOW_DIFF=option --checkpoint-slots" };
    Serving b;
    CHECK(!b.start(w, "0:1+7:8/1:3+5:6/3:5+6:7", { "--checkpoint-interval", "64", "--checkpoint-slots", "8" }, env, { {}, {},
                   { "--checkpoint-slots", "4" } }));
    CHECK(b.lead.finish(30) != 0);
    bool named = false;
    for (auto& st : b.stage) {
        if (!st) continue;
        CHECK(st->finish(30) != 0);
        named = named || st->output().find("checkpoint slots: the leader hands out 8, stage 2 holds 4") != std::string::npos;
    }
    named = named || b.lead.output().find("checkpoint slots: the leader hands out 8, stage 2 holds 4") != std::string::npos;
    if (!named) fprintf(stderr, "    leader:\n%s\n", tail(b.lead.output(), 30).c_str());
    CHECK(named);
    /* the same store on every stage starts */
    Serving ok;
    CHECK(ok.start(w, "0:1+7:8/1:3+5:6/3:5+6:7", { "--checkpoint-interval", "64", "--checkpoint-slots", "8" }, env));
    if (ok.port > 0) CHECK(!complete(ok.port, prompt_ids(51, 90), 6).empty());
    kill(ok.lead.child.pid, SIGTERM);
    CHECK_EQ(ok.lead.finish(60), 0);
}

/* A switch request reaches every stage through the leader's ask (fanned out; taken when no stage refuses), the chain serves on
 * with one process's tokens; a value every stage refuses is refused by name. */
TEST(a_switch_request_reaches_every_stage_and_the_chain_serves_on) {
    World& w = world6();
    REQUIRE(w.ok);
    const std::vector<int32_t> p = prompt_ids(31, 50);
    std::vector<int32_t> ref;
    {
        Serving one;
        REQUIRE(one.start(w, ""));
        ref = complete(one.port, p, 16);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    Serving pp;
    REQUIRE(pp.start(w, "0:1+5:6/1:2+3:4/2:3+4:5", { "--pp-lanes", "2" }));
    CHECK(complete(pp.port, p, 16) == ref);
    std::string out;
    Call c;
    int st = c.send(pp.port, "/admin/fn4", json{ { "aql_acq", 1 }, { "sched_row_cap", 48 } }.dump()) ? c.read(&out) : -1;
    CHECK_EQ(st, 200);
    if (st != 200) fprintf(stderr, "    POST: %d %s\n", st, out.c_str());
    CHECK(complete(pp.port, p, 16) == ref);
    Call c2;
    st = c2.send(pp.port, "/admin/fn4", json{ { "gg_gemv", 7 } }.dump()) ? c2.read(&out) : -1;
    CHECK_EQ(st, 400);
    CHECK(complete(pp.port, p, 16) == ref);
    kill(pp.lead.child.pid, SIGTERM);
    CHECK_EQ(pp.lead.finish(60), 0);
    for (auto& s : pp.stage) {
        CHECK_EQ(s->finish(30), 0);
        CHECK(s->output().find("aql_acq=1") != std::string::npos);
    }
}

/* A stage stopped by a signal tells the others (kBye): it exits 0, the other stage stops cleanly with it, the leader goes down. */
TEST(a_stopped_stage_stops_the_chain) {
    World& w = world6();
    REQUIRE(w.ok);
    Serving pp;
    REQUIRE(pp.start(w, "0:1+5:6/1:2+3:4/2:3+4:5", { "--pp-lanes", "2" }));
    CHECK(!complete(pp.port, prompt_ids(41, 40), 8).empty());
    kill(pp.stage[0]->child.pid, SIGTERM);   /* stage 1 */
    const int s1 = pp.stage[0]->finish(30);
    const int s2 = pp.stage[1]->finish(30);
    const int ls = pp.lead.finish(30);
    fprintf(stderr, "    stage 1 exit %d, stage 2 exit %d, leader exit %d\n", s1, s2, ls);
    CHECK_EQ(s1, 0);
    CHECK(s2 != 124 && ls != 124);   /* every node went down within the time */
    CHECK(ls != 0);                  /* the leader cannot serve without the stage */
}

/* P3K (29.11.2026, the KVIX line under the chain): the KV levers of the AgentX start on a looped chain -- KVRAM (the latent class,
 * RADIANCE_LLAMA_TEST_KVRAM=1) and KVIX (the strict class, =2: every sequence of a step wholly resident before the pass) with the
 * leader's residency records in every step frame, fanned out to both stages and applied by each before its frame's first pass
 * (pp_ck_apply kind 2); the id space capped at 8192 tokens (RADIANCE_KVRAM_TOKENS: the mirrors fit the host) on a 160 MiB stand-in
 * card. The stages run frames out of arrival order (a decode frame passes others), so the claim is the residency's:
 * whatever the slot state at a pass, the bytes read are the mirror's. Arms at 3 lanes: KVRAM slot cache 256 tokens; KVIX 6144
 * (every live table) and 256 (rows left in place). Claims: one plain process's greedy tokens, every node exits 0, no E line, every
 * KVRAM verify clean on all three nodes, the slot caches agreed over every link. Negative controls: RADIANCE_KVRAM_TEST_MUT=1 (a
 * promotion's copy skipped) must differ or be caught by the verify; KVIX on the leader and stage 1 only (stage 2 the latent
 * class) is refused at the second rendezvous by name. */
TEST(a_looped_chain_serves_one_process_tokens_with_kvram_and_the_kvix_strict_class) {
    World& w = world6();
    REQUIRE(w.ok);
    const char* kStages = "0:1+5:6/1:2+3:4/2:3+4:5";
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start(w, "", { "--max-num-seqs", "6" }));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    REQUIRE(!ref.empty());
    struct Arm { const char* name; int cls; int slots; int ix; int mut; };
    int caught = -1;
    for (const Arm a : { Arm{ "KVRAM latent class, slot cache 256", 1, 256, -1, 0 },
                         Arm{ "KVIX strict class, cache 6144 (every live table)", 2, 256, 6144, 0 },
                         Arm{ "KVIX strict class, cache 256 (rows left in place)", 2, 256, 256, 0 },
                         Arm{ "ctl: KVRAM, a promotion's copy skipped", 1, 256, -1, 1 } }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_KVRAM=1", "RADIANCE_LLAMA_TEST_KVRAM=" + std::to_string(a.cls),
                                                        "RADIANCE_KVRAM_SLOT_TOKENS=" + std::to_string(a.slots), "RADIANCE_KVRAM_VERIFY=1",
                                                        "RADIANCE_HOST_VRAM_MIB=160", "RADIANCE_KVRAM_TOKENS=8192" });
        if (a.ix > 0) env.push_back("RADIANCE_KVIX_SLOT_TOKENS=" + std::to_string(a.ix));
        if (a.mut) env.push_back("RADIANCE_KVRAM_TEST_MUT=" + std::to_string(a.mut));
        Serving pp;
        const bool started = pp.start(w, kStages, { "--max-num-seqs", "6", "--pp-lanes", "3" }, env);
        if (!started) {
            fprintf(stderr, "    %s: the start failed\n    leader:\n%s\n", a.name, tail(pp.lead.output(), 30).c_str());
            for (auto& s : pp.stage) if (s) fprintf(stderr, "    a stage:\n%s\n", tail(s->output(), 20).c_str());
        }
        REQUIRE(started);
        const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        const int lrc = pp.lead.finish(60);
        std::vector<int> src;
        std::vector<std::string> logs = { pp.lead.output() };
        for (auto& s : pp.stage) {
            src.push_back(s->finish(30));
            logs.push_back(s->output());
        }
        int differ = 0;
        const bool same_n = ref.size() == got.size();
        for (size_t i = 0; same_n && i < ref.size(); ++i) if (ref[i] != got[i]) ++differ;
        if (!same_n) differ = 1 << 20;
        size_t elines = 0, verify_bad = 0, verify_ok = 0, applied = 0, agreed = 0;
        for (size_t k = 0; k < logs.size(); ++k) {
            const std::string& lg = logs[k];
            for (size_t at = 0; (at = lg.find("\nE ", at)) != std::string::npos; ++at) ++elines;
            for (size_t at = 0; (at = lg.find("are NOT their mirror rows", at)) != std::string::npos; ++at) ++verify_bad;
            for (size_t at = 0; (at = lg.find("every slot = its mirror rows", at)) != std::string::npos; ++at) ++verify_ok;
            if (k > 0 && lg.find("kvram verify (follower") != std::string::npos) ++applied;
            if (lg.find("pipeline chain: KVRAM slot cache agreed at " + std::to_string(a.slots) + " tokens on every stage") != std::string::npos &&
                (a.ix <= 0 || lg.find("pipeline chain: KVIX slot cache agreed at " + std::to_string(a.ix) + " tokens on every stage") != std::string::npos))
                ++agreed;
        }
        const size_t at = logs[1].rfind("passes went before an older frame's");
        fprintf(stderr, "    %s: %d of %zu prompts differ from one plain process; verify %zu clean / %zu differing, stages verifying %zu of 2, "
                        "agreed on %zu of 3 nodes; exits %d / %d / %d, E lines %zu; stage 1: %s\n",
                a.name, differ, ref.size(), verify_ok, verify_bad, applied, agreed, lrc, src.size() > 0 ? src[0] : -1,
                src.size() > 1 ? src[1] : -1, elines,
                at == std::string::npos ? "(no line)" : tail(logs[1].substr(0, logs[1].find('\n', at)), 0).c_str());
        if (a.mut) {
            caught = differ > 0 || verify_bad > 0 || elines > 0 ? 1 : 0;
            continue;
        }
        if (differ || lrc || elines) fprintf(stderr, "    leader:\n%s\n", tail(logs[0], 30).c_str());
        CHECK_EQ(differ, 0);
        CHECK_EQ(lrc, 0);
        for (int s : src) CHECK_EQ(s, 0);
        CHECK_EQ(elines, (size_t)0);
        CHECK_EQ(verify_bad, (size_t)0);
        CHECK(verify_ok > 0);
        CHECK_EQ(applied, (size_t)2);
        CHECK_EQ(agreed, (size_t)3);
    }
    fprintf(stderr, "    control (a promotion's copy skipped) caught: %d\n", caught);
    CHECK_EQ(caught, 1);
    /* KVIX's class on two of the three nodes (stage 2 the latent class), both caches 256 tokens so the slot counts agree: refused by
     * name, by the class alone (the group facts carry ' kvix' on a chain too) */
    {
        const std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_KVRAM=1", "RADIANCE_LLAMA_TEST_KVRAM=2", "RADIANCE_KVRAM_SLOT_TOKENS=256",
                                                              "RADIANCE_KVIX_SLOT_TOKENS=256", "RADIANCE_PP_ALLOW_DIFF=env RADIANCE_LLAMA_TEST_KVRAM",
                                                              "RADIANCE_HOST_VRAM_MIB=160", "RADIANCE_KVRAM_TOKENS=8192" });
        Serving pp;
        const bool started = pp.start(w, kStages, { "--max-num-seqs", "6", "--pp-lanes", "3" }, env, {},
                                      { {}, {}, { "RADIANCE_LLAMA_TEST_KVRAM=1" } });
        std::string all = pp.lead.output();
        if (started) kill(pp.lead.child.pid, SIGTERM);
        pp.lead.finish(30);
        for (auto& s : pp.stage) if (s) { s->finish(30); all += s->output(); }
        const bool named = all.find("kvram_slots 16 kvix") != std::string::npos && all.find("refuse to serve") != std::string::npos;
        fprintf(stderr, "    KVIX on the leader and stage 1 only (stage 2 the latent class): %s\n",
                started ? "STARTED" : named ? "refused by name" : "failed without the name");
        CHECK(!started);
        CHECK(named);
    }
}

/* P3K (29.11.2026): the leader of a chain takes no band / tail band / reverse band pass whatever its env says (the AgentX s19 env
 * carries RADIANCE_PP_TAIL_BAND=6 + the plugin's tail band; a stage refuses such a pass and the chain goes down). The leader alone
 * declares the stand-in's tail band (RADIANCE_LLAMA_PP_TBAND=1: a stage refuses the env) and asks for it (RADIANCE_PP_TAIL_BAND=2: a
 * BG lane's fresh prompts and any prompt-only step, at 3 lanes with a BG lane): one process's greedy tokens, every node exits 0, the leader says the band is not
 * taken, no stage names a band pass. */
TEST(a_chains_leader_takes_no_tail_band_whatever_its_env_says) {
    World& w = world6();
    REQUIRE(w.ok);
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start(w, "", { "--max-num-seqs", "6" }));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    Serving pp;
    const std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_PP_BG_LANE=1", "RADIANCE_LLAMA_PP_TBAND=1", "RADIANCE_PP_TAIL_BAND=2",
                                                          "RADIANCE_PP_ALLOW_DIFF=env RADIANCE_LLAMA_PP_TBAND,env RADIANCE_PP_TAIL_BAND" });
    const std::vector<std::string> unset = { "RADIANCE_LLAMA_PP_TBAND", "RADIANCE_PP_TAIL_BAND" };
    REQUIRE(pp.start(w, "0:1+5:6/1:2+3:4/2:3+4:5", { "--max-num-seqs", "6", "--pp-lanes", "3" }, env, {}, { {}, unset, unset }));
    const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
    kill(pp.lead.child.pid, SIGTERM);
    CHECK_EQ(pp.lead.finish(60), 0);
    std::string slogs;
    for (auto& st : pp.stage) {
        CHECK_EQ(st->finish(30), 0);
        slogs += st->output();
    }
    int differ = 0;
    REQUIRE_EQ(ref.size(), got.size());
    for (size_t i = 0; i < ref.size(); ++i) differ += ref[i] != got[i] ? 1 : 0;
    const std::string ll = pp.lead.output();
    const bool said = ll.find("RADIANCE_PP_TAIL_BAND=2 is not taken by a chain's leader") != std::string::npos;
    const bool refused = slogs.find("a band / tail band / reverse pass") != std::string::npos;
    fprintf(stderr, "    tail band asked on the chain's leader: %d of %zu prompts differ; said %d, a stage refused a band pass %d\n", differ,
            ref.size(), said, refused);
    CHECK_EQ(differ, 0);
    CHECK(said);
    CHECK(!refused);
}

/* P3K: lever PRB on a follower stage is refused by name (chain_loop runs no PRB; its host copies would stay pinned unused); the
 * leader keeps its own value. */
TEST(lever_prb_on_a_follower_stage_is_refused_by_name) {
    World& w = world6();
    REQUIRE(w.ok);
    const char* kStages = "0:1+5:6/1:2+3:4/2:3+4:5";
    const int base = free_ports(8 * 3);
    std::string log;
    const int st = tiny::run(engine_argv(w.llama_rad, cat(cat({ "--host", "127.0.0.1", "--port", "0" }, shape()),
                                                          chain_args(2, kStages, base))),
                             engine_env({ "RADIANCE_PP_PRB=1" }), &log, 60);
    const bool named = log.find("RADIANCE_PP_PRB=1 on follower stage 2") != std::string::npos;
    fprintf(stderr, "    PRB=1 on stage 2: exit %d, %s\n", st, named ? "refused by name" : "not named");
    if (!named) fprintf(stderr, "%s\n", tail(log, 20).c_str());
    CHECK(st != 0);
    CHECK(named);
}

/* P3K (29.11., run p3all1 on the cards): a stage that reaches its links late. A stage starts its links' threads only after every one
 * of its data paths; there the leader sat in its verbs exchange with stage 2 (stage 2 still mapping stage 1's shared ring files) while
 * stage 1's heartbeat thread watched the silence from its own start(): 'stage 0 did not report ready: no frame from the peer for 2002
 * ms' and a live chain went down at its first start. RADIANCE_PP_CHAIN_TEST_LATE_MS=4000 on one stage (dead after 2000 ms on every
 * node, the followers' crossing over shared rings as on the cards): stage 2 late, then the leader late -- the chain serves one
 * process's tokens, and every node names the late peer's first frame; the control (RADIANCE_PP_CHAIN_WATCH_FIRST=0: the watch from
 * start(), the binary before) goes down with the cards' error. */
TEST(a_stage_that_reaches_its_links_late_does_not_trip_the_others_silence_watch) {
    World& w = world6();
    REQUIRE(w.ok);
    const char* kStages = "0:1+5:6/1:2+3:4/2:3+4:5";
    tiny::TempDir shm("pp_chain_late");
    const std::vector<std::string> fshm = { "RADIANCE_PP_CHAIN_LINK=shm", "RADIANCE_PP_CHAIN_SHM_DIR=" + shm.path };
    const std::string late = "RADIANCE_PP_CHAIN_TEST_LATE_MS=4000";
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start(w, "", { "--max-num-seqs", "6" }));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { const char* what; int late_rank; };
    for (const Arm a : { Arm{ "stage 2 late", 2 }, Arm{ "the leader late", 0 } }) {
        Serving pp;
        const std::vector<std::string> env = a.late_rank == 0 ? cat(kSplitEnv, { late }) : kSplitEnv;
        std::vector<std::vector<std::string>> fenv = { {}, fshm, fshm };
        if (a.late_rank > 0) fenv[(size_t)a.late_rank].push_back(late);
        /* the leader's env reaches the stages too (Serving::start): a late leader's hook is unset on them */
        if (a.late_rank == 0) for (size_t k = 1; k < fenv.size(); ++k) fenv[k].push_back("RADIANCE_PP_CHAIN_TEST_LATE_MS");
        const bool up = pp.start(w, kStages, { "--max-num-seqs", "6", "--pp-lanes", "3" }, env, {}, fenv);
        CHECK(up);
        if (!up) continue;
        const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        std::vector<std::string> logs = { pp.lead.output() };
        for (auto& st : pp.stage) {
            CHECK_EQ(st->finish(30), 0);
            logs.push_back(st->output());
        }
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) differ += ref[i] != got[i] ? 1 : 0;
        /* every other node names the late one's first frame past the dead bound */
        int named = 0, hooked = 0;
        for (size_t k = 0; k < logs.size(); ++k) {
            hooked += logs[k].find("RADIANCE_PP_CHAIN_TEST_LATE_MS=4000 (a test hook)") != std::string::npos;
            if ((int)k == a.late_rank) continue;
            named += logs[k].find("stage " + std::to_string(a.late_rank) + "'s first frame came ") != std::string::npos;
        }
        fprintf(stderr, "    %s (4000 ms, dead after 2000 ms): %d of %zu prompts differ; %d of 2 other nodes named its late first frame, "
                "hook on %d node(s)\n", a.what, differ, ref.size(), named, hooked);
        CHECK_EQ(differ, 0);
        CHECK_EQ(hooked, 1);
        CHECK_EQ(named, 2);
        for (const std::string& l : logs) CHECK(l.find("is watched from its peer's first frame") != std::string::npos);
    }
    /* the control: the watch from each link's start() (the binary before) -- stage 2 late takes the chain down at its start */
    {
        Serving b;
        const std::vector<std::string> ctl = cat(kSplitEnv, { "RADIANCE_PP_CHAIN_WATCH_FIRST=0" });
        std::vector<std::vector<std::string>> fenv = { {}, fshm, cat(fshm, { late }) };
        CHECK(!b.start(w, kStages, { "--max-num-seqs", "6", "--pp-lanes", "3" }, ctl, {}, fenv));
        CHECK(b.lead.finish(60) != 0);
        bool silence = b.lead.output().find("no frame from the peer for") != std::string::npos;
        for (auto& st : b.stage) {
            if (!st) continue;
            CHECK(st->finish(60) != 0);
            silence = silence || st->output().find("no frame from the peer for") != std::string::npos;
        }
        fprintf(stderr, "    control (RADIANCE_PP_CHAIN_WATCH_FIRST=0, stage 2 late): the chain went down on the silence watch %d\n", silence);
        CHECK(silence);
    }
}

/* P3K round 3 (card run p3all2, 29.11.; COORD 22:44 / 22:52): rule B of a DRAFTED looped chain, and why the cards' identity cells
 * broke it. p3all2's leader carried RADIANCE_DRAFT_FORCE_AL (the AgentX measurement switch, from s19's env): a chain verify of d
 * drafts then EMITS its first f drafts AS DRAFTED, f drawn from (the lane scheduler's step number, the StepSlot, a seed)
 * (sched/force_al.h) -- so the text a request gets depends on WHEN it runs. pp_chain_test had no drafted case. Here: the DSpark
 * fixture (6 layers, its tap at 5 inside the leader's tail [5, 6), block 3), the looped chain 0:1+5:6 / 1:2+3:4 / 2:3+4:5 at 5
 * lanes with S1 <-> S2 over shared rings (the card form), the cards' identity sequence: a1 (six prompts one at a time = gs: a1's
 * form), a1b right after, a load set (the six at once beside six others = loadid's form), a1c after it:
 *   FORCE_AL unset: a1 = a1b = a1c = the load set's six = one drafted process's tokens (rule A + B), some drafts accepted, some not;
 *     again in the cards' lane form (BG lanes 2, ready-first, the stages' ranges in segments with 30 ms between them);
 *   FORCE_AL on every node (the cards' golden table at depths 1-3): the forced line on the leader, and a1 vs a1b / a1c differ (the
 *     p3all2 symptom, by construction of the switch, not the chain's), and so do two passes of ONE process under it. */
namespace {
struct Drafted { std::vector<int32_t> tok; long long drafted = 0, accepted = 0; };
Drafted complete_drafted(int port, const std::vector<int32_t>& prompt, int n) {
    const json b = { { "prompt", prompt }, { "n_predict", n }, { "temperature", 0.0 }, { "ignore_eos", true }, { "return_tokens", true } };
    Call c;
    std::string out;
    Drafted d;
    if (!(c.send(port, "/completion", b.dump()) && c.read(&out) == 200)) return d;
    const json j = json::parse(out, nullptr, false);
    if (!j.is_object() || !j.contains("tokens")) return d;
    d.tok = j["tokens"].get<std::vector<int32_t>>();
    d.drafted = j.value(json::json_pointer("/timings/draft_n"), (long long)0);
    d.accepted = j.value(json::json_pointer("/timings/draft_n_accepted"), (long long)0);
    return d;
}
/* the identity set's six prompts: one repetitive (the drafter can follow it), five of words */
std::vector<std::pair<std::vector<int32_t>, int>> id_prompts() {
    std::vector<std::pair<std::vector<int32_t>, int>> p;
    std::vector<int32_t> rep;
    for (int k = 0; k < 6; ++k) for (int32_t t : prompt_ids(21, 24)) rep.push_back(t);
    p.push_back({ rep, 40 });
    for (uint64_t s : { 22, 23, 24, 25, 26 }) p.push_back({ prompt_ids(s, 40 + 9 * s), 36 });
    return p;
}
std::vector<Drafted> id_alone(int port) {
    std::vector<Drafted> out;
    for (const auto& q : id_prompts()) out.push_back(complete_drafted(port, q.first, q.second));
    return out;
}
/* the six at once beside six others; the six's replies */
std::vector<Drafted> id_load(int port) {
    std::vector<std::future<Drafted>> f, other;
    for (const auto& q : id_prompts())
        f.push_back(std::async(std::launch::async, [port, q] { return complete_drafted(port, q.first, q.second); }));
    for (uint64_t s : { 31, 32, 33, 34, 35, 36 })
        other.push_back(std::async(std::launch::async, [port, s] { return complete_drafted(port, prompt_ids(s, 30 + 11 * s), 30); }));
    std::vector<Drafted> out;
    for (auto& x : f) out.push_back(x.get());
    for (auto& x : other) x.get();
    return out;
}
int n_differ(const std::vector<Drafted>& a, const std::vector<Drafted>& b) {
    int n = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) n += a[i].tok != b[i].tok || a[i].tok.empty();
    return n + (int)(a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
}
}  // namespace

TEST(a_drafted_looped_chain_keeps_rule_b_and_the_forced_acceptance_does_not) {
    World& w = worldds6();
    REQUIRE(w.ok);
    REQUIRE(worldds8().ok);
    const char* kStages = "0:1+5:6/1:2+3:4/2:3+4:5";
    tiny::TempDir shm("pp_chain_det");
    const std::vector<std::string> fshm = { "RADIANCE_PP_CHAIN_LINK=shm", "RADIANCE_PP_CHAIN_SHM_DIR=" + shm.path };
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3", "--max-num-seqs", "6" };
    const std::string table = "1:1.81,2:2.43,3:2.90";
    const std::vector<std::string> fal = { "RADIANCE_DRAFT_FORCE_AL=" + table, "RADIANCE_SPEC_DECODE_METRICS=1" };
    /* one drafted process: the reference (FORCE_AL unset) and two passes under FORCE_AL */
    std::vector<Drafted> ref, one_f1, one_f2;
    for (int f = 0; f < 2; ++f) {
        Serving one;
        REQUIRE(one.start(w, "", spec, f ? fal : std::vector<std::string>{}));
        if (f) { one_f1 = id_alone(one.port); one_f2 = id_alone(one.port); } else ref = id_alone(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
        if (f) CHECK(one.lead.output().find("RADIANCE_DRAFT_FORCE_AL=" + table + ": MEASUREMENT ONLY") != std::string::npos);
    }
    long long drafted = 0, accepted = 0;
    for (const Drafted& d : ref) { CHECK(!d.tok.empty()); drafted += d.drafted; accepted += d.accepted; }
    CHECK(drafted > accepted);
    CHECK(accepted > 0);
    const int one_ff = n_differ(one_f1, one_f2), one_fr = n_differ(ref, one_f1);
    fprintf(stderr, "    one process, DSpark block 3: %lld drafted, %lld accepted over %zu prompts; under FORCE_AL two passes: %d of %zu "
            "differ (vs the unforced: %d)\n", drafted, accepted, ref.size(), one_ff, ref.size(), one_fr);
    CHECK(one_ff > 0);
    /* arms: FORCE_AL unset; unset in the cards' lane form (BG lanes 2, ready-first, the stages' ranges in segments with 30 ms between
     * them so other lanes' passes come between: p3all2's RADIANCE_PP_BG_LANE=2 / READY_FIRST=1 / SEG_LAYERS); FORCE_AL on */
    struct Arm { int f; bool card; };
    for (const Arm arm : { Arm{ 0, false }, Arm{ 0, true }, Arm{ 1, false } }) {
        const int f = arm.f;
        Serving pp;
        std::vector<std::string> env = f ? cat(kSplitEnv, fal) : kSplitEnv;
        std::vector<std::string> fe = fshm;
        if (arm.card) {
            env = cat(env, { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1" });
            fe = cat(fe, { "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_PREFILL=1", "RADIANCE_PP_SEG_ROWS=64", "RADIANCE_PP_SEG_TEST_WAIT_MS=30" });
        }
        /* the cards' form on 8 layers (two-layer ranges, so a range has a segment boundary): its own one-process reference */
        World& wa = arm.card ? worldds8() : w;
        std::vector<Drafted> ref8;
        if (arm.card) {
            Serving one;
            REQUIRE(one.start(wa, "", spec));
            ref8 = id_alone(one.port);
            kill(one.lead.child.pid, SIGTERM);
            CHECK_EQ(one.lead.finish(60), 0);
        }
        REQUIRE(pp.start(wa, arm.card ? "0:1+7:8/1:3+5:6/3:5+6:7" : kStages, cat(spec, { "--pp-lanes", "5" }), env, {}, { {}, fe, fe }));
        const std::vector<Drafted> a1 = id_alone(pp.port), a1b = id_alone(pp.port), ld = id_load(pp.port), a1c = id_alone(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        std::vector<std::string> slogs;
        for (auto& st : pp.stage) {
            CHECK_EQ(st->finish(30), 0);
            slogs.push_back(st->output());
        }
        const std::string llog = pp.lead.output();
        long long cd = 0, ca = 0;
        for (const Drafted& d : a1) { cd += d.drafted; ca += d.accepted; }
        const int r1 = n_differ(arm.card ? ref8 : ref, a1), rb = n_differ(a1, a1b), rl = n_differ(a1, ld), rc = n_differ(a1, a1c);
        const size_t at = slogs.empty() ? std::string::npos : slogs[0].rfind("the leader stopped after");
        fprintf(stderr, "    looped chain, 5 lanes%s, shared rings, FORCE_AL %s: a1 vs one process %d, a1b vs a1 %d, load vs a1 %d, a1c vs a1 "
                "%d (of %zu); a1 %lld drafted, %lld accepted; stage 1: %s\n", arm.card ? " (8 layers 0:1+7:8 / 1:3+5:6 / 3:5+6:7, BG 2 + segments)" : "", f ? "ON" : "unset", r1, rb,
                rl, rc, a1.size(), cd, ca,
                at == std::string::npos ? "(no line)" : slogs[0].substr(at, slogs[0].find('\n', at) - at).c_str());
        for (const std::string& sl : slogs) CHECK(sl.find("shared ring file(s) unlinked") != std::string::npos);
        if (!f) {
            CHECK_EQ(r1, 0);
            CHECK_EQ(rb, 0);
            CHECK_EQ(rl, 0);
            CHECK_EQ(rc, 0);
            CHECK(cd > ca);
            CHECK(ca > 0);
            CHECK(llog.find("RADIANCE_DRAFT_FORCE_AL") == std::string::npos);
            if (arm.card) {   /* some steps of a stage ran in segments */
                long long segs = 0;
                for (const std::string& sl : slogs) {
                    const size_t q = sl.rfind(" steps in segments)");
                    const size_t b = q == std::string::npos ? q : sl.rfind('(', q);
                    if (b != std::string::npos) segs += std::atoll(sl.c_str() + b + 1);
                }
                CHECK(segs > 0);
            }
            if (r1 + rb + rl + rc) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
        } else {
            CHECK(llog.find("RADIANCE_DRAFT_FORCE_AL=" + table + ": MEASUREMENT ONLY") != std::string::npos);
            CHECK(llog.find("RADIANCE_DRAFT_FORCE_AL (measurement only) at the stop") != std::string::npos);
            CHECK(rb + rc > 0);   /* the same prompts at other step numbers: other forced counts, other text */
        }
    }
}

RAD_TEST_MAIN()
