/* pp_e2e_test.cpp -- the two-node pipeline (tp8 S4) end to end on the CPU: the radiance binary as
 * two processes, a leader and a follower, over localhost TCP, serving a tiny synthetic LLaMA
 * (tests/tiny_model.h, four layers, block fp8 via rad-convert) on the host backend with libref.
 *
 * The claim under test is the pipeline's: a step split over two processes computes the bytes one
 * process computes. libref's arithmetic is row-independent, so any difference is the pipeline's
 * (a crossing that moved the wrong rows, a step the follower replayed differently, a block table
 * it did not see). Compared byte for byte:
 *
 *   - KL recordings (--kld-record: every scored position's log-probabilities and top tokens) of
 *     one process and of the pipeline at the cuts W(0,2), W(1,3), W(2,4), W(0,3) and W(1,4) (the
 *     crossings carry one part where the receiving layer starts a fold-free chain, two -- the
 *     stream and the pending delta -- elsewhere);
 *   - greedy completions over HTTP, one at a time and four at once, one process vs W(0,2);
 *
 * and the failure paths: a follower killed mid-generation (the leader answers the request with an
 * error and exits non-zero within seconds; a new pair then serves the same tokens), a clean stop
 * of the leader (the follower exits 0), nodes whose options differ (both refuse to start, naming
 * the option), a follower with a smaller KV pool (the leader caps its own at it).
 *
 * Every child gets ROCR_VISIBLE_DEVICES=99, so a machine with a card still runs the host backend.
 */
#include "rad_test.h"
#include "tiny_model.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>

#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <thread>
#include <sstream>
#include <algorithm>
#include <array>

using json = nlohmann::json;

namespace {

/* ------------------------------------------------------------------ children */
std::vector<std::string> engine_env(const std::vector<std::string>& more = {}) {
    std::vector<std::string> e = { "ROCR_VISIBLE_DEVICES=99", "RADIANCE_HOST_VRAM_MIB=512",
                                   "OMP_WAIT_POLICY=passive", "OMP_NUM_THREADS=2",
                                   std::string("RADIANCE_HOME=") + RAD_E2E_HOME,
                                   "RADIANCE_PP_CONNECT_MS=60000", "RADIANCE_PP_DEAD_MS=2000" };
    e.insert(e.end(), more.begin(), more.end());
    return e;
}

std::vector<std::string> engine_argv(const std::string& model, const std::vector<std::string>& args) {
    std::vector<std::string> a = { RAD_E2E_SERVER, "--model", model, "--kernels", "libref",
                                   "--debug-accept-reference-kernels" };
    a.insert(a.end(), args.begin(), args.end());
    return a;
}

std::string tail(const std::string& log, int n = 14) {
    size_t at = log.size();
    for (int i = 0; i <= n && at != std::string::npos && at > 0; ++i) at = log.rfind('\n', at - 1);
    return at == std::string::npos || at >= log.size() ? log : log.substr(at + 1);
}

/* A free loopback port (bound and released: another process could take it, which a test then
 * reports as a failed start). */
int free_port() {
    const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    if (bind(fd, (sockaddr*)&a, sizeof a) != 0) { close(fd); return 0; }
    socklen_t l = sizeof a;
    getsockname(fd, (sockaddr*)&a, &l);
    close(fd);
    return ntohs(a.sin_port);
}

/* A child whose output is drained on a thread into `log`; `wait_for` blocks until a line appears
 * or the child exits. */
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
        return cv.wait_for(lk, std::chrono::seconds(timeout_s),
                           [&] { return eof || log.find(tag) != std::string::npos; }) &&
               log.find(tag) != std::string::npos;
    }
    /* The exit status, waiting at most `timeout_s` (then SIGKILL and 124). */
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

/* ------------------------------------------------------------------ the checkpoint */
std::string words(tiny::Rng& r, size_t n) {
    static const char* w[] = { "the", "a", "cat", "dog", "sat", "ran", "on", "under", "mat",
                               "house", "tree", "river", "stone", "light", "dark", "quick",
                               "slow", "red", "blue", "and" };
    std::string s;
    while (s.size() < n) { s += w[r.next() % 20]; s += ' '; }
    s.resize(n);
    return s;
}

struct World {
    tiny::TempDir dir{ "pp_e2e" };
    std::string llama, llama_rad, corpus, log;
    bool ok = false;
    World() {
        if (!dir.ok()) return;
        llama = dir / "llama";
        llama_rad = dir / "llama.rad";
        if (mkdir(llama.c_str(), 0755) != 0) return;
        tiny::Llama s;
        s.layers = 4;   /* two a node at the plan's bring-up cut, any cut between */
        s.ctx = 65536;  /* room for a pool the device bounds (the cap case) */
        if (!tiny::write_llama(llama, s) || !tiny::write_text(dir / "llama.recipe", tiny::kLlamaFp8Recipe))
            return;
        tiny::Rng r(11);
        std::string body;
        for (size_t n : { 170, 230 })
            body += json{ { "prompt", words(r, n) }, { "source", "d" + std::to_string(n) } }.dump() + "\n";
        corpus = dir / "corpus.jsonl";
        if (!tiny::write_text(corpus, body)) return;
        const int st = tiny::run({ RAD_E2E_CONVERT, llama, "-o", llama_rad, "--recipe", dir / "llama.recipe" },
                                 engine_env(), &log);
        if (st != 0) { fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(log).c_str()); return; }
        ok = true;
    }
};
World& world() { static World w; return w; }

/* tp8 loop D36: the same tiny llama with six layers, for a cut whose head holds a boundary AND a band layer -- W(2,5): the
 * leader's head [0, 2) with LEAD_SEG=1's boundary 1, the band layer 2 (RADIANCE_LLAMA_PP_BAND=1), the follower [2, 5) */
struct World6 {
    tiny::TempDir dir{ "pp_e2e6" };
    std::string llama, llama_rad, log;
    bool ok = false;
    World6() {
        if (!dir.ok()) return;
        llama = dir / "llama";
        llama_rad = dir / "llama.rad";
        if (mkdir(llama.c_str(), 0755) != 0) return;
        tiny::Llama s;
        s.layers = 6;
        s.ctx = 65536;
        if (!tiny::write_llama(llama, s) || !tiny::write_text(dir / "llama.recipe", tiny::kLlamaFp8Recipe)) return;
        const int st = tiny::run({ RAD_E2E_CONVERT, llama, "-o", llama_rad, "--recipe", dir / "llama.recipe" },
                                 engine_env(), &log);
        if (st != 0) { fprintf(stderr, "    rad-convert (6 layers) exited %d:\n%s\n", st, tail(log).c_str()); return; }
        ok = true;
    }
};
World6& world6() { static World6 w; return w; }

/* tp8 loop H1 part 2: the four-layer llama with the RADIANCE_LLAMA_TEST_NGRAM tensors (tiny::Llama::test_ngram; the rest byte for byte
 * world()'s), converted with the env set */
struct WorldNg {
    tiny::TempDir dir{ "pp_e2eng" };
    std::string llama, llama_rad, log;
    bool ok = false;
    WorldNg() {
        if (!dir.ok()) return;
        llama = dir / "llama";
        llama_rad = dir / "llama.rad";
        if (mkdir(llama.c_str(), 0755) != 0) return;
        tiny::Llama s;
        s.layers = 4;
        s.ctx = 65536;
        s.test_ngram = true;
        if (!tiny::write_llama(llama, s) || !tiny::write_text(dir / "llama.recipe", tiny::kLlamaFp8Recipe)) return;
        const int st = tiny::run({ RAD_E2E_CONVERT, llama, "-o", llama_rad, "--recipe", dir / "llama.recipe" },
                                 engine_env({ "RADIANCE_LLAMA_TEST_NGRAM=0" }), &log);
        if (st != 0) { fprintf(stderr, "    rad-convert (test ngram) exited %d:\n%s\n", st, tail(log).c_str()); return; }
        ok = true;
    }
};
WorldNg& worldng() { static WorldNg w; return w; }

/* tp8 loop D38a: the four-layer llama with a DSpark block drafter merged (rad-convert --draft-model), its one tap at layer
 * 3 -- inside the leader's tail [t, 4) at every cut t <= 3 -- and a block of 3 (the depth it serves): the host fixture for
 * a DRAFTED decode lane (D38's issue-ahead of drafted lanes needs one to prove its tokens). */
struct WorldDs {
    tiny::TempDir dir{ "pp_e2eds" };
    std::string llama, draft, llama_rad, log;
    bool ok = false;
    WorldDs() {
        if (!dir.ok()) return;
        llama = dir / "llama";
        draft = dir / "dspark";
        llama_rad = dir / "llama.rad";
        if (mkdir(llama.c_str(), 0755) != 0 || mkdir(draft.c_str(), 0755) != 0) return;
        tiny::Llama s;
        s.layers = 4;
        s.ctx = 65536;
        s.branch = 0.1f;   /* near-bigram: the drafter's anchor row can match it (tiny::DsparkDraft) */
        tiny::DsparkDraft d;
        if (!tiny::write_llama(llama, s) || !tiny::write_dspark(draft, d) ||
            !tiny::write_text(dir / "llama.recipe", tiny::kLlamaDsparkRecipe))
            return;
        const int st = tiny::run({ RAD_E2E_CONVERT, llama, "-o", llama_rad, "--recipe", dir / "llama.recipe", "--draft-model",
                                   draft, "--max-spec", "3" },
                                 engine_env(), &log);
        if (st != 0) { fprintf(stderr, "    rad-convert (DSpark) exited %d:\n%s\n", st, tail(log).c_str()); return; }
        ok = true;
    }
};
WorldDs& worldds() { static WorldDs w; return w; }

/* The common shape of every run here: two sequences, 64-token steps (so a document prefills in
 * several chunks, with decode rows beside them), the cache small enough to matter. */
std::vector<std::string> shape() {
    return { "--max-num-seqs", "2", "--max-num-batched-tokens", "64", "--max-model-len", "1024",
             "--prefill-interleave", "0" };
}

std::vector<std::string> pp_args(int rank, int port, const std::string& cut) {
    return { "--pp-nodes", "2", "--pp-rank", std::to_string(rank), "--pp-peer",
             "127.0.0.1:" + std::to_string(port), "--pp-cut", cut };
}

std::vector<std::string> cat(std::vector<std::string> a, const std::vector<std::string>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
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

/* A KL recording of the corpus by one process. */
std::string record_single(const std::string& out, const std::vector<std::string>& extra = {}) {
    World& w = world();
    std::string log;
    const int st = tiny::run(engine_argv(w.llama_rad, cat(cat({ "--kld-record", out, "--kld-corpus", w.corpus }, shape()),
                                                         extra)),
                             engine_env(), &log, 240);
    if (st != 0) { fprintf(stderr, "    single run exited %d:\n%s\n", st, tail(log).c_str()); return ""; }
    return out;
}

/* The same by a pipeline cut at `cut`: the follower first (it listens), then the leader. */
struct PipeRun { int leader = -1, follower = -1; std::string llog, flog; };
PipeRun record_pipeline(const std::string& out, const std::string& cut,
                        const std::vector<std::string>& fenv = {}, const std::vector<std::string>& fextra = {},
                        const std::vector<std::string>& lextra = {}, const std::vector<std::string>& lenv = {}) {
    World& w = world();
    const int port = free_port();
    PipeRun pr;
    Proc fol;
    const std::vector<std::string> kl = { "--kld-record", out + ".follower", "--kld-corpus", w.corpus };
    if (!fol.start(engine_argv(w.llama_rad, cat(cat(cat(kl, shape()), pp_args(1, port, cut)), fextra)),
                   engine_env(fenv)))
        return pr;
    fol.wait_for("waiting on", 60);
    pr.leader = tiny::run(engine_argv(w.llama_rad, cat(cat(cat({ "--kld-record", out, "--kld-corpus", w.corpus }, shape()),
                                                           pp_args(0, port, cut)), lextra)),
                          engine_env(lenv), &pr.llog, 240);
    pr.follower = fol.finish(60);
    pr.flog = fol.output();
    return pr;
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
                                "Content-Type: application/json\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" + body;
        for (size_t off = 0; off < req.size();) {
            const ssize_t n = ::send(fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
            if (n <= 0) return false;
            off += (size_t)n;
        }
        return true;
    }
    int read(std::string* body) {
        std::string raw;
        char buf[16384];
        for (;;) {
            const ssize_t n = ::recv(fd, buf, sizeof buf, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            raw.append(buf, (size_t)n);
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
    const json b = { { "prompt", prompt }, { "n_predict", n }, { "temperature", 0.0 }, { "ignore_eos", true },
                     { "return_tokens", true } };
    Call c;
    std::string out;
    const int st = c.send(port, "/completion", b.dump()) ? c.read(&out) : -1;
    if (status) *status = st;
    const json j = json::parse(out, nullptr, false);
    if (!j.is_object() || !j.contains("tokens")) return {};
    return j["tokens"].get<std::vector<int32_t>>();
}

/* GET `path` (tp8 S6: /metrics) */
std::string get(int port, const std::string& path) {
    const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return "";
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    std::string raw;
    if (connect(fd, (sockaddr*)&a, sizeof a) == 0) {
        const std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        if (::send(fd, req.data(), req.size(), MSG_NOSIGNAL) == (ssize_t)req.size()) {
            char buf[16384];
            for (;;) {
                const ssize_t n = ::recv(fd, buf, sizeof buf, 0);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) break;
                raw.append(buf, (size_t)n);
            }
        }
    }
    close(fd);
    const size_t h = raw.find("\r\n\r\n");
    return h == std::string::npos ? "" : raw.substr(h + 4);
}
/* A Prometheus counter's value in a /metrics body (the first sample of the name), -1 when absent. */
double metric(const std::string& body, const std::string& name) {
    size_t at = 0;
    while ((at = body.find(name, at)) != std::string::npos) {
        if (at == 0 || body[at - 1] == '\n') {
            const size_t sp = body.find(' ', at);
            if (sp != std::string::npos) return std::atof(body.c_str() + sp + 1);
        }
        at += name.size();
    }
    return -1;
}

std::vector<int32_t> prompt_ids(uint64_t seed, size_t n) {
    tiny::Rng r(seed);
    return tiny::byte_ids(words(r, n));
}

/* A server: one process, or a pipeline's leader with its follower. */
struct Serving {
    Proc fol, lead;
    int port = 0, pp_port = 0;
    std::string model;   /* tp8 loop D36: another model file (empty: world()'s four-layer llama) */
    std::vector<std::string> lenv_more, fenv_more;   /* tp8 loop item 7: one node's own env beside `env` */
    bool start(const std::string& cut, const std::vector<std::string>& extra = {},
               const std::vector<std::string>& env = {}) {
        World& w = world();
        const std::string& mp = model.empty() ? w.llama_rad : model;
        std::vector<std::string> a = cat({ "--host", "127.0.0.1", "--port", "0", "--http-threads", "8" }, shape());
        a = cat(a, extra);
        if (!cut.empty()) {
            pp_port = free_port();
            if (!fol.start(engine_argv(mp, cat(a, pp_args(1, pp_port, cut))), engine_env(cat(env, fenv_more)))) return false;
            if (!fol.wait_for("waiting on", 60)) return false;
            a = cat(a, pp_args(0, pp_port, cut));
        }
        if (!lead.start(engine_argv(mp, a), engine_env(cat(env, lenv_more)))) return false;
        static const std::string kTag = "listening on http://127.0.0.1:";
        if (!lead.wait_for(kTag, 120)) {
            fprintf(stderr, "    the leader did not start:\n%s\n    follower:\n%s\n", tail(lead.output()).c_str(),
                    tail(fol.output()).c_str());
            return false;
        }
        const std::string out = lead.output();
        port = std::atoi(out.c_str() + out.find(kTag) + kTag.size());
        return port > 0;
    }
};

/* tp8 loop D38a: /completion's greedy tokens with its draft counts (timings.draft_n / draft_n_accepted; 0 when none) */
struct Drafted { std::vector<int32_t> tok; long long drafted = 0, accepted = 0; };
Drafted complete_drafted(int port, const std::vector<int32_t>& prompt, int n) {
    const json b = { { "prompt", prompt }, { "n_predict", n }, { "temperature", 0.0 }, { "ignore_eos", true },
                     { "return_tokens", true } };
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
/* Six prompts: two alone (one repetitive, which a drafter can follow), then four at once. */
std::vector<Drafted> drafted_set(int port) {
    std::vector<Drafted> out;
    std::vector<int32_t> rep;
    for (int k = 0; k < 6; ++k) for (int32_t t : prompt_ids(21, 24)) rep.push_back(t);
    out.push_back(complete_drafted(port, rep, 32));
    out.push_back(complete_drafted(port, prompt_ids(22, 90), 28));
    std::vector<std::future<Drafted>> f;
    for (uint64_t s : { 23, 24, 25, 26 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete_drafted(port, prompt_ids(s, 40 + 9 * s), 24); }));
    for (auto& x : f) out.push_back(x.get());
    return out;
}

/* Five prompts: three alone, then four at once. */
std::vector<std::vector<int32_t>> greedy_set(int port) {
    std::vector<std::vector<int32_t>> out;
    for (uint64_t s : { 3, 4, 5 }) out.push_back(complete(port, prompt_ids(s, 60 + 17 * s), 24));
    std::vector<std::future<std::vector<int32_t>>> f;
    for (uint64_t s : { 6, 7, 8, 9 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 40 + 9 * s), 20); }));
    for (auto& x : f) out.push_back(x.get());
    return out;
}

/* ================================================================== the cases */
TEST(a_pipeline_records_what_one_process_records_at_every_cut) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_rec");
    const std::string ref = record_single(d / "single");
    REQUIRE(!ref.empty());
    for (const char* cut : { "0,2", "1,3", "2,4", "0,3", "1,4" }) {
        const std::string out = d / (std::string("pp-") + cut);
        const PipeRun pr = record_pipeline(out, cut);
        if (pr.leader != 0 || pr.follower != 0)
            fprintf(stderr, "    W(%s): leader %d, follower %d\n    leader:\n%s\n    follower:\n%s\n", cut, pr.leader,
                    pr.follower, tail(pr.llog).c_str(), tail(pr.flog).c_str());
        CHECK_EQ(pr.leader, 0);
        CHECK_EQ(pr.follower, 0);
        std::string why;
        const bool same = pr.leader == 0 && same_recording(ref, out, &why);
        if (!same) fprintf(stderr, "    W(%s): %s\n", cut, why.c_str());
        CHECK(same);
        /* The follower ran passes, and stopped because the leader did. */
        CHECK(pr.flog.find("follower: 1 steps run") != std::string::npos);
        CHECK(pr.flog.find("the leader stopped") != std::string::npos);
        CHECK(pr.llog.find("rendezvous 1 passed") != std::string::npos);
    }
}

TEST(a_pipeline_serves_the_greedy_tokens_one_process_serves) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> ref, got;
    {
        Serving one;
        REQUIRE(one.start(""));
        ref = greedy_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    {
        Serving pp;
        REQUIRE(pp.start("0,2"));
        got = greedy_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        /* A clean stop of the leader stops the follower cleanly. */
        CHECK_EQ(pp.fol.finish(30), 0);
        CHECK(pp.fol.output().find("the leader stopped") != std::string::npos);
    }
    REQUIRE_EQ(ref.size(), got.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(!ref[i].empty());
        if (ref[i] != got[i]) fprintf(stderr, "    prompt %zu: the pipeline's tokens differ\n", i);
        CHECK(ref[i] == got[i]);
    }
}

/* tp8 loop D38a: the DSpark fixture on one process -- a drafted run (--num-speculative-tokens 3, the block it serves)
 * returns the plain greedy tokens and drafts (some accepted, some not: the check means something). */
TEST(d38a_a_dspark_drafted_process_serves_the_plain_greedy_tokens) {
    REQUIRE(worldds().ok);
    std::vector<Drafted> plain, spec;
    for (int k = 0; k < 2; ++k) {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", { "--num-speculative-tokens", k ? "3" : "0" }));
        (k ? spec : plain) = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    REQUIRE_EQ(plain.size(), spec.size());
    long long drafted = 0, accepted = 0;
    for (size_t i = 0; i < plain.size(); ++i) {
        CHECK(!plain[i].tok.empty());
        if (plain[i].tok != spec[i].tok) fprintf(stderr, "    prompt %zu: the drafted run's tokens differ\n", i);
        CHECK(plain[i].tok == spec[i].tok);
        CHECK_EQ(plain[i].drafted, 0);
        drafted += spec[i].drafted;
        accepted += spec[i].accepted;
    }
    fprintf(stderr, "    one process, DSpark block 3: %lld drafted, %lld accepted over %zu prompts\n", drafted, accepted,
            spec.size());
    CHECK(drafted > accepted);
    CHECK(accepted > 0);
}

TEST(a_killed_follower_fails_the_leaders_requests_and_a_new_pair_serves_again) {
    REQUIRE(world().ok);
    const std::vector<int32_t> p = prompt_ids(21, 50);
    std::vector<int32_t> before;
    {
        Serving pp;
        REQUIRE(pp.start("0,2"));
        before = complete(pp.port, p, 16);
        REQUIRE(!before.empty());
        /* A long request in flight, then the follower dies under it. */
        int st = 0;
        auto long_req = std::async(std::launch::async, [&] { return complete(pp.port, p, 4000, &st); });
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        kill(pp.fol.child.pid, SIGKILL);
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<int32_t> cut = long_req.get();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "    the request ended %.2f s after the kill with status %d and %zu tokens\n", s, st,
                cut.size());
        CHECK(st != 200 || cut.size() < 4000);
        CHECK(s < 10.0);
        const int ls = pp.lead.finish(30);
        fprintf(stderr, "    the leader exited %d\n", ls);
        CHECK(ls != 0 && ls != 124);
        CHECK(pp.lead.output().find("link to the follower is down") != std::string::npos ||
              pp.lead.output().find("node link: down") != std::string::npos);
    }
    {
        Serving again;
        REQUIRE(again.start("0,2"));
        CHECK(complete(again.port, p, 16) == before);
        kill(again.lead.child.pid, SIGTERM);
        CHECK_EQ(again.lead.finish(60), 0);
        CHECK_EQ(again.fol.finish(30), 0);
    }
}

TEST(nodes_whose_options_differ_both_refuse_to_start) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_diff");
    const PipeRun pr = record_pipeline(d / "rec", "0,2", {}, { "--max-num-seqs", "3" });
    CHECK(pr.leader != 0);
    CHECK(pr.follower != 0);
    const bool named = pr.llog.find("option --max-num-seqs") != std::string::npos &&
                       pr.flog.find("option --max-num-seqs") != std::string::npos;
    if (!named) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(pr.llog).c_str(), tail(pr.flog).c_str());
    CHECK(named);
    /* A follower given another cut. */
    const PipeRun pc = record_pipeline(d / "rec2", "0,2", {}, { "--pp-cut", "0,3" });
    CHECK(pc.leader != 0 && pc.follower != 0);
    CHECK(pc.llog.find("cut: this node '0,2', the peer '0,3'") != std::string::npos);
    /* tp8 loop D20 (loop FINDINGS F57): the leader's own drafter knobs -- D18's short block (plugin env + --draft-short-from)
     * and D19's tiers -- are each node's own: a pair with them on the leader only starts and serves (here no drafter: the
     * tiny model's engine warns and keeps its block) */
    const PipeRun po = record_pipeline(d / "rec3", "0,2", {}, {}, { "--draft-short-from", "12" },
                                       { "RADIANCE_DS41_DSPARK_SHORT=1", "RADIANCE_DRAFT_SHORT_TIERS=12:1,6:3" });
    const bool started = po.leader == 0 && po.follower == 0 && po.llog.find("the nodes differ") == std::string::npos;
    if (!started) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(po.llog).c_str(), tail(po.flog).c_str());
    CHECK(started);
}

/* --node-link verbs on a host without an RDMA device (or without libibverbs): both nodes refuse at the second rendezvous's
 * end, naming why, instead of serving over another link. */
TEST(the_verbs_link_without_a_device_is_refused_by_name) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_verbs");
    const PipeRun pr = record_pipeline(d / "rec", "0,2", {}, { "--node-link", "verbs" }, { "--node-link", "verbs" });
    CHECK(pr.leader != 0);
    CHECK(pr.follower != 0);
    const bool named = pr.llog.find("--node-link verbs: ") != std::string::npos &&
                       (pr.llog.find("libibverbs") != std::string::npos || pr.llog.find("no RDMA device") != std::string::npos);
    if (!named) fprintf(stderr, "    leader:\n%s\n", tail(pr.llog).c_str());
    CHECK(named);
}

TEST(a_follower_with_a_smaller_cache_caps_the_leaders_and_the_recording_holds) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_cap");
    /* 2 x 64k tokens of pool want 128 MiB at 1 KiB a token: the leader's 512 MiB device holds it,
     * the follower's 120 MiB does not. */
    const std::vector<std::string> big = { "--max-model-len", "65536" };
    const std::string ref = record_single(d / "single", big);
    REQUIRE(!ref.empty());
    const PipeRun pr = record_pipeline(d / "pp", "0,2", { "RADIANCE_HOST_VRAM_MIB=120" }, big, big);
    CHECK_EQ(pr.leader, 0);
    CHECK_EQ(pr.follower, 0);
    /* Review F1: both cap before the carve, at the follower's count, and rendezvous 2 found every
     * group's block count equal (it refuses otherwise). */
    const bool capped = pr.llog.find("KV capped on both nodes before the carve") != std::string::npos &&
                        pr.flog.find("KV capped on both nodes before the carve") != std::string::npos;
    if (!capped) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(pr.llog, 30).c_str(), tail(pr.flog, 30).c_str());
    CHECK(capped);
    const std::string tag = "KV capped on both nodes before the carve at ";
    const size_t at_l = pr.llog.find(tag), at_f = pr.flog.find(tag);
    if (at_l != std::string::npos && at_f != std::string::npos) {
        const long long nl = std::atoll(pr.llog.c_str() + at_l + tag.size());
        const long long nf = std::atoll(pr.flog.c_str() + at_f + tag.size());
        fprintf(stderr, "    both nodes capped at %lld / %lld tokens\n", nl, nf);
        CHECK_EQ(nl, nf);
        CHECK(pr.llog.find("pages " + std::to_string(nl) + ",") == std::string::npos);   /* the leader paged more */
    }
    std::string why;
    CHECK(same_recording(ref, d / "pp", &why));
}

/* Review F2 / F3: a switch POSTed to the leader reaches the follower when it acts on the follower's
 * passes (aql_acq), stays the leader's when it is the scheduler's (sched_row_cap), and a value neither
 * node takes is refused naming both -- the leader asked the follower -- while the pair serves on with
 * the tokens one process serves. GET reports the follower's values ("peer"). */
TEST(a_switch_request_reaches_the_follower_and_the_pair_serves_on) {
    REQUIRE(world().ok);
    const std::vector<int32_t> p = prompt_ids(31, 50);
    std::vector<int32_t> ref;
    {
        Serving one;
        REQUIRE(one.start(""));
        ref = complete(one.port, p, 16);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    Serving pp;
    REQUIRE(pp.start("0,2"));
    CHECK(complete(pp.port, p, 16) == ref);
    std::string out;
    Call c;
    int st = c.send(pp.port, "/admin/fn4", json{ { "aql_acq", 1 }, { "sched_row_cap", 48 } }.dump()) ? c.read(&out) : -1;
    CHECK_EQ(st, 200);
    CHECK(complete(pp.port, p, 16) == ref);   /* the step that applies them, and its follower step */
    Call c2;
    st = c2.send(pp.port, "/admin/fn4", json{ { "gg_gemv", 7 } }.dump()) ? c2.read(&out) : -1;
    CHECK_EQ(st, 400);
    const bool both = out.find("the pipeline's other node refuses it too") != std::string::npos;
    if (!both) fprintf(stderr, "    POST gg_gemv 7: %d %s\n", st, out.c_str());
    CHECK(both);
    CHECK(complete(pp.port, p, 16) == ref);
    /* tp8 loop D23: draft_short_blk is the leader's alone; with no short block served (the tiny model drafts nothing) it is
     * refused by name, never asked of the follower, and the pair serves on */
    Call c3;
    st = c3.send(pp.port, "/admin/fn4", json{ { "draft_short_blk", 2 } }.dump()) ? c3.read(&out) : -1;
    CHECK_EQ(st, 400);
    const bool none = out.find("serves no short block") != std::string::npos;
    if (!none) fprintf(stderr, "    POST draft_short_blk 2: %d %s\n", st, out.c_str());
    CHECK(none);
    CHECK(complete(pp.port, p, 16) == ref);
    /* GET: the leader's values and the follower's. */
    Call g;
    bool got = false;
    if (g.send(pp.port, "/admin/fn4", "")) {
        st = g.read(&out);
        const json j = json::parse(out, nullptr, false);
        got = st == 200 && j.is_object() && j.contains("peer") && j["peer"].contains("switches") &&
              j["peer"]["switches"].value("aql_acq", -9) == 1 && !j["peer"]["switches"].contains("sched_row_cap") &&
              j["switches"].value("sched_row_cap", -9) == 48;
        if (!got) fprintf(stderr, "    GET /admin/fn4: %d %s\n", st, out.substr(0, 600).c_str());
    }
    CHECK(got);
    kill(pp.lead.child.pid, SIGTERM);
    CHECK_EQ(pp.lead.finish(60), 0);
    CHECK_EQ(pp.fol.finish(30), 0);
    const std::string flog = pp.fol.output();
    CHECK(flog.find("aql_acq=1") != std::string::npos);
    CHECK(flog.find("sched_row_cap") == std::string::npos);
    CHECK(flog.find("cannot take the leader's switch") == std::string::npos);
}

/* Robustness 5: a stopped follower (docker stop = SIGTERM) tells the leader why before it goes:
 * the leader fails its requests naming the stop, the follower exits 0. */
TEST(a_stopped_follower_tells_the_leader_and_exits_cleanly) {
    REQUIRE(world().ok);
    Serving pp;
    REQUIRE(pp.start("0,2"));
    CHECK(!complete(pp.port, prompt_ids(41, 40), 8).empty());
    kill(pp.fol.child.pid, SIGTERM);
    const int fs = pp.fol.finish(30);
    const int ls = pp.lead.finish(30);
    fprintf(stderr, "    follower exit %d, leader exit %d\n", fs, ls);
    CHECK_EQ(fs, 0);
    CHECK(ls != 0 && ls != 124);
    const bool named = pp.lead.output().find("the follower was stopped") != std::string::npos;
    if (!named) fprintf(stderr, "    leader:\n%s\n", tail(pp.lead.output()).c_str());
    CHECK(named);
}

/* ================================================================== tp8 S5: lanes */
/* The lanes' shape: six sequences (two cards a lane at three lanes), 64-token steps, so a 100-token
 * prompt prefills in two chunks and each chunk is cut into one piece a lane (RADIANCE_PP_SPLIT_MIN=16:
 * pieces of at least 16 rows on the quantum grid). */
std::vector<std::string> lane_shape(int lanes) {
    return { "--max-num-seqs", "6", "--pp-lanes", std::to_string(lanes) };
}
/* RADIANCE_PP_PICK=rr: the prompts sent one at a time go to lane 0, 1, 2, ... in turn, so every lane serves alone too */
const std::vector<std::string> kSplitEnv = { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_PICK=rr" };

/* Seven alone, then eight at once of different lengths: the lanes' steps then carry different
 * sequences beside each other, and the newcomers' chunks are cut over the lanes. */
std::vector<std::vector<int32_t>> lane_set(int port) {
    std::vector<std::vector<int32_t>> out;
    for (uint64_t s : { 3, 4, 5, 11, 12, 13, 14 }) out.push_back(complete(port, prompt_ids(s, 60 + 17 * s), 24));
    std::vector<std::future<std::vector<int32_t>>> f;
    for (uint64_t s : { 6, 7, 8, 9, 15, 16, 17, 18 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 40 + 9 * s), 20 + (int)s); }));
    for (auto& x : f) out.push_back(x.get());
    return out;
}

long long log_count(const std::string& log, const std::string& tag) {
    const size_t at = log.rfind(tag);
    if (at == std::string::npos) return -1;
    return std::atoll(log.c_str() + at + tag.size());
}

/* A sequence's tokens are the same at one lane, two and three, alone (each lane in turn) and beside other requests, as
 * one process gives them: lanes and the pieces of a newcomer's chunk change only which rows share a
 * step (step-composition invariance, on the host backend here; on cards the a1 / under-load identity
 * runs, S5-LANES.md). */
TEST(lanes_serve_the_greedy_tokens_one_process_serves) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "6" }));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    for (int lanes : { 1, 2, 3 }) {
        for (const char* cut : { "0,2", "1,3" }) {
            Serving pp;
            REQUIRE(pp.start(cut, lane_shape(lanes), kSplitEnv));
            const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
            kill(pp.lead.child.pid, SIGTERM);
            CHECK_EQ(pp.lead.finish(60), 0);
            CHECK_EQ(pp.fol.finish(30), 0);
            const std::string llog = pp.lead.output();
            REQUIRE_EQ(ref.size(), got.size());
            int differ = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                CHECK(!ref[i].empty());
                if (ref[i] != got[i]) ++differ;
            }
            const long long lent = log_count(llog, "newcomer split: ");
            const long long both = log_count(llog, "lane steps, ");
            const long long steps = [&] {
                const size_t at = llog.rfind(" lane steps, ");
                if (at == std::string::npos) return -1ll;
                size_t b = llog.rfind(' ', at - 1);
                return std::atoll(llog.c_str() + b + 1);
            }();
            fprintf(stderr, "    %d lane(s) W(%s): %d of %zu prompts differ; lane steps %lld, %lld with another lane in "
                            "flight at their tail; pieces lent %lld\n", lanes, cut, differ, ref.size(), steps, both, lent);
            CHECK_EQ(differ, 0);
            if (lanes > 1) {
                CHECK(llog.find(std::to_string(lanes) + " lanes, each a scheduler") != std::string::npos);
                CHECK(lent > 0);    /* newcomers' chunks were cut over the lanes */
                CHECK(both > 0);    /* and lane steps overlapped */
            } else {
                CHECK(llog.find("lanes, each a scheduler") == std::string::npos);
            }
            if (differ) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
        }
    }
}

/* The KL recordings (every scored position's log-probabilities) at two and three lanes, the
 * documents' chunks cut over the lanes (and not cut: RADIANCE_PP_SPLIT=0), are one process's. */
TEST(lanes_record_what_one_process_records) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_lane_rec");
    const std::string ref = record_single(d / "single", { "--max-num-seqs", "6" });
    REQUIRE(!ref.empty());
    struct Arm { int lanes; const char* cut; bool split; };
    for (const Arm a : { Arm{ 2, "0,2", true }, Arm{ 3, "0,2", true }, Arm{ 2, "1,3", true }, Arm{ 3, "2,4", true },
                         Arm{ 2, "0,2", false } }) {
        const std::string out = d / ("pp-" + std::to_string(a.lanes) + "-" + a.cut + (a.split ? "" : "-nosplit"));
        const std::vector<std::string> env = a.split ? kSplitEnv : std::vector<std::string>{ "RADIANCE_PP_SPLIT=0" };
        const PipeRun pr = record_pipeline(out, a.cut, env, lane_shape(a.lanes), lane_shape(a.lanes), env);
        if (pr.leader != 0 || pr.follower != 0)
            fprintf(stderr, "    %d lanes W(%s): leader %d, follower %d\n    leader:\n%s\n    follower:\n%s\n", a.lanes,
                    a.cut, pr.leader, pr.follower, tail(pr.llog).c_str(), tail(pr.flog).c_str());
        CHECK_EQ(pr.leader, 0);
        CHECK_EQ(pr.follower, 0);
        std::string why;
        const bool same = pr.leader == 0 && same_recording(ref, out, &why);
        const long long pieces = log_count(pr.llog, "newcomer split: ");
        fprintf(stderr, "    %d lanes W(%s) split %s: recording %s; pieces lent %lld\n", a.lanes, a.cut,
                a.split ? "on" : "off", same ? "identical" : why.c_str(), pieces);
        CHECK(same);
        CHECK(pr.llog.find(std::to_string(a.lanes) + " lanes, each a scheduler") != std::string::npos);
        if (a.split) CHECK(pieces > 0);
        else CHECK_EQ(pieces, 0);
    }
}

/* Stage busy stamps (RADIANCE_PP_STAMPS): each node's pass intervals, busy only while it computes (the
 * leader's head up to X1's publish, its tail from X2's arrival; the follower's pass from X1's arrival to
 * X2's publish -- the host backend's stage ops note those moments). */
struct Busy { double leader = 0, follower = 0, both = 0, window_ms = 0; size_t n_l = 0, n_f = 0; };
Busy busy_of(const std::string& prefix) {
    using Iv = std::vector<std::pair<uint64_t, uint64_t>>;
    auto load = [](const std::string& path, std::initializer_list<const char*> kinds) {
        Iv iv;
        std::istringstream in(tiny::read_text(path));
        std::string kind;
        int lane = 0, step = 0;
        unsigned long long b = 0, e = 0;
        while (in >> kind >> lane >> step >> b >> e) {
            bool want = false;
            for (const char* k : kinds) want = want || kind == k;
            if (want && e > b) iv.push_back({ b, e });
        }
        std::sort(iv.begin(), iv.end());
        Iv u;
        for (const auto& x : iv) {
            if (!u.empty() && x.first <= u.back().second) u.back().second = std::max(u.back().second, x.second);
            else u.push_back(x);
        }
        return u;
    };
    const Iv L = load(prefix + ".leader", { "head", "tail" }), F = load(prefix + ".follower", { "mid" });
    Busy r;
    r.n_l = L.size();
    r.n_f = F.size();
    if (L.empty() || F.empty()) return r;
    const uint64_t w0 = std::min(L.front().first, F.front().first), w1 = std::max(L.back().second, F.back().second);
    const double W = (double)(w1 - w0);
    auto len = [](const Iv& v) { uint64_t t = 0; for (const auto& x : v) t += x.second - x.first; return (double)t; };
    uint64_t both = 0;
    for (size_t i = 0, j = 0; i < L.size() && j < F.size();) {
        const uint64_t lo = std::max(L[i].first, F[j].first), hi = std::min(L[i].second, F[j].second);
        if (hi > lo) both += hi - lo;
        if (L[i].second < F[j].second) ++i; else ++j;
    }
    r.leader = len(L) / W;
    r.follower = len(F) / W;
    r.both = (double)both / W;
    r.window_ms = W / 1e6;
    return r;
}

/* The point of lanes: with one lane the two nodes work in turn (never both at once); with two, both
 * compute at once for much of the run, and the same requests finish sooner. Host backend, the tiny
 * model: the fractions are this machine's, the claim is their order. */
TEST(lanes_keep_both_stages_busy_at_once) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_lane_busy");
    double tps[3] = {};
    Busy got[3];
    for (int lanes : { 1, 2 }) {
        const std::string prefix = d / ("st" + std::to_string(lanes));
        Serving pp;
        /* tp8 loop D41: RADIANCE_PP_HEAD_PHASES=16 -- rank 0 times every 16 whole decode heads by phase (timing only) */
        REQUIRE(pp.start("0,2", lane_shape(lanes), { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_STAMPS=" + prefix,
                                                     "RADIANCE_PP_HEAD_PHASES=16" }));
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::future<std::vector<int32_t>>> f;
        for (uint64_t s = 0; s < 12; ++s)
            f.push_back(std::async(std::launch::async, [&pp, s] { return complete(pp.port, prompt_ids(40 + s, 40 + 7 * s), 48); }));
        size_t tok = 0;
        for (auto& x : f) tok += x.get().size();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        tps[lanes] = (double)tok / sec;
        got[lanes] = busy_of(prefix);
        fprintf(stderr, "    %d lane(s): %zu tokens in %.2f s = %.1f tok/s; window %.0f ms: leader busy %.3f, follower busy "
                        "%.3f, both at once %.3f (%zu / %zu intervals)\n", lanes, tok, sec, tps[lanes], got[lanes].window_ms,
                got[lanes].leader, got[lanes].follower, got[lanes].both, got[lanes].n_l, got[lanes].n_f);
        CHECK(got[lanes].n_l > 0 && got[lanes].n_f > 0);
        /* tp8 loop D37: with lanes every whole head has its 'hiss' stamp -- rank 0's run_step entry after the head's release,
         * its return at or after the entry */
        {
            std::istringstream in(tiny::read_text(prefix + ".leader"));
            std::string kind;
            int lane = 0, step = 0;
            unsigned long long b0 = 0, e0 = 0;
            std::map<int, unsigned long long> rel;
            long long heads = 0, hiss = 0, bad = 0;
            std::vector<std::tuple<int, unsigned long long, unsigned long long>> hs;
            while (in >> kind >> lane >> step >> b0 >> e0) {
                if (kind == "head") { ++heads; rel[step] = b0; }
                if (kind == "hiss") { ++hiss; hs.emplace_back(step, b0, e0); }
            }
            for (const auto& [st, h0, h1] : hs) {
                const auto it = rel.find(st);
                if (h0 == 0 || h1 < h0 || it == rel.end() || h0 < it->second) ++bad;
            }
            fprintf(stderr, "    %d lane(s): %lld head stamps, %lld 'hiss' stamps (tp8 loop D37), %lld out of order\n", lanes, heads, hiss, bad);
            CHECK(heads > 0);
            CHECK_EQ(hiss, lanes > 1 ? heads : 0LL);   /* one lane runs engine.cpp's step loop: no 'hiss' there */
            CHECK_EQ(bad, 0LL);
            /* tp8 loop D41: with lanes, rank 0's head-phase lines (every 16 decode heads); one lane issues no head part */
            const std::string llog = pp.lead.output();
            const char* key = "radiance: rank 0 decode head issue by phase (RADIANCE_PP_HEAD_PHASES, tp8 loop D41): ";
            long long lines = 0, n = -1, played = -1, live = -1;
            for (size_t at = llog.find(key); at != std::string::npos; at = llog.find(key, at + 1)) {
                ++lines;
                (void)std::sscanf(llog.c_str() + at + std::strlen(key), "%lld heads (%lld played, %lld issued live)", &n, &played, &live);
            }
            fprintf(stderr, "    %d lane(s): %lld head-phase lines (tp8 loop D41), the last: %lld heads, %lld played, %lld live\n", lanes,
                    lines, n, played, live);
            /* tp8 loop D41b: each head-phase line has its parts line (phase 0 split, pre-stretch host steps by kind) */
            const char* keyb = "radiance: rank 0 decode head issue, the parts (RADIANCE_PP_HEAD_PHASES, tp8 loop D41b): stager begin_pass ";
            long long lines_b = 0;
            for (size_t at = llog.find(keyb); at != std::string::npos; at = llog.find(keyb, at + 1)) ++lines_b;
            CHECK_EQ(lines_b, lines);
            if (lines_b > 0) {
                const size_t at = llog.rfind(keyb);
                fprintf(stderr, "      %s\n", llog.substr(at, llog.find('\n', at) - at).c_str());
            }
            if (lanes > 1) {
                CHECK(lines > 0);
                CHECK_EQ(n, 16LL);
                CHECK(played >= 0 && live >= 0 && played + live == 16);   /* the host backend records no tapes: every head live */
                if (lines > 0) {
                    const size_t at = llog.rfind(key);
                    fprintf(stderr, "      %s\n", llog.substr(at, llog.find('\n', at) - at).c_str());
                }
            } else {
                CHECK_EQ(lines, 0LL);
            }
        }
    }
    CHECK(got[1].both < 0.02);          /* one lane: the nodes take turns */
    CHECK(got[2].both > 0.25);          /* two: both busy at once */
    CHECK(got[2].both > got[1].both + 0.2);
    CHECK(tps[2] > tps[1]);
}

}  /* namespace */

/* ------------------------------------------------------------------ tp8 S6 */
/* A wrap-around cut whose X1 carries a KV layer's entries: the follower stores them into its copy of the leader's
 * layer h - 1 cache with the same kv_store at the same slots (RADIANCE_LLAMA_PP_KVCOPY, the host stand-in for
 * deepseek41's copied sources), and the core's KV-copy check (RADIANCE_PP_KV_CHECK=1: every trunk step) finds the copy
 * byte-equal to the owner's every time; the answers stay one process's. */
TEST(a_wrap_around_cut_keeps_its_kv_copy_byte_equal_to_the_owners) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_kvc");
    const std::string ref = record_single(d / "single");
    REQUIRE(!ref.empty());
    for (const char* cut : { "1,3", "2,4", "1,4" }) {
        std::vector<std::string> env = { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" };
        if (const char* dd = std::getenv("PP_E2E_KVDUMP")) env.push_back(std::string("RADIANCE_PP_KV_CHECK_DUMP=") + dd);
        const std::string out = d / (std::string("kvc-") + cut);
        const PipeRun pr = record_pipeline(out, cut, env, {}, {}, env);
        if (pr.leader != 0 || pr.follower != 0)
            fprintf(stderr, "    W(%s): leader %d, follower %d\n    leader:\n%s\n    follower:\n%s\n", cut, pr.leader,
                    pr.follower, tail(pr.llog).c_str(), tail(pr.flog).c_str());
        CHECK_EQ(pr.leader, 0);
        CHECK_EQ(pr.follower, 0);
        std::string why;
        const bool same = pr.leader == 0 && same_recording(ref, out, &why);
        if (!same) fprintf(stderr, "    W(%s): %s\n", cut, why.c_str());
        CHECK(same);
        size_t eq = 0, at = 0;
        while ((at = pr.flog.find("on both nodes (", at)) != std::string::npos) { ++eq; ++at; }
        fprintf(stderr, "    W(%s): %zu KV-copy checks equal on both nodes\n", cut, eq);
        CHECK(eq >= 4);
        const size_t bad = pr.flog.find("NOT the owner's bytes");
        if (bad != std::string::npos) {
            const size_t a0 = pr.flog.rfind('\n', bad);
            fprintf(stderr, "    W(%s): %s\n", cut, pr.flog.substr(a0 + 1, pr.flog.find('\n', bad) - a0 - 1).c_str());
        }
        CHECK(bad == std::string::npos);
        CHECK(pr.llog.find("RADIANCE_PP_KV_CHECK=1: the copied KV layers (kv_attn layer") != std::string::npos);
    }
}

/* The check's own test: the follower leaves its copy store out at one pass; the next check says so. */
TEST(a_left_out_copy_store_is_caught_by_the_kv_check) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_kvbad");
    const std::vector<std::string> env = { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" };
    const PipeRun pr = record_pipeline(d / "bad", "1,3", cat(env, { "RADIANCE_PP_TEST_KVCOPY_SKIP=2" }), {}, {}, env);
    CHECK_EQ(pr.leader, 0);
    const bool caught = pr.flog.find("NOT the owner's bytes") != std::string::npos;
    if (!caught) fprintf(stderr, "    follower:\n%s\n", tail(pr.flog, 30).c_str());
    CHECK(caught);
}

/* tp8 loop D85 (RADIANCE_PP_KV_CHECK_ROLL=K on the leader): each KV-copy check compares one K-th of every copied layer's held
 * blocks, a cursor a layer walking [0, held top), the follower CRCing the range the frame names. Served at the wrap-around
 * cuts W(1,3) / W(2,4) with the copy on, one lane and two (the lanes' drain path), K 3 and 2, a check every trunk step, three
 * prompts of 60-300 tokens decoding 48 each: one process's tokens; every check equal; every range inside [0, top) and each
 * layer's ranges consecutive (the next starts where the last ended, or at 0 after reaching top or when top fell below the
 * cursor); full sweeps 0 .. top of a layer at one top; the follower's lines name the range; the leader says the switch. A
 * follower that leaves its copy store out at one pass (RADIANCE_PP_TEST_KVCOPY_SKIP=2) is still caught. Unset, the frames keep
 * today's form (the cases above). */
TEST(d85_a_rolling_kv_check_compares_every_block_at_a_kth_of_the_cost) {
    REQUIRE(world().ok);
    const std::vector<std::vector<int32_t>> ps = { prompt_ids(851, 60), prompt_ids(852, 300), prompt_ids(853, 140) };
    auto serve = [&](const char* cut, const std::vector<std::string>& extra, const std::vector<std::string>& env,
                     std::string* llog, std::string* flog) {
        std::vector<std::vector<int32_t>> out;
        Serving sv;
        if (!sv.start(cut, extra, env)) return out;
        for (const auto& p : ps) out.push_back(complete(sv.port, p, 48));
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        if (*cut) CHECK_EQ(sv.fol.finish(30), 0);
        if (llog) *llog = sv.lead.output();
        if (flog) *flog = sv.fol.output();
        return out;
    };
    const std::vector<std::string> six = { "--max-num-seqs", "6" };
    const auto ref = serve("", six, {}, nullptr, nullptr);
    REQUIRE_EQ(ref.size(), ps.size());
    struct Arm { const char* cut; int lanes; int k; };
    for (const Arm a : { Arm{ "1,3", 1, 3 }, Arm{ "2,4", 1, 2 }, Arm{ "1,3", 2, 3 } }) {
        const std::string roll = std::string("RADIANCE_PP_KV_CHECK_ROLL=") + std::to_string(a.k);
        std::vector<std::string> env = { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1", roll };
        if (a.lanes > 1) env = cat(kSplitEnv, env);
        std::string llog, flog;
        const auto got = serve(a.cut, a.lanes > 1 ? lane_shape(a.lanes) : six, env, &llog, &flog);
        /* the follower's lines: "... layer L, blocks [a, b) of t (RADIANCE_PP_KV_CHECK_ROLL) (...): CRC-32C ... on both nodes" */
        std::map<int, std::vector<std::array<long long, 3>>> by_layer;
        long long eq = 0, bad_range = 0, not_next = 0, sweeps = 0;
        std::istringstream in(flog);
        for (std::string line; std::getline(in, line);) {
            const size_t at = line.find(" layer ");
            if (line.find("KV-copy check after trunk step") == std::string::npos || at == std::string::npos ||
                line.find(", blocks [") == std::string::npos || line.find("on both nodes (") == std::string::npos)
                continue;
            ++eq;
            int layer = -1;
            long long b0 = -1, b1 = -1, top = -1;
            if (std::sscanf(line.c_str() + at, " layer %d, blocks [%lld, %lld) of %lld", &layer, &b0, &b1, &top) != 4) continue;
            if (b0 < 0 || b1 < b0 || b1 > top || (top > 0 && b0 >= top)) ++bad_range;
            by_layer[layer].push_back({ b0, b1, top });
        }
        for (const auto& kv : by_layer) {
            const auto& r = kv.second;
            long long from = -1;   /* index of the current sweep's first range (first 0), or -1 */
            for (size_t i = 0; i < r.size(); ++i) {
                if (i > 0) {
                    const auto& p = r[i - 1];
                    const long long expect = p[1] >= p[2] || p[1] >= r[i][2] ? 0 : p[1];
                    if (r[i][0] != expect) ++not_next;
                }
                if (r[i][0] == 0) from = (long long)i;
                if (from >= 0 && r[i][1] == r[i][2] && r[i][2] > 0) {
                    bool one_top = true;
                    for (size_t j = (size_t)from; j <= i; ++j) one_top = one_top && r[j][2] == r[i][2];
                    if (one_top && (long long)i > from) ++sweeps;   /* a sweep of more than one range: each a part of the pool */
                    from = -1;
                }
            }
        }
        fprintf(stderr, "    W(%s) %d lane(s), ROLL %d: tokens %s; checks equal %lld over %zu layer(s), ranges outside [0, top) %lld, "
                        "not consecutive %lld, full sweeps at one top %lld\n", a.cut, a.lanes, a.k, got == ref ? "identical" : "DIFFERENT",
                eq, by_layer.size(), bad_range, not_next, sweeps);
        CHECK(got == ref);
        CHECK(eq >= 20);
        CHECK(!by_layer.empty());
        CHECK_EQ(bad_range, 0);
        CHECK_EQ(not_next, 0);
        CHECK(sweeps >= 2);
        CHECK(flog.find("NOT the owner's bytes") == std::string::npos);
        CHECK(llog.find(roll + " (tp8 loop D85)") != std::string::npos);
        CHECK(flog.find("(RADIANCE_PP_KV_CHECK_ROLL)") != std::string::npos);
    }
    /* the check's own test under the switch */
    tiny::TempDir d("pp_d85");
    const std::vector<std::string> env = { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" };
    const PipeRun pr = record_pipeline(d / "bad", "1,3", cat(env, { "RADIANCE_PP_TEST_KVCOPY_SKIP=2" }), {}, {},
                                       cat(env, { "RADIANCE_PP_KV_CHECK_ROLL=3" }));
    CHECK_EQ(pr.leader, 0);
    const bool caught = pr.flog.find("NOT the owner's bytes") != std::string::npos;
    if (!caught) fprintf(stderr, "    follower:\n%s\n", tail(pr.flog, 30).c_str());
    CHECK(caught);
    CHECK(pr.flog.find("(RADIANCE_PP_KV_CHECK_ROLL)") != std::string::npos);
}

/* tp8 loop D85b (RADIANCE_PP_KV_CHECK_ROLL_PACE=1 beside ROLL=K on the leader): each rolling check also takes the blocks the
 * layer's held top grew by since its last check, so a sweep of [0, top) ends within K checks however fast the pool grows (lq287:
 * D85's cursor made 0 full sweeps in 348 checks -- the pool grew faster than top / 16 a check and the kit's prefix resets
 * restarted it). Served at W(1,3) one lane and W(2,4) two lanes with the copy on, K 8, a check every trunk step, the three D85
 * prompts (a 300-token prompt lands mid-sweep: the top jumps): one process's tokens, every check equal, ranges consecutive;
 * every check's count = the leader's rule read back from the follower's lines -- PACE: min(ceil(top / K) + growth since the
 * layer's last check, top - first), D85 (the control, same K): min(ceil(top / K), top - first); under PACE no sweep spans more
 * than K checks; the control must differ from PACE's rule somewhere (a check where the pool grew). */
TEST(d85b_a_paced_rolling_kv_check_ends_a_sweep_within_k_checks_while_the_pool_grows) {
    REQUIRE(world().ok);
    const std::vector<std::vector<int32_t>> ps = { prompt_ids(851, 60), prompt_ids(852, 300), prompt_ids(853, 140) };
    auto serve = [&](const char* cut, const std::vector<std::string>& extra, const std::vector<std::string>& env,
                     std::string* llog, std::string* flog) {
        std::vector<std::vector<int32_t>> out;
        Serving sv;
        if (!sv.start(cut, extra, env)) return out;
        for (const auto& p : ps) out.push_back(complete(sv.port, p, 48));
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        if (*cut) CHECK_EQ(sv.fol.finish(30), 0);
        if (llog) *llog = sv.lead.output();
        if (flog) *flog = sv.fol.output();
        return out;
    };
    const std::vector<std::string> six = { "--max-num-seqs", "6" };
    const auto ref = serve("", six, {}, nullptr, nullptr);
    REQUIRE_EQ(ref.size(), ps.size());
    const int K = 8;
    struct Arm { const char* cut; int lanes; bool pace; };
    long long rule_differs_ctl = 0, ctl_longest = 0;
    for (const Arm a : { Arm{ "1,3", 1, true }, Arm{ "1,3", 1, false }, Arm{ "2,4", 2, true } }) {
        std::vector<std::string> env = { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1", "RADIANCE_PP_KV_CHECK_ROLL=8" };
        if (a.pace) env.push_back("RADIANCE_PP_KV_CHECK_ROLL_PACE=1");
        if (a.lanes > 1) env = cat(kSplitEnv, env);
        std::string llog, flog;
        const auto got = serve(a.cut, a.lanes > 1 ? lane_shape(a.lanes) : six, env, &llog, &flog);
        std::map<int, std::vector<std::array<long long, 3>>> by_layer;
        long long eq = 0;
        std::istringstream in(flog);
        for (std::string line; std::getline(in, line);) {
            const size_t at = line.find(" layer ");
            if (line.find("KV-copy check after trunk step") == std::string::npos || at == std::string::npos ||
                line.find(", blocks [") == std::string::npos || line.find("on both nodes (") == std::string::npos)
                continue;
            ++eq;
            int layer = -1;
            long long b0 = -1, b1 = -1, top = -1;
            if (std::sscanf(line.c_str() + at, " layer %d, blocks [%lld, %lld) of %lld", &layer, &b0, &b1, &top) != 4) continue;
            by_layer[layer].push_back({ b0, b1, top });
        }
        long long not_next = 0, rule_bad = 0, grew = 0, sweeps = 0, longest = 0;
        for (const auto& kv : by_layer) {
            const auto& r = kv.second;
            long long from = -1;
            for (size_t i = 0; i < r.size(); ++i) {
                const long long b0 = r[i][0], cnt = r[i][1] - r[i][0], top = r[i][2];
                if (i > 0) {
                    const auto& p = r[i - 1];
                    const long long expect = p[1] >= p[2] || p[1] >= top ? 0 : p[1];
                    if (b0 != expect) ++not_next;
                }
                const long long growth = i > 0 && top > r[i - 1][2] ? top - r[i - 1][2] : 0;
                grew += growth > 0;
                const long long base = (top + K - 1) / K;
                const long long paced = std::min(base + growth, top - b0), plain = std::min(base, top - b0);
                if (cnt != (a.pace ? paced : plain)) ++rule_bad;
                if (!a.pace && paced != plain) ++rule_differs_ctl;
                if (b0 == 0) from = (long long)i;
                if (from >= 0 && r[i][1] == top && top > 0) {
                    ++sweeps;
                    longest = std::max(longest, (long long)i - from + 1);
                    from = -1;
                }
            }
        }
        fprintf(stderr, "    W(%s) %d lane(s), ROLL %d%s: tokens %s; checks equal %lld over %zu layer(s), not consecutive %lld, count != the "
                        "rule %lld, checks after growth %lld, sweeps %lld, the longest %lld checks\n", a.cut, a.lanes, K,
                a.pace ? " + PACE" : " (D85, control)", got == ref ? "identical" : "DIFFERENT", eq, by_layer.size(), not_next,
                rule_bad, grew, sweeps, longest);
        CHECK(got == ref);
        CHECK(eq >= 20);
        CHECK(!by_layer.empty());
        CHECK_EQ(not_next, 0);
        CHECK_EQ(rule_bad, 0);
        CHECK(grew > 0);
        CHECK(flog.find("NOT the owner's bytes") == std::string::npos);
        if (a.pace) {
            CHECK(sweeps >= 2);
            CHECK(longest <= K);
            CHECK(llog.find("RADIANCE_PP_KV_CHECK_ROLL_PACE=1 (tp8 loop D85b)") != std::string::npos);
        } else {
            CHECK(llog.find("RADIANCE_PP_KV_CHECK_ROLL_PACE=1") == std::string::npos);
            ctl_longest = longest;
        }
    }
    fprintf(stderr, "    control: checks where PACE's rule would have taken more %lld, its longest sweep %lld checks (K %d)\n",
            rule_differs_ctl, ctl_longest, K);
    CHECK(rule_differs_ctl > 0);
    CHECK(ctl_longest > K);   /* the fixture's growth does stretch D85's sweeps past K: the PACE bound above is not vacuous */
}

/* A prefix hit across the cut: the second request reuses the first one's cached blocks (the attention-cached
 * counter moves on the leader), and a wrap-around pipeline answers both with one process's greedy tokens -- the
 * follower's layers read the same block ids, which its own earlier steps wrote. */
TEST(a_prefix_hit_across_the_cut_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<int32_t> base = prompt_ids(31, 300);
    std::vector<int32_t> longer = base;
    const std::vector<int32_t> more = prompt_ids(32, 40);
    longer.insert(longer.end(), more.begin(), more.end());
    std::vector<std::vector<int32_t>> ref, got;
    double hit_ref = -1, hit_pp = -1;
    for (const char* cut : { "", "1,3" }) {
        Serving sv;
        REQUIRE(sv.start(cut));
        std::vector<std::vector<int32_t>>& out = *cut ? got : ref;
        out.push_back(complete(sv.port, base, 16));
        out.push_back(complete(sv.port, longer, 16));
        out.push_back(complete(sv.port, base, 8));
        (*cut ? hit_pp : hit_ref) = metric(get(sv.port, "/metrics"), "radiance:attn_cached_tokens_total");
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        if (*cut) CHECK_EQ(sv.fol.finish(30), 0);
    }
    fprintf(stderr, "    attention-cached prompt tokens: one process %.0f, W(1,3) %.0f\n", hit_ref, hit_pp);
    CHECK(hit_ref > 0);
    CHECK_EQ(hit_pp, hit_ref);
    REQUIRE_EQ(ref.size(), got.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(!ref[i].empty());
        if (ref[i] != got[i]) fprintf(stderr, "    request %zu: the pipeline's tokens differ\n", i);
        CHECK(ref[i] == got[i]);
    }
}

/* ------------------------------------------------------------------ tp8 M56: lanes x a general cut */
namespace {
const std::vector<std::string> kLanes2 = { "--max-num-seqs", "6", "--pp-lanes", "2" };

/* Every prefill entry ([ctx, ctx + q) with q > 1) of a RADIANCE_LOG_STEPS log, in position order: one process's
 * "step N prefill ...  [0] slot=s q=Q ctx=C", a lane leader's "lane L step N ...". One request runs, so every one is
 * its prompt's. */
std::vector<std::pair<int, int>> chunks_of(const std::string& log) {
    std::vector<std::pair<int, int>> v;
    size_t at = 0;
    while ((at = log.find(" q=", at)) != std::string::npos) {
        const int q = std::atoi(log.c_str() + at + 3);
        const size_t c = log.find(" ctx=", at);
        if (c == std::string::npos) break;
        const int ctx = std::atoi(log.c_str() + c + 5);
        if (q > 1) v.emplace_back(ctx, ctx + q);
        at = c;
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}
}  /* namespace */

/* Two lanes at the wrap-around cuts W(1,3) and W(2,4), the KV copy on (the follower's copy of the leader's layer
 * h - 1, written from X1) and checked: the recordings are one process's, every check finds the copy byte-equal, and the
 * documents' chunks went over both lanes. */
TEST(two_lanes_at_a_wrap_around_cut_record_one_process_and_keep_the_kv_copy) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_m56_kvc");
    const std::string ref = record_single(d / "single", { "--max-num-seqs", "6" });
    REQUIRE(!ref.empty());
    for (const char* cut : { "1,3", "2,4" }) {
        const std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        const std::string out = d / (std::string("l2-") + cut);
        const PipeRun pr = record_pipeline(out, cut, env, kLanes2, kLanes2, env);
        if (pr.leader != 0 || pr.follower != 0)
            fprintf(stderr, "    W(%s): leader %d, follower %d\n    leader:\n%s\n    follower:\n%s\n", cut, pr.leader,
                    pr.follower, tail(pr.llog).c_str(), tail(pr.flog).c_str());
        CHECK_EQ(pr.leader, 0);
        CHECK_EQ(pr.follower, 0);
        std::string why;
        const bool same = pr.leader == 0 && same_recording(ref, out, &why);
        size_t eq = 0, at = 0;
        while ((at = pr.flog.find("on both nodes (", at)) != std::string::npos) { ++eq; ++at; }
        const long long pieces = log_count(pr.llog, "newcomer split: ");
        fprintf(stderr, "    2 lanes W(%s): recording %s; %zu KV-copy checks equal; chunks lent %lld\n", cut,
                same ? "identical" : why.c_str(), eq, pieces);
        CHECK(same);
        CHECK(pr.llog.find("2 lanes, each a scheduler") != std::string::npos);
        CHECK(pieces > 0);
        CHECK(eq >= 2);
        CHECK(pr.flog.find("NOT the owner's bytes") == std::string::npos);
    }
}

/* A prefix hit with two lanes: requests alone go to lane 0, 1, 0 in turn (RADIANCE_PP_PICK=rr), so the hits are on
 * blocks another lane's request wrote; the attention-cached counter after them is one process's. Then three at once
 * (which of them hit then depends on when each lane admits: tokens only). Every greedy token is one process's, at W(0,2)
 * and the wrap-around W(1,3) with its KV copy and check. */
TEST(a_prefix_hit_with_two_lanes_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<int32_t> base = prompt_ids(31, 300);
    std::vector<int32_t> longer = base;
    const std::vector<int32_t> more = prompt_ids(32, 40);
    longer.insert(longer.end(), more.begin(), more.end());
    const std::vector<int32_t> other = prompt_ids(33, 200);
    auto run = [&](int port, double* hit_alone) {
        std::vector<std::vector<int32_t>> out;
        out.push_back(complete(port, base, 16));
        out.push_back(complete(port, longer, 16));
        out.push_back(complete(port, base, 8));
        *hit_alone = metric(get(port, "/metrics"), "radiance:attn_cached_tokens_total");
        std::vector<std::future<std::vector<int32_t>>> f;
        for (const std::vector<int32_t>* p : std::vector<const std::vector<int32_t>*>{ &longer, &other, &base })
            f.push_back(std::async(std::launch::async, [port, p] { return complete(port, *p, 12); }));
        for (auto& x : f) out.push_back(x.get());
        return out;
    };
    std::vector<std::vector<int32_t>> ref;
    double hit_ref = -1;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }));
        ref = run(sv.port, &hit_ref);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
    }
    CHECK(hit_ref > 0);
    for (const char* cut : { "0,2", "1,3" }) {
        Serving sv;
        const std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        REQUIRE(sv.start(cut, kLanes2, env));
        double hit = -1;
        const std::vector<std::vector<int32_t>> got = run(sv.port, &hit);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string flog = sv.fol.output();
        int differ = 0;
        REQUIRE_EQ(ref.size(), got.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        fprintf(stderr, "    2 lanes W(%s): attention-cached prompt tokens alone %.0f (one process %.0f); %d of %zu requests "
                        "differ\n", cut, hit, hit_ref, differ, ref.size());
        CHECK_EQ(hit, hit_ref);
        CHECK_EQ(differ, 0);
        CHECK(sv.lead.output().find("2 lanes, each a scheduler") != std::string::npos);
        CHECK(flog.find("NOT the owner's bytes") == std::string::npos);
    }
}

/* A cold multi-chunk prompt at two lanes: one process's greedy tokens AND one process's chunk plan -- every chunk the
 * leader's lanes ran of it is one an idle one-process engine runs (RADIANCE_LOG_STEPS), and the chunks went over both
 * lanes (tp8 S4 hardware: pieces cut inside one process's chunks moved the cold texts). */
TEST(a_cold_prompt_at_two_lanes_is_one_processes_tokens_and_chunk_plan) {
    REQUIRE(world().ok);
    for (size_t n : { 700, 1000 }) {
        const std::vector<int32_t> p = prompt_ids(41 + n, n);
        std::vector<int32_t> ref, got;
        std::vector<std::pair<int, int>> ref_plan, got_plan;
        {
            Serving sv;
            REQUIRE(sv.start("", { "--max-num-seqs", "6" }, { "RADIANCE_LOG_STEPS=1" }));
            ref = complete(sv.port, p, 24);
            kill(sv.lead.child.pid, SIGTERM);
            CHECK_EQ(sv.lead.finish(60), 0);
            ref_plan = chunks_of(sv.lead.output());
        }
        for (const char* cut : { "0,2", "1,3" }) {
            Serving sv;
            REQUIRE(sv.start(cut, kLanes2, cat(kSplitEnv, { "RADIANCE_LOG_STEPS=1" })));
            got = complete(sv.port, p, 24);
            kill(sv.lead.child.pid, SIGTERM);
            CHECK_EQ(sv.lead.finish(60), 0);
            CHECK_EQ(sv.fol.finish(30), 0);
            const std::string llog = sv.lead.output();
            got_plan = chunks_of(llog);
            const long long lent = log_count(llog, "newcomer split: ");
            fprintf(stderr, "    %zu-token prompt, 2 lanes W(%s): %zu chunks (one process %zu), plan %s, tokens %s, chunks "
                            "lent %lld\n", p.size(), cut, got_plan.size(), ref_plan.size(),
                    got_plan == ref_plan ? "identical" : "DIFFERENT", got == ref ? "identical" : "DIFFERENT", lent);
            CHECK(ref_plan.size() >= 4);
            CHECK(got_plan == ref_plan);
            CHECK(!ref.empty());
            CHECK(got == ref);
            CHECK(lent > 0);
            CHECK(llog.find("(lane 0's)") != std::string::npos);   /* a chunk ran in the other lane */
            /* tp8 prefill P0 / M2: the prompt's lanes line and the run's stall line, for the test side's one-run reading */
            const size_t pl = llog.find("lanes: request ");
            const size_t gl = llog.find("lane-step stalls over the run");
            CHECK(pl != std::string::npos);
            CHECK(gl != std::string::npos);
            /* tp8 loop F68: the request's wait at the scheduler before its first plan, stamped (>= 0) */
            if (pl != std::string::npos) {
                const std::string ln = llog.substr(pl, llog.find('\n', pl) - pl);
                const size_t at = ln.find("; at the scheduler ");
                CHECK(at != std::string::npos);
                if (at != std::string::npos) CHECK(ln.compare(at + 19, 1, "-") != 0);
            }
            if (pl != std::string::npos) fprintf(stderr, "    %s\n", llog.substr(pl, llog.find('\n', pl) - pl).c_str());
            if (gl != std::string::npos) fprintf(stderr, "    %s\n", llog.substr(gl, llog.find('\n', gl) - gl).c_str());
        }
    }
}

/* tp8 loop P58 (lever CDP, fn4 pp_cold_bg = core switch 118, RADIANCE_PP_COLD_BG its start value): a LONE cold prompt lends its
 * chunks to the idle BG lanes too. BEST's lane form (--pp-lanes 4 with two BG lanes, SEG_LAYERS segments, READY_FIRST) at W(0,2)
 * and the wrap-around cut W(1,3) with the KV copy checked, and 3 lanes with one BG lane at W(0,2); one start each with the env at 2
 * (both BG lanes), then the switch 0 and 1 (one BG lane) in process (POST /admin/fn4): four multi-chunk prompts in turn -- two cold, a prefix hit on the first
 * one's rows with its own cold rest, a third cold one -- serve one process's greedy tokens AND its chunk plan in every arm; at 1 the
 * leader names the lever and lends chunks to BG lanes ('of them to BG lanes'), the follower runs those steps WHOLE (frame bit
 * 128: its lever line, and no split pass for them), every KV copy byte-equal. */
/* tp8 loop P61 (lever PCI, fn4 sched_pub_inc): with RADIANCE_SCHED_PUB_PROMPT=2 (D55b: a running prompt published at every chunk's
 * commit, BEST's leader env) the chunk publishes go through PrefixCache::insert_inc -- by env at 2 lanes W(0, 2) and in process (POST
 * 0 / 1) at 4 lanes BG 2 W(1, 3) with lever CDP's walk -- and the pair serves one process's tokens and chunk plan: four multi-chunk
 * cold prompts, the third a prefix hit on the first's head with a cold rest; the leader's per-prompt line counts the incremental
 * publishes (> 0 where the switch is on, 0 where off); KV copies byte-equal. */
TEST(p61_incremental_chunk_publishes_serve_one_process_tokens_and_plan) {
    REQUIRE(world().ok);
    const std::vector<int32_t> a = prompt_ids(6101, 700), b = prompt_ids(6102, 1000), d = prompt_ids(6104, 900);
    std::vector<int32_t> c(a.begin(), a.begin() + 520);
    {
        const std::vector<int32_t> rest = prompt_ids(6103, 420);
        c.insert(c.end(), rest.begin(), rest.end());
    }
    const std::vector<const std::vector<int32_t>*> ps = { &a, &b, &c, &d };
    const std::vector<int32_t> tiny = prompt_ids(6109, 2);
    std::vector<std::vector<int32_t>> ref;
    std::vector<std::pair<int, int>> ref_plan;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "6" }, { "RADIANCE_LOG_STEPS=1", "RADIANCE_SCHED_PUB_PROMPT=2" }));
        for (size_t i = 0; i < ps.size(); ++i) {
            if (i == 2 || i == 3) (void)complete(one.port, tiny, 2);
            ref.push_back(complete(one.port, *ps[i], 24));
        }
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
        ref_plan = chunks_of(one.lead.output());
    }
    CHECK(ref_plan.size() >= 12);
    struct Arm { int lanes; const char* cut; int bg; bool env_on; bool post; const char* envv = "1"; };
    /* tp8 loop P63: the third arm sets bit 2 too (the snapshot-key memo) */
    for (const Arm arm : { Arm{ 2, "0,2", 0, true, false }, Arm{ 4, "1,3", 2, false, true }, Arm{ 2, "0,2", 0, true, false, "3" } }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_LOG_STEPS=1", "RADIANCE_SCHED_PUB_PROMPT=2", "RADIANCE_PP_SEG_AHEAD=0",
                                                        "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_READY_FIRST=1",
                                                        "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (arm.bg > 0) {
            env.push_back("RADIANCE_PP_BG_LANE=2");
            env.push_back("RADIANCE_PP_COLD_BG=2");
        }
        if (arm.env_on) env.push_back(std::string("RADIANCE_SCHED_PUB_INC=") + arm.envv);
        Serving sv;
        REQUIRE(sv.start(arm.cut, { "--max-num-seqs", "6", "--pp-lanes", std::to_string(arm.lanes) }, env));
        std::vector<std::vector<int32_t>> got;
        int posts = 0;
        for (size_t i = 0; i < ps.size(); ++i) {
            if (i == 2 || i == 3) {   /* POST arm: the first two prompts at 0 (today), the third at 1, the fourth at 0 again */
                if (arm.post) {
                    Call cl;
                    std::string out;
                    const int st = cl.send(sv.port, "/admin/fn4", json{ { "sched_pub_inc", i == 2 ? 1 : 0 } }.dump()) ? cl.read(&out) : -1;
                    CHECK_EQ(st, 200);
                    if (st == 200) ++posts;
                    else fprintf(stderr, "    POST sched_pub_inc: %d %s\n", st, out.c_str());
                }
                (void)complete(sv.port, tiny, 2);
            }
            got.push_back(complete(sv.port, *ps[i], 24));
        }
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        const std::vector<std::pair<int, int>> plan = chunks_of(llog);
        int differ = 0;
        REQUIRE_EQ(ref.size(), got.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        /* the per-prompt lines: '... N chunk publishes (tp8 loop D55b) took X ms on the host, the longest Y ms; K of them incremental' */
        int lines = 0;
        long long pubs = 0, incs = 0;
        const char* key = " chunk publishes (tp8 loop D55b) took ";
        for (size_t at = llog.find(key); at != std::string::npos; at = llog.find(key, at + 1)) {
            const size_t o = llog.rfind(": ", at);
            if (o != std::string::npos) pubs += std::atoll(llog.c_str() + o + 2);
            const size_t k = llog.find(" of them incremental", at), k0 = llog.rfind("; ", k);
            if (k != std::string::npos && k0 != std::string::npos) incs += std::atoll(llog.c_str() + k0 + 2);
            ++lines;
        }
        fprintf(stderr, "    %d lanes, W(%s), PCI by %s: %d of %zu requests differ, plan %s (%zu chunks, one process %zu); %d prompt line(s): "
                        "%lld chunk publishes, %lld incremental; KV copy %s\n", arm.lanes, arm.cut, arm.env_on ? "env" : "POST", differ,
                ref.size(), plan == ref_plan ? "identical" : "DIFFERENT", plan.size(), ref_plan.size(), lines, pubs, incs,
                flog.find("NOT the owner's bytes") == std::string::npos ? "byte-equal" : "DIFFERS");
        CHECK_EQ(differ, 0);
        CHECK(plan == ref_plan);
        CHECK(lines >= 3);
        CHECK(pubs >= 6);
        if (arm.env_on) {
            CHECK(llog.find("RADIANCE_SCHED_PUB_INC=1 (tp8 loop P61, lever PCI)") != std::string::npos);
            CHECK_EQ(incs, pubs);
            CHECK(llog.find("ms (incremental) before its first token") != std::string::npos);   /* the last chunk's too */
            CHECK(llog.find("ms (whole) before its first token") == std::string::npos);
        } else {
            CHECK_EQ(posts, 2);
            CHECK(incs > 0);     /* the third prompt's */
            CHECK(incs < pubs);  /* the others' at 0 */
            CHECK(llog.find("ms (incremental) before its first token") != std::string::npos);
            CHECK(llog.find("ms (whole) before its first token") != std::string::npos);
        }
        CHECK(flog.find("NOT the owner's bytes") == std::string::npos);
        if (differ || plan != ref_plan)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 30).c_str());
    }
}

TEST(p58_cold_bg_lends_a_lone_cold_prompts_chunks_to_idle_bg_lanes_with_one_process_tokens_and_plan) {
    REQUIRE(world().ok);
    const std::vector<int32_t> a = prompt_ids(5801, 700), b = prompt_ids(5802, 1000), d = prompt_ids(5804, 900);
    std::vector<int32_t> c(a.begin(), a.begin() + 520);
    {
        const std::vector<int32_t> rest = prompt_ids(5803, 420);
        c.insert(c.end(), rest.begin(), rest.end());
    }
    const std::vector<const std::vector<int32_t>*> ps = { &a, &b, &c, &d };
    /* a 2-token request after each POST puts the switch in force (applied at a step's release: the test kit's setsw does the same);
     * the reference sends it too, so the prefix cache holds the same */
    const std::vector<int32_t> tiny = prompt_ids(5809, 2);
    std::vector<std::vector<int32_t>> ref;
    std::vector<std::pair<int, int>> ref_plan;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "6" }, { "RADIANCE_LOG_STEPS=1" }));
        for (size_t i = 0; i < ps.size(); ++i) {
            if (i == 2 || i == 3) (void)complete(one.port, tiny, 2);
            ref.push_back(complete(one.port, *ps[i], 24));
        }
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
        ref_plan = chunks_of(one.lead.output());
    }
    CHECK(ref_plan.size() >= 12);
    struct Arm { int lanes; const char* cut; int bg; };
    for (const Arm arm : { Arm{ 4, "0,2", 2 }, Arm{ 4, "1,3", 2 }, Arm{ 3, "0,2", 1 } }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_LOG_STEPS=1", "RADIANCE_PP_COLD_BG=2", "RADIANCE_PP_SEG_AHEAD=0",
                                                        "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_READY_FIRST=1",
                                                        "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        env.push_back(arm.bg == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        Serving sv;
        REQUIRE(sv.start(arm.cut, { "--max-num-seqs", "6", "--pp-lanes", std::to_string(arm.lanes) }, env));
        std::vector<std::vector<int32_t>> got;
        int posts = 0;
        for (size_t i = 0; i < ps.size(); ++i) {
            if (i == 2 || i == 3) {   /* the third prompt at pp_cold_bg 0 (today's walk), the fourth at 1 again */
                Call cl;
                std::string out;
                const int st = cl.send(sv.port, "/admin/fn4", json{ { "pp_cold_bg", i == 2 ? 0 : 1 } }.dump()) ? cl.read(&out) : -1;
                CHECK_EQ(st, 200);
                if (st == 200) ++posts;
                else fprintf(stderr, "    POST pp_cold_bg: %d %s\n", st, out.c_str());
                (void)complete(sv.port, tiny, 2);
            }
            got.push_back(complete(sv.port, *ps[i], 24));
        }
        {   /* a value out of range is refused by name */
            Call cl;
            std::string out;
            const int st = cl.send(sv.port, "/admin/fn4", json{ { "pp_cold_bg", 9 } }.dump()) ? cl.read(&out) : -1;
            CHECK(st != 200);
            CHECK(out.find("pp_cold_bg takes 0") != std::string::npos);
        }
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        const std::vector<std::pair<int, int>> plan = chunks_of(llog);
        int differ = 0;
        REQUIRE_EQ(ref.size(), got.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        /* the chunks lent to BG lanes, from the prompts' lanes lines */
        long long to_bg = 0;
        int prompts_bg = 0;
        const char* key = " of them to BG lanes: lever CDP";
        for (size_t at = llog.find(key); at != std::string::npos; at = llog.find(key, at + 1)) {
            const size_t o = llog.rfind(" (", at);
            if (o != std::string::npos) to_bg += std::atoll(llog.c_str() + o + 2);
            ++prompts_bg;
        }
        long long whole = 0;
        for (size_t at = flog.find("follower: lever CDP (tp8 loop P58)"); at != std::string::npos;
             at = flog.find("follower: lever CDP (tp8 loop P58)", at + 1))
            ++whole;
        long long fsplit = -1;   /* the follower's split passes: none of a lone cold prompt's (no other work in this case) */
        if (const size_t at = flog.rfind(" passes ran in "); at != std::string::npos)
            if (const size_t b0 = flog.rfind("follower: ", at); b0 != std::string::npos)
                (void)std::sscanf(flog.c_str() + b0, "follower: %lld passes ran in", &fsplit);
        fprintf(stderr, "    %d lanes, BG lanes %d, W(%s): %d of %zu requests differ, plan %s (%zu chunks, one process %zu); %d prompt(s) "
                        "lent %lld chunk(s) to BG lanes; follower lever line %lld, split passes %lld; KV copy %s\n", arm.lanes, arm.bg, arm.cut,
                differ, ref.size(), plan == ref_plan ? "identical" : "DIFFERENT", plan.size(), ref_plan.size(), prompts_bg, to_bg, whole, fsplit,
                flog.find("NOT the owner's bytes") == std::string::npos ? "byte-equal" : "DIFFERS");
        CHECK_EQ(differ, 0);
        CHECK(plan == ref_plan);
        CHECK_EQ(posts, 2);
        CHECK(llog.find("lanes: lever CDP (fn4 pp_cold_bg, tp8 loop P58)") != std::string::npos);
        CHECK_EQ(prompts_bg, 3);   /* the first, second (2) and fourth (1) prompts lend to BG lanes; the third (switch 0) none */
        CHECK(llog.find("lent to BG lane " + std::to_string(arm.lanes - arm.bg)) != std::string::npos);
        CHECK_EQ(fsplit, 0LL);
        CHECK(to_bg > 0);
        CHECK_EQ(whole, 1LL);    /* named once a run */
        CHECK(flog.find("NOT the owner's bytes") == std::string::npos);
        if (differ || plan != ref_plan)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 30).c_str());
    }
}

/* tp8 loop P58 (lever CDP) on the DSpark-DRAFTED stand-in (D38a's world): a lone cold multi-chunk prompt at BEST's lane shape (4 lanes,
 * BG lanes 2, READY_FIRST, SEG_LAYERS segments) with RADIANCE_PP_COLD_BG=2 runs its chunks over the BG lanes too (the drafter's
 * context pass on those lanes' steps) and serves one process's tokens; then the drafted set (requests beside each other: the lever
 * stays out while another lane runs a sequence) is one process's too. */
TEST(p58_cold_bg_on_a_drafted_pipeline_serves_one_process_tokens) {
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    const std::vector<int32_t> p = prompt_ids(5811, 700);
    std::vector<int32_t> ref_cold;
    std::vector<Drafted> ref;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", cat(spec, { "--max-num-seqs", "6" })));
        ref_cold = complete(one.port, p, 24);
        ref = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    for (const char* cut : { "1,3", "0,2" }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_PP_COLD_BG=2", "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1",
                                                        "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_AHEAD=0" });
        Serving pp;
        pp.model = worldds().llama_rad;
        REQUIRE(pp.start(cut, cat(spec, lane_shape(4)), env));
        const std::vector<int32_t> got_cold = complete(pp.port, p, 24);
        const std::vector<Drafted> got = drafted_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].tok.empty());
            if (ref[i].tok != got[i].tok) ++differ;
        }
        const bool lent = llog.find(" of them to BG lanes: lever CDP") != std::string::npos;
        const bool whole = flog.find("follower: lever CDP (tp8 loop P58)") != std::string::npos;
        fprintf(stderr, "    drafted stand-in, 4 lanes BG 2 W(%s), RADIANCE_PP_COLD_BG=2: cold prompt tokens %s, %d of %zu drafted requests "
                        "differ; chunks to BG lanes %s, the follower's lever line %s\n", cut, got_cold == ref_cold ? "identical" : "DIFFERENT",
                differ, ref.size(), lent ? "yes" : "no", whole ? "yes" : "no");
        CHECK(!ref_cold.empty());
        CHECK(got_cold == ref_cold);
        CHECK_EQ(differ, 0);
        CHECK(lent);
        CHECK(whole);
        if (got_cold != ref_cold || differ) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
    }
}

/* tp8 loop P59 (a): a long prompt that arrives while its lane decodes runs its chunks beside the decode rows (MIXED steps) -- its lanes
 * line names how many of its home chunks did, what rode beside them and their rows, so ONE card cell (a cold 16k sent into a running
 * c16 block) reads the case from the leader log. Two requests decoding, then a 700-token prompt, at 2 lanes W(1,3) and BEST's lane
 * shape (4 lanes, BG lanes 2, follower segments): every request = one process's tokens; the long prompt's line carries 'tp8 loop P59:
 * K of its N home chunk(s) in MIXED steps' with K >= 1; a lone prompt's line (a cold prompt with no decode beside it) carries none.
 * PREFILL round 80 (DECODE round 85's note: 'mixed >= 1' missed once under host load ~10, tokens 0 differ): the long prompt goes in once
 * the two decoders DECODE (radiance:decode_tokens_total 4 past its value before them, up to 10 s), not after a fixed 150 ms -- under load
 * their prefills could still be waiting, and the long prompt's one chunk then ran in a step with no decode row beside it. */
TEST(p59_a_long_prompt_beside_decode_rows_names_its_mixed_steps_and_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<int32_t> d1 = prompt_ids(5901, 40), d2 = prompt_ids(5902, 52), lp = prompt_ids(5903, 700),
                               lone = prompt_ids(5904, 400);
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(4);
        out[3] = complete(port, lone, 8);   /* alone first: no P59 part in its line */
        const double dec0 = metric(get(port, "/metrics"), "radiance:decode_tokens_total");
        auto f1 = std::async(std::launch::async, [&] { return complete(port, d1, 400); });
        /* PREFILL round 81: the second decoder goes in once the first DECODES, so the router sees a live sequence on one decode
         * lane and seats the second on the other (two at once could both take lane 0, then the long prompt went to the empty
         * lane 1 with no decode row beside it: 'mixed >= 1' missed at 4 lanes BG 2 under host load ~20, tokens 0 differ) */
        for (int k = 0; k < 200 && metric(get(port, "/metrics"), "radiance:decode_tokens_total") < dec0 + 2; ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const double dec1 = metric(get(port, "/metrics"), "radiance:decode_tokens_total");
        auto f2 = std::async(std::launch::async, [&] { return complete(port, d2, 400); });
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        for (int k = 0; k < 200 && metric(get(port, "/metrics"), "radiance:decode_tokens_total") < dec1 + 4; ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        out[2] = complete(port, lp, 24);
        out[0] = f1.get();
        out[1] = f2.get();
        return out;
    };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "6" }));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int bg; };
    for (const Arm arm : { Arm{ 2, "1,3", 0 }, Arm{ 4, "1,3", 2 } }) {
        std::vector<std::string> env = { "RADIANCE_PP_SPLIT_MIN=16" };
        if (arm.bg > 0)
            env = cat(env, { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_READY_FIRST=1",
                             "RADIANCE_PP_SEG_AHEAD=0" });
        Serving sv;
        REQUIRE(sv.start(arm.cut, { "--max-num-seqs", "6", "--pp-lanes", std::to_string(arm.lanes) }, env));
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        auto line_of = [&](size_t n) {   /* the lanes line of the prompt of n (+ a BOS) tokens, or "" */
            std::string found;
            for (size_t at = llog.find("'s prompt of "); at != std::string::npos; at = llog.find("'s prompt of ", at + 1)) {
                const long long t = std::atoll(llog.c_str() + at + 13);
                if (t < (long long)n || t > (long long)n + 1) continue;
                const size_t b = llog.rfind('\n', at), e = llog.find('\n', at);
                const std::string l = llog.substr(b == std::string::npos ? 0 : b + 1,
                                                  (e == std::string::npos ? llog.size() : e) - (b == std::string::npos ? 0 : b + 1));
                if (l.find("lanes: request ") != std::string::npos) found = l;
            }
            return found;
        };
        const std::string ll = line_of(lp.size()), lo = line_of(lone.size());
        int mixed = -1, home = -1;
        if (const size_t at = ll.find("tp8 loop P59: "); at != std::string::npos)
            (void)std::sscanf(ll.c_str() + at, "tp8 loop P59: %d of its %d home chunk(s)", &mixed, &home);
        fprintf(stderr, "    %d lanes W(%s)%s: %d of %zu requests differ; the long prompt's line: %s\n    the lone prompt's line: %s\n",
                arm.lanes, arm.cut, arm.bg ? ", BG lanes 2" : "", differ, ref.size(), ll.empty() ? "(none)" : ll.c_str() + ll.find("lanes: "),
                lo.empty() ? "(none)" : lo.c_str() + lo.find("lanes: "));
        CHECK_EQ(differ, 0);
        CHECK(!ll.empty());
        CHECK(mixed >= 1);
        CHECK(home >= mixed);
        CHECK(lo.find("tp8 loop P59") == std::string::npos);
        if (differ || mixed < 1) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
    }
}

/* tp8 loop P59b (lever LBG, fn4 pp_long_bg = core switch 120, RADIANCE_PP_LONG_BG its start value): a long prompt that arrives while
 * its lane decodes goes as no-span pieces to the first N idle BG lanes, the home's steps keeping their decode rows alone. P59 (a)'s load
 * (a lone prompt, two decoders, a 700-token prompt beside them) and a prefix hit on the long prompt's head with a cold rest, at BEST's
 * lane shape (4 lanes, BG lanes 2, follower segments, READY_FIRST) at the wrap-around cut W(1,3) with the KV copy checked (env 2), at
 * 3 lanes BG 1 W(0,2) (env 1), and at 4 lanes BG 2 W(0,2) with the switch POSTed 1 before the load: every request = one process's
 * tokens, the long prompt's lanes line names the lever's pieces (>= 1), the leader's run-end line counts them, KV copies byte-equal.
 * PREFILL round 81 (DECODE round 85's note 'p59b 5 / 6 alone: load-dependent coverage checks, tokens always 0 differ'): the long prompt
 * goes in once the two decoders DECODE (as p59_a since round 80), so its chunks meet a decoding home lane and LBG has pieces to lend. */
TEST(p59b_long_bg_lends_a_long_prompts_chunks_under_load_to_idle_bg_lanes_and_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<int32_t> d1 = prompt_ids(5911, 40), d2 = prompt_ids(5912, 52), lp = prompt_ids(5913, 700),
                               lone = prompt_ids(5914, 400);
    std::vector<int32_t> hit(lp.begin(), lp.begin() + 520);
    {
        const std::vector<int32_t> rest = prompt_ids(5915, 300);
        hit.insert(hit.end(), rest.begin(), rest.end());
    }
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(5);
        out[3] = complete(port, lone, 8);
        const double dec0 = metric(get(port, "/metrics"), "radiance:decode_tokens_total");
        auto f1 = std::async(std::launch::async, [&] { return complete(port, d1, 400); });
        for (int k = 0; k < 200 && metric(get(port, "/metrics"), "radiance:decode_tokens_total") < dec0 + 2; ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));   /* PREFILL round 81: as p59_a, one decoder a decode lane */
        const double dec1 = metric(get(port, "/metrics"), "radiance:decode_tokens_total");
        auto f2 = std::async(std::launch::async, [&] { return complete(port, d2, 400); });
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        for (int k = 0; k < 200 && metric(get(port, "/metrics"), "radiance:decode_tokens_total") < dec1 + 4; ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        out[2] = complete(port, lp, 24);
        out[4] = complete(port, hit, 24);
        out[0] = f1.get();
        out[1] = f2.get();
        return out;
    };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "6" }));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int bg; const char* env_n; bool post; };
    for (const Arm arm : { Arm{ 4, "1,3", 2, "2", false }, Arm{ 3, "0,2", 1, "1", false }, Arm{ 4, "0,2", 2, nullptr, true } }) {
        std::vector<std::string> env = { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_BG_LANE=" + std::to_string(arm.bg), "RADIANCE_PP_SEG_LAYERS=1",
                                         "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0",
                                         "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" };
        if (arm.env_n) env.push_back(std::string("RADIANCE_PP_LONG_BG=") + arm.env_n);
        Serving sv;
        REQUIRE(sv.start(arm.cut, { "--max-num-seqs", "6", "--pp-lanes", std::to_string(arm.lanes) }, env));
        if (arm.post) {
            Call cl;
            std::string out;
            const int st = cl.send(sv.port, "/admin/fn4", json{ { "pp_long_bg", 1 } }.dump()) ? cl.read(&out) : -1;
            CHECK_EQ(st, 200);
            if (st != 200) fprintf(stderr, "    POST pp_long_bg: %d %s\n", st, out.c_str());
        }
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        auto line_of = [&](size_t n) {   /* the lanes line of the prompt of n (+ a BOS) tokens, or "" */
            std::string found;
            for (size_t at = llog.find("'s prompt of "); at != std::string::npos; at = llog.find("'s prompt of ", at + 1)) {
                const long long t = std::atoll(llog.c_str() + at + 13);
                if (t < (long long)n || t > (long long)n + 1) continue;
                const size_t b = llog.rfind('\n', at), e = llog.find('\n', at);
                const std::string l = llog.substr(b == std::string::npos ? 0 : b + 1,
                                                  (e == std::string::npos ? llog.size() : e) - (b == std::string::npos ? 0 : b + 1));
                if (l.find("lanes: request ") != std::string::npos) found = l;
            }
            return found;
        };
        const std::string ll = line_of(lp.size()), lh = line_of(hit.size());
        int pieces = -1;
        if (const size_t at = ll.find("lever LBG (fn4 pp_long_bg, tp8 loop P59b): "); at != std::string::npos)
            (void)std::sscanf(ll.c_str() + at, "lever LBG (fn4 pp_long_bg, tp8 loop P59b): %d piece(s)", &pieces);
        const bool run_line = llog.find("; lever LBG (fn4 pp_long_bg ") != std::string::npos;
        const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
        fprintf(stderr, "    %d lanes W(%s), BG lanes %d, pp_long_bg %s: %d of %zu requests differ; KV copy %s; the long prompt's line: %s\n"
                        "    the prefix hit's line: %s\n", arm.lanes, arm.cut, arm.bg, arm.env_n ? arm.env_n : "1 (POST)", differ,
                ref.size(), kv_equal ? "byte-equal" : "DIFFERS", ll.empty() ? "(none)" : ll.c_str() + ll.find("lanes: "),
                lh.empty() ? "(none)" : lh.c_str() + lh.find("lanes: "));
        CHECK_EQ(differ, 0);
        CHECK(kv_equal);
        CHECK(!ll.empty());
        CHECK(pieces >= 1);
        CHECK(run_line);
        if (arm.env_n) CHECK(llog.find("RADIANCE_PP_LONG_BG=" + std::string(arm.env_n) + " (tp8 loop P59b, lever LBG") != std::string::npos);
        if (differ || pieces < 1) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
    }
}

/* tp8 loop P79 (PREFILL round 78; the card cell kit/lcburst.sh): A BURST of long cold prompts sent at once while two requests decode, under
 * --prefill-interleave 8 (BEST's hold) and 64-token steps, at BEST's lane shape (4 lanes, BG lanes 2, follower segments, READY_FIRST) at the
 * wrap-around cut W(1,3) with the KV copy checked: the card cell's arms b0 (nothing), lb (RADIANCE_PP_LONG_BG=2, lever LBG) and lbi (LBG 2 +
 * fn4 sched_interleave 0 POSTed before the burst) each serve one process's tokens for every request (rule A: LBG's pieces are the one-process
 * grid's, the hold only orders steps), KV copies byte-equal; under LBG the burst's prompts name their pieces and the run-end line counts them.
 * The burst's wall and its prompts' P68 hold counts are printed (timing, not required). */
TEST(p79_a_burst_of_long_prompts_beside_decode_serves_one_process_tokens_with_lbg_and_without_the_hold) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "64", "--max-model-len", "2048",
                                           "--prefill-interleave", "8" };
    const std::vector<int32_t> d1 = prompt_ids(7901, 40), d2 = prompt_ids(7902, 52);
    std::vector<std::vector<int32_t>> burst;
    for (int k = 0; k < 5; ++k) burst.push_back(prompt_ids(7910 + k, 520 + 40 * k));
    double wall_ms = 0;
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(2 + burst.size());
        auto f1 = std::async(std::launch::async, [&] { return complete(port, d1, 300); });
        auto f2 = std::async(std::launch::async, [&] { return complete(port, d2, 300); });
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::future<std::vector<int32_t>>> fb;
        for (const auto& p : burst) fb.push_back(std::async(std::launch::async, [&, p] { return complete(port, p, 12); }));
        for (size_t k = 0; k < fb.size(); ++k) out[2 + k] = fb[k].get();
        wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out[0] = f1.get();
        out[1] = f2.get();
        return out;
    };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { const char* name; const char* lbg; bool il0; };
    /* tp8 loop R79: + lbt (RADIANCE_PP_LONG_BG=50 = LBG 2 + LBT 16 + LBN 32: home chunks and BG pieces side by side, the BG lanes fed through
     * the hold) and lbt18 (LBG 2 + LBT under the default time hold) */
    for (const Arm arm : { Arm{ "b0", nullptr, false }, Arm{ "lb", "2", false }, Arm{ "lbi", "2", true }, Arm{ "lbt", "50", false },
                           Arm{ "lbt18", "18", false } }) {
        std::vector<std::string> env = { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                                         "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" };
        if (arm.lbg) env.push_back(std::string("RADIANCE_PP_LONG_BG=") + arm.lbg);
        Serving sv;
        REQUIRE(sv.start("1,3", cat(ext, { "--pp-lanes", "4" }), env));
        if (arm.il0) {
            Call cl;
            std::string out;
            const int st = cl.send(sv.port, "/admin/fn4", json{ { "sched_interleave", 0 } }.dump()) ? cl.read(&out) : -1;
            CHECK_EQ(st, 200);
            if (st != 200) fprintf(stderr, "    POST sched_interleave 0: %d %s\n", st, out.c_str());
        }
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long pieces = 0, holds = 0, lines = 0;
        for (const auto& p : burst)
            for (size_t at = llog.find("'s prompt of " + std::to_string(p.size())); at != std::string::npos;
                 at = llog.find("'s prompt of " + std::to_string(p.size()), at + 1)) {
                const size_t e = llog.find('\n', at);
                const std::string l = llog.substr(at, (e == std::string::npos ? llog.size() : e) - at);
                if (l.find(" tokens: ") == std::string::npos) continue;
                ++lines;
                int n = 0;
                if (const size_t q = l.find("lever LBG (fn4 pp_long_bg, tp8 loop P59b): "); q != std::string::npos &&
                    std::sscanf(l.c_str() + q, "lever LBG (fn4 pp_long_bg, tp8 loop P59b): %d piece(s)", &n) == 1)
                    pieces += n;
                if (const size_t q = l.find("a prefill hold (--prefill-interleave) "); q != std::string::npos)
                    holds += std::atoll(l.c_str() + q + std::strlen("a prefill hold (--prefill-interleave) "));
            }
        const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
        /* tp8 loop R79: the run line's LBT part (pieces lent through a decode lane's prefill hold) */
        long long lbt_planned = 0, lbt_lent = 0, lbt_pieces = 0;
        /* the run line's (the requests' lanes lines carry their own 'LBT (+ 16' part: the first one that parses whole) */
        for (size_t q = llog.find("; LBT (+ 16, tp8 loop R79): "); q != std::string::npos; q = llog.find("; LBT (+ 16, tp8 loop R79): ", q + 1))
            if (std::sscanf(llog.c_str() + q, "; LBT (+ 16, tp8 loop R79): %lld chunks planned through a decode lane's prefill hold for the "
                                              "idle BG lanes, %lld of them lent %lld pieces", &lbt_planned, &lbt_lent, &lbt_pieces) == 3)
                break;
        fprintf(stderr, "    %-5s (4 lanes W(1,3), BG lanes 2, --prefill-interleave 8%s%s%s): %d of %zu requests differ; KV copy %s; the burst of %zu "
                        "prompts in %.0f ms, %lld lanes lines, LBG pieces %lld, their lanes' plans held by the hold %lld; LBT planned %lld, lent "
                        "%lld (%lld pieces)\n", arm.name, arm.lbg ? ", pp_long_bg " : "", arm.lbg ? arm.lbg : "", arm.il0 ? ", sched_interleave 0" : "",
                differ, ref.size(), kv_equal ? "byte-equal" : "DIFFERS", burst.size(), wall_ms, lines, pieces, holds, lbt_planned, lbt_lent,
                lbt_pieces);
        CHECK_EQ(differ, 0);
        CHECK(kv_equal);
        CHECK(lines >= (long long)burst.size());
        if (arm.lbg) {
            CHECK(pieces >= 1);
            CHECK(llog.find("; lever LBG (fn4 pp_long_bg ") != std::string::npos);
            if (std::atoi(arm.lbg) & 16) CHECK(llog.find("+ 16 (tp8 loop R79, LBT)") != std::string::npos);   /* the start line names it */
            if (std::atoi(arm.lbg) & 32) CHECK(llog.find("+ 32 (tp8 loop R79, LBN)") != std::string::npos);
        } else {
            CHECK_EQ(pieces, 0LL);
        }
        if (differ) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
    }
}

/* tp8 loop P79b (lever LBW, fn4 pp_long_bg + 64; PREFILL round 80): the burst in the SPAN geometry with a chunk grid (--max-num-batched-tokens
 * 2112, --prefill-span 2, --checkpoint-interval 1024 on the NGRAM world, RADIANCE_LLAMA_TEST_NGRAM=0,2: the CONV ids window is state, so
 * chunks end on the interval grid and spans exist as DeepSeek's (shared budget 1088, a no-span piece <= 1,024 rows, a span piece 2,048:
 * DeepSeek's grid halved; a window group alone gives no span) -- four cold prompts of 3,000-4,200 tokens at once while two requests decode,
 * --prefill-interleave 8. Arms: lb (RADIANCE_PP_LONG_BG=2: no-span pieces), lbw (66 = LBG 2 + LBW: an idle BG lane's piece is the span piece
 * an idle engine plans there, wider than the shared budget = that BG step's one sequence), lbwt (114 = 50 + LBW) at BEST's lane shape (4
 * lanes, BG lanes 2, follower segments, READY_FIRST) at the wrap-around cut W(1,3) (CONV state in the head: a snapshot piece holds its
 * sequence to its commit), lbw2 (66) at W(2,4) and lbw1 (65) at 3 lanes BG 1 W(1,3): every request = one process's tokens on the same flags
 * (the pieces are the one-process grid: rule A, as CDP's lent chunks), the start line names + 64, the run-end line counts the span pieces
 * (how many arise is timing: > 0 over the LBW arms required). No KV copy stand-in here (llama_fp8 refuses it beside the CONV state; the
 * follower mirrors the snapshots; p79 checks LBG's KV copies byte-equal without a grid, where LBW has no span piece to give). */
TEST(p79b_span_pieces_on_idle_bg_lanes_in_a_burst_serve_one_process_tokens) {
    REQUIRE(worldng().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "2112", "--max-model-len", "8192",
                                           "--prefill-span", "2", "--checkpoint-interval", "1024", "--prefill-interleave", "8" };
    const std::vector<std::string> swa = { "RADIANCE_LLAMA_TEST_NGRAM=0,2" };
    const std::vector<int32_t> d1 = prompt_ids(7951, 40), d2 = prompt_ids(7952, 52);
    std::vector<std::vector<int32_t>> burst;
    for (int k = 0; k < 4; ++k) burst.push_back(prompt_ids(7960 + k, 3000 + 400 * k));
    double wall_ms = 0;
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(2 + burst.size());
        auto f1 = std::async(std::launch::async, [&] { return complete(port, d1, 200); });
        auto f2 = std::async(std::launch::async, [&] { return complete(port, d2, 200); });
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::future<std::vector<int32_t>>> fb;
        for (const auto& p : burst) fb.push_back(std::async(std::launch::async, [&, p] { return complete(port, p, 12); }));
        for (size_t k = 0; k < fb.size(); ++k) out[2 + k] = fb[k].get();
        wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out[0] = f1.get();
        out[1] = f2.get();
        return out;
    };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        one.model = worldng().llama_rad;
        REQUIRE(one.start("", ext, swa));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { const char* name; int lanes; const char* cut; int bg; const char* lbg; };
    long long lbw_all = 0;
    for (const Arm arm : { Arm{ "lb", 4, "1,3", 2, "2" }, Arm{ "lbw", 4, "1,3", 2, "66" }, Arm{ "lbwt", 4, "1,3", 2, "114" },
                           Arm{ "lbw2", 4, "2,4", 2, "66" }, Arm{ "lbw1", 3, "1,3", 1, "65" } }) {
        /* no KV copy stand-in: llama_fp8 refuses it beside RADIANCE_LLAMA_TEST_NGRAM (the follower mirrors the snapshots instead) */
        std::vector<std::string> env = { "RADIANCE_LLAMA_TEST_NGRAM=0,2", "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                                         "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0",
                                         "RADIANCE_PP_BG_LANE=" + std::to_string(arm.bg), std::string("RADIANCE_PP_LONG_BG=") + arm.lbg };
        Serving sv;
        sv.model = worldng().llama_rad;
        REQUIRE(sv.start(arm.cut, cat(ext, { "--pp-lanes", std::to_string(arm.lanes) }), env));
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
        long long lbg = -1, lbw = -1, lbw_rows = 0, lbw_wide = 0;
        if (const size_t q = llog.find("; lever LBG (fn4 pp_long_bg "); q != std::string::npos) {
            int v = 0;
            (void)std::sscanf(llog.c_str() + q, "; lever LBG (fn4 pp_long_bg %d now, tp8 loop P59b): %lld", &v, &lbg);
        }
        /* the run line's (the requests' lanes lines carry their own 'LBW (+ 64' part: the first one that parses whole) */
        for (size_t q = llog.find("; LBW (+ 64, tp8 loop P79b): "); q != std::string::npos; q = llog.find("; LBW (+ 64, tp8 loop P79b): ", q + 1))
            if (std::sscanf(llog.c_str() + q, "; LBW (+ 64, tp8 loop P79b): %lld of the pieces the span piece an idle engine plans (%lld rows, %lld",
                            &lbw, &lbw_rows, &lbw_wide) == 3)
                break;
            else
                lbw = -1;
        const bool w = (std::atoi(arm.lbg) & 64) != 0;
        fprintf(stderr, "    %-4s (%d lanes W(%s), BG lanes %d, pp_long_bg %s): %d of %zu requests differ; KV copy %s; the burst of %zu prompts "
                        "in %.0f ms; LBG pieces %lld, LBW span pieces %lld (%lld rows, %lld wider than the 1,088 shared budget)\n", arm.name,
                arm.lanes, arm.cut, arm.bg, arm.lbg, differ, ref.size(), kv_equal ? "byte-equal" : "DIFFERS", burst.size(), wall_ms, lbg, lbw,
                lbw_rows, lbw_wide);
        CHECK_EQ(differ, 0);
        CHECK(kv_equal);
        CHECK(lbg >= 1);
        if (w) {
            CHECK(lbw >= 0);   /* the run line's part */
            CHECK(llog.find("+ 64 (tp8 loop P79b, LBW): an idle BG lane's piece is the span piece") != std::string::npos);   /* start line */
            if (lbw > 0) { lbw_all += lbw; CHECK(lbw_rows > 1088 * lbw); }
        } else {
            CHECK(lbw < 0);
        }
        if (differ || lbg < 1) {
            fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
            for (size_t at = llog.find("I lanes: request "); at != std::string::npos; at = llog.find("I lanes: request ", at + 1))
                fprintf(stderr, "    %s\n", llog.substr(at, std::min<size_t>(700, llog.find('\n', at) - at)).c_str());
        }
    }
    fprintf(stderr, "    LBW span pieces over the four LBW arms: %lld\n", lbw_all);
    CHECK(lbw_all > 0);
}

/* tp8 loop P65 (lever WST, fn4 pp_wait_steal = core switch 121, RADIANCE_PP_WAIT_STEAL its start value): a closed loop -- four clients,
 * each sending its next request when its last one ends (three each), so a newcomer lands on the lane that just lost a request -- at
 * BEST's lane shape (4 lanes, BG lanes 2, follower segments, READY_FIRST) at the wrap-around cut W(1,3) with the KV copy checked
 * (env 2), at 3 lanes BG 1 W(0,2) (env 1) and at 2 lanes W(0,2) with the switch POSTed 2 before the load: every request = one
 * process's tokens (a request's tokens do not depend on the lane that admits it), KV copies byte-equal, the leader names the lever
 * (start line, run-end line with its takes) and every lanes line of a lent newcomer carries the wait at the scheduler's split.
 * tp8 loop P80 (lever WSL, + 512): the same closed loop (four clients = the c4 cell's shape) at 4 lanes BG 2 W(1,3) env 514, 3 lanes BG 1
 * W(0,2) env 770 (+ WSH) and 2 lanes W(0,2) POST 514: one process's tokens, KV copies byte-equal, the start line names + 512 and the
 * run-end line counts WSL's refusals apart (how many arise is the load's timing: printed, not required). */
TEST(p65_wait_steal_admits_a_waiting_request_at_the_first_decode_plan_and_serves_one_process_tokens) {
    REQUIRE(world().ok);
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(12);
        std::vector<std::future<void>> cl;
        for (int c = 0; c < 4; ++c)
            cl.push_back(std::async(std::launch::async, [&, c] {
                for (int k = 0; k < 3; ++k) out[(size_t)(3 * c + k)] = complete(port, prompt_ids(6500 + 10 * c + k, 40 + 16 * k + 8 * c), 12 + 4 * c);
            }));
        for (auto& f : cl) f.get();
        return out;
    };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "6" }));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int bg; const char* env_n; int post; };
    long long taken_all = 0, wsl_all = 0;
    for (const Arm arm : { Arm{ 4, "1,3", 2, "2", 0 }, Arm{ 3, "0,2", 1, "1", 0 }, Arm{ 2, "0,2", 0, nullptr, 2 },
                           /* tp8 loop P80 (lever WSL) */
                           Arm{ 4, "1,3", 2, "514", 0 }, Arm{ 3, "0,2", 1, "770", 0 }, Arm{ 2, "0,2", 0, nullptr, 514 } }) {
        std::vector<std::string> env = { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                                         "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_LLAMA_PP_KVCOPY=1",
                                         "RADIANCE_PP_KV_CHECK=1" };
        if (arm.bg > 0) env.push_back("RADIANCE_PP_BG_LANE=" + std::to_string(arm.bg));
        if (arm.env_n) env.push_back(std::string("RADIANCE_PP_WAIT_STEAL=") + arm.env_n);
        Serving sv;
        REQUIRE(sv.start(arm.cut, { "--max-num-seqs", "6", "--pp-lanes", std::to_string(arm.lanes) }, env));
        if (arm.post) {
            Call cl;
            std::string out;
            const int st = cl.send(sv.port, "/admin/fn4", json{ { "pp_wait_steal", arm.post } }.dump()) ? cl.read(&out) : -1;
            CHECK_EQ(st, 200);
            if (st != 200) fprintf(stderr, "    POST pp_wait_steal: %d %s\n", st, out.c_str());
        }
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long taken = -1;
        if (const size_t at = llog.find("lever WST (fn4 pp_wait_steal "); at != std::string::npos) {
            int d = 0;
            (void)std::sscanf(llog.c_str() + at, "lever WST (fn4 pp_wait_steal %d now, tp8 loop P65): %lld", &d, &taken);
        }
        int lines = 0, split = 0, whys = 0, unat = 0;
        for (size_t at = llog.find("I lanes: request "); at != std::string::npos; at = llog.find("I lanes: request ", at + 1)) {
            const size_t e = llog.find('\n', at);
            const std::string l = llog.substr(at, (e == std::string::npos ? llog.size() : e) - at);
            ++lines;
            if (l.find("; tp8 loop P65: its lane's first plan ") != std::string::npos) ++split;
            /* tp8 loop P68: the why of its lane's plans before the admitting one, on every line (nothing unattributed) */
            if (l.find("; tp8 loop P68: its lane's plans that did not admit it: ") != std::string::npos) ++whys;
            if (l.find("unattributed") != std::string::npos) ++unat;
        }
        const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
        /* tp8 loop P80: WSL's refusals on the run-end line */
        const int wv = arm.env_n ? std::atoi(arm.env_n) : arm.post;
        long long wsl = -1;
        if (const size_t at = llog.find(" for lever WSL's load bound (+ 512"); at != std::string::npos) {
            const size_t b = llog.rfind(", ", at);
            if (b != std::string::npos) wsl = std::atoll(llog.c_str() + b + 2);
        }
        fprintf(stderr, "    %d lanes W(%s), BG lanes %d, pp_wait_steal %d%s: %d of %zu requests differ; KV copy %s; WST takes %lld, WSL "
                        "refusals %lld; lanes lines %d, with the P65 split %d, the P68 whys %d (unattributed %d)\n", arm.lanes, arm.cut, arm.bg,
                wv, arm.env_n ? "" : " (POST)", differ, ref.size(), kv_equal ? "byte-equal" : "DIFFERS", taken, wsl, lines, split, whys, unat);
        CHECK_EQ(differ, 0);
        CHECK(kv_equal);
        CHECK(taken >= 0);   /* the run-end line is there */
        CHECK_EQ(split, lines);
        CHECK_EQ(whys, lines);   /* tp8 loop P68 */
        CHECK_EQ(unat, 0);
        if (taken > 0) taken_all += taken;
        if (arm.env_n) CHECK(llog.find("RADIANCE_PP_WAIT_STEAL=" + std::string(arm.env_n) + " (tp8 loop P65, lever WST") != std::string::npos);
        if (wv & 512) {   /* tp8 loop P80 */
            CHECK(wsl >= 0);
            if (arm.env_n) CHECK(llog.find("+ 512 (tp8 loop P80, lever WSL)") != std::string::npos);
            if (wsl > 0) wsl_all += wsl;
        } else {
            CHECK(wsl < 0);
        }
        if (differ) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
    }
    fprintf(stderr, "    WST takes over the six arms: %lld; WSL refusals over its three: %lld\n", taken_all, wsl_all);
}

/* tp8 loop P76 (lever WSH, fn4 pp_wait_steal D + 256, RADIANCE_PP_WAIT_STEAL=258 / 257 its start value): a long prompt (700 tokens,
 * 64-token steps) beside short closed-loop clients under --prefill-interleave 8 -- its MIXED chunks arm its lane's hold, and the short
 * requests landing there are what the lever takes to the other decode lane -- at BEST's lane shape (4 lanes, BG lanes 2, follower
 * segments, READY_FIRST) W(1,3) with the KV copy checked, and at 3 lanes BG 1 W(0,2): every request = one process's tokens (a request's
 * tokens do not depend on the lane that admits it, rule A as WST), KV copies byte-equal, the leader names the form at start and counts
 * the takes out of a hold at the run's end (how many arise is the load's timing: printed, not required). */
TEST(p76_wait_steal_256_out_of_a_prefill_hold_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "6", "--max-num-batched-tokens", "64", "--max-model-len", "2048",
                                           "--prefill-interleave", "8" };
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(13);
        std::vector<std::future<void>> cl;
        cl.push_back(std::async(std::launch::async, [&] { out[12] = complete(port, prompt_ids(7600, 700), 8); }));
        for (int c = 0; c < 4; ++c)
            cl.push_back(std::async(std::launch::async, [&, c] {
                std::this_thread::sleep_for(std::chrono::milliseconds(20 + 15 * c));
                for (int k = 0; k < 3; ++k) out[(size_t)(3 * c + k)] = complete(port, prompt_ids(7650 + 10 * c + k, 40 + 8 * k + 4 * c), 10 + 4 * c);
            }));
        for (auto& f : cl) f.get();
        return out;
    };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int bg; const char* env_n; };
    long long held_all = 0;
    for (const Arm arm : { Arm{ 4, "1,3", 2, "258" }, Arm{ 3, "0,2", 1, "257" } }) {
        std::vector<std::string> env = { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                                         "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_LLAMA_PP_KVCOPY=1",
                                         "RADIANCE_PP_KV_CHECK=1", std::string("RADIANCE_PP_WAIT_STEAL=") + arm.env_n };
        if (arm.bg > 0) env.push_back("RADIANCE_PP_BG_LANE=" + std::to_string(arm.bg));
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(arm.lanes));
        Serving sv;
        REQUIRE(sv.start(arm.cut, ex, env));
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long taken = -1, held = -1, left = -1, bound = 0, card = 0;
        /* the run-end line (the last one: lanes_note prints the same line earlier too) */
        if (const size_t at = llog.rfind("lever WST (fn4 pp_wait_steal "); at != std::string::npos) {
            int d = 0;
            (void)std::sscanf(llog.c_str() + at, "lever WST (fn4 pp_wait_steal %d now, tp8 loop P65): %lld waiting requests a decode lane's "
                              "plan took from another decode lane's queue; takes refused: %lld for the lanes' live-count bound, %lld", &d, &taken,
                              &bound, &card);
            if (const size_t h = llog.find("lever WSH (+ 256, tp8 loop P76): ", at); h != std::string::npos)
                (void)std::sscanf(llog.c_str() + h, "lever WSH (+ 256, tp8 loop P76): %lld of the takes out of their lane's --prefill-interleave "
                                  "hold, %lld", &held, &left);
        }
        int lines = 0, out_of_hold = 0;
        for (size_t at = llog.find("I lanes: request "); at != std::string::npos; at = llog.find("I lanes: request ", at + 1)) {
            const size_t e = llog.find('\n', at);
            const std::string l = llog.substr(at, (e == std::string::npos ? llog.size() : e) - at);
            ++lines;
            if (l.find("prefill hold after ") != std::string::npos) ++out_of_hold;
        }
        const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
        fprintf(stderr, "    %d lanes W(%s), BG lanes %d, RADIANCE_PP_WAIT_STEAL=%s: %d of %zu requests differ; KV copy %s; WST takes %lld (out "
                        "of a hold %lld, held-only left for the taking lane's hold %lld; refused bound %lld / card %lld); lanes lines %d, "
                        "naming a take out of a hold %d\n", arm.lanes, arm.cut, arm.bg, arm.env_n, differ, ref.size(),
                kv_equal ? "byte-equal" : "DIFFERS", taken, held, left, bound, card, lines, out_of_hold);
        CHECK_EQ(differ, 0);
        CHECK(kv_equal);
        CHECK(taken >= 0);   /* the run-end line is there */
        CHECK(held >= 0);    /* with its WSH part */
        CHECK(held <= taken);
        CHECK(out_of_hold <= (int)held);   /* a lanes line only for the prompts that got one (lent / split ones) */
        CHECK(llog.find("RADIANCE_PP_WAIT_STEAL=" + std::string(arm.env_n) + " (tp8 loop P65, lever WST") != std::string::npos);
        CHECK(llog.find("+ 256 (tp8 loop P76, lever WSH)") != std::string::npos);
        if (held > 0) held_all += held;
        if (differ) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
        if (held < 0 || out_of_hold > held || differ) {
            for (size_t at = llog.find("lever W"); at != std::string::npos; at = llog.find("lever W", at + 1)) {
                const size_t b = llog.rfind('\n', at), e = llog.find('\n', at);
                fprintf(stderr, "    | %s\n", llog.substr(b == std::string::npos ? 0 : b + 1, (e == std::string::npos ? llog.size() : e) - (b == std::string::npos ? 0 : b + 1)).c_str());
                at = e == std::string::npos ? llog.size() - 1 : e;
            }
            for (size_t at = llog.find("prefill hold after "); at != std::string::npos; at = llog.find("prefill hold after ", at + 1)) {
                const size_t b = llog.rfind('\n', at), e = llog.find('\n', at);
                fprintf(stderr, "    > %s\n", llog.substr(b + 1, e - b - 1).c_str());
                at = e;
            }
        }
    }
    fprintf(stderr, "    WSH takes out of a hold over the two arms: %lld\n", held_all);
}

/* tp8 loop P77 (PREFILL round 77, on DECODE's H1 host family with STATE AT A CUT): Claude Code-shaped FOLLOW-UP TURNS under load with
 * every new admission lever on -- RBG + RBH (RADIANCE_PP_BG_RESTORE=2: a restore lent to a BG lane, held for one when none takes it),
 * LBG 2, SNH (RADIANCE_PP_SNAP_HEAD=1) and WST + WSH (RADIANCE_PP_WAIT_STEAL=258) -- at BEST's lane shape (4 lanes, BG lanes 2,
 * follower segments, READY_FIRST) on the wrap-around cut W(1,3), the tiny llama under RADIANCE_LLAMA_TEST_SWA=24 (odd layers on a
 * 24-token window: the prefix cache takes window snapshots at every 64-row chunk end and a hit restores them on BOTH nodes), 64-token
 * steps. Load: a 300-token head primed alone, then two decoders (64 tokens each) and, while they decode,
 * follow-up turns on the primed head (+40 / +100 / +12 rows: hits restoring its snapshots, one rest of two chunks) right behind
 * four short newcomers that fill the BG lanes' inboxes (M8), with two more beside them. Claims: every request's tokens = one process's with the prefix cache OFF (a restore lent, held or run home
 * restores exact); the follower mirrors restores (> 0); the leader names the levers at start and its run-end
 * lines count RBG / RBH / SNH / WST (how many arise is the load's timing: printed, not required). */
TEST(p77_follow_up_turns_with_rbg_rbh_snh_wsh_on_a_state_cut_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> swa = { "RADIANCE_LLAMA_TEST_SWA=24" };
    const std::vector<int32_t> head = prompt_ids(71, 300);
    auto plus = [&](int seed, int n) {
        std::vector<int32_t> v = head;
        for (int32_t x : prompt_ids(seed, n)) v.push_back(x);
        return v;
    };
    const std::vector<int32_t> f1 = plus(72, 40), f2 = plus(73, 100), f3 = plus(74, 12);
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(12);
        out[0] = complete(port, head, 8);   /* primes the head's snapshots */
        std::vector<std::future<void>> cl;
        cl.push_back(std::async(std::launch::async, [&] { out[1] = complete(port, prompt_ids(75, 90), 64); }));
        cl.push_back(std::async(std::launch::async, [&] { out[2] = complete(port, prompt_ids(76, 70), 64); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        /* newcomers that fill the BG lanes' inboxes (M8 lends each whole), then the follow-up turns right behind them */
        for (int k = 0; k < 4; ++k)
            cl.push_back(std::async(std::launch::async, [&, k] { out[(size_t)(8 + k)] = complete(port, prompt_ids(79 + k, 48 + 2 * k), 8); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        cl.push_back(std::async(std::launch::async, [&] { out[3] = complete(port, f1, 12); }));
        cl.push_back(std::async(std::launch::async, [&] { out[4] = complete(port, prompt_ids(77, 50), 10); }));
        cl.push_back(std::async(std::launch::async, [&] { out[5] = complete(port, f2, 12); }));
        cl.push_back(std::async(std::launch::async, [&] { out[6] = complete(port, prompt_ids(78, 56), 10); }));
        cl.push_back(std::async(std::launch::async, [&] { out[7] = complete(port, f3, 12); }));
        for (auto& f : cl) f.get();
        return out;
    };
    const std::vector<std::string> ext = { "--max-num-seqs", "12", "--max-num-batched-tokens", "64", "--max-model-len", "1024",
                                           "--checkpoint-interval", "64" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", cat(ext, { "--no-prefix-cache" }), swa));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { const char* name; std::vector<std::string> env; std::vector<std::string> args = {}; };
    const std::vector<std::string> base_env = { "RADIANCE_LLAMA_TEST_SWA=24", "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_SEG_LAYERS=1",
                                                "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0",
                                                "RADIANCE_PP_BG_LANE=2" };
    for (const Arm& a : { Arm{ "levers off", {} },
                          Arm{ "RBG 2 + LBG 2 + SNH 1 + WSH 258", { "RADIANCE_PP_BG_RESTORE=2", "RADIANCE_PP_LONG_BG=2", "RADIANCE_PP_SNAP_HEAD=1",
                                                                     "RADIANCE_PP_WAIT_STEAL=258" } },
                          Arm{ "RBG 1 + LBG 2", { "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=2" } },
                          /* tp8 loop R79: levers LBT + LBN (pp_long_bg 50) on the state cut, --prefill-interleave 8 so home chunks arm holds */
                          Arm{ "RBG 2 + LBG 50 (LBT + LBN) + SNH 1 + WSH 258, --prefill-interleave 8",
                               { "RADIANCE_PP_BG_RESTORE=2", "RADIANCE_PP_LONG_BG=50", "RADIANCE_PP_SNAP_HEAD=1", "RADIANCE_PP_WAIT_STEAL=258" },
                               { "--prefill-interleave", "8" } } }) {
        Serving sv;
        REQUIRE(sv.start("1,3", cat(cat(ext, { "--pp-lanes", "4" }), a.args), cat(base_env, a.env)));
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long rs = -1, sa = -1, wb = -1;
        if (const size_t at = flog.find("checkpoint restore(s) and "); at != std::string::npos)
            if (const size_t ls = flog.rfind("follower: ", at); ls != std::string::npos)
                std::sscanf(flog.c_str() + ls, "follower: %lld checkpoint restore(s) and %lld save(s) mirrored from the leader's steps, "
                                               "%lld window", &rs, &sa, &wb);
        auto part = [&](const char* key) {   /* the last run-end line's part from `key` to its ';' */
            const size_t at = llog.rfind(key);
            if (at == std::string::npos) return std::string("(none)");
            const size_t e = llog.find_first_of(";\n", at + 1);
            return llog.substr(at, (e == std::string::npos ? llog.size() : e) - at);
        };
        const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
        fprintf(stderr, "    W(1,3) 4 lanes BG 2, window 24, %s: %d of %zu requests differ from one process (cache off); KV copy %s; the "
                        "follower mirrored %lld restore(s), %lld save(s); %s | %s | %s | %s\n", a.name, differ, ref.size(),
                kv_equal ? "byte-equal" : "DIFFERS", rs, sa, part("lever RBG (fn4 pp_bg_restore").c_str(),
                part("lever RBH (pp_bg_restore 2").c_str(), part("lever SNH (fn4 pp_snap_head").c_str(),
                part("lever WST (fn4 pp_wait_steal").c_str());
        if (!a.args.empty()) fprintf(stderr, "    %s\n", part("; LBT (+ 16, tp8 loop R79): ").c_str());
        if (differ || !kv_equal) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 20).c_str());
        CHECK_EQ(differ, 0);
        CHECK(kv_equal);
        CHECK(rs > 0);
        if (!a.env.empty()) CHECK(llog.find("tp8 loop P67, lever RBG") != std::string::npos);
        if (a.env.size() > 2) {
            CHECK(llog.find("2 (tp8 loop P77, lever RBH)") != std::string::npos);
            CHECK(llog.find("+ 256 (tp8 loop P76, lever WSH)") != std::string::npos);
            CHECK(llog.find("held now 0") != std::string::npos || llog.find("lever RBH (pp_bg_restore 2") == std::string::npos);
        }
    }
}

/* tp8 loop P86 (lever LBA, fn4 pp_long_bg + 128 x k; PREFILL round 85): P77's Claude Code-shaped load on the state cut (the tiny llama under
 * RADIANCE_LLAMA_TEST_SWA=24, window snapshots at every 64-row chunk end, a hit restores them on BOTH nodes; 64-token steps) with a LONG
 * cold prompt (700 tokens: eleven chunks, LBG's pieces) sent right after the decoders, so short newcomers and follow-up turns (hits
 * restoring the primed head's snapshots) queue behind a long head whose chunks LBG lends or holds out of its lane's steps. Arms: LBG 2 +
 * RBG 1 (today's BEST form) and the same + LBA (130 = 2 + 128: whole rests of <= 256 rows admitted past a head refused for budget on
 * the rows LBG's walk -- run before the admission walk -- took out) at 4 lanes BG 2 W(1,3) and W(0,2), + RBH / SNH / WSH (RBG 2, SNH 1,
 * WST 258) at W(1,3), and LBA at 3 lanes BG 1 W(0,2) (129). Claims: every request = one process's tokens with the prefix cache OFF (an
 * admission LBA makes is admit_one's whole path: the piece one process plans; a restore it admits goes M8 / RBG / RBH as any newcomer:
 * rule A); the follower mirrors restores (> 0); the leader names LBA at start and its run-end line counts it (how many admissions
 * arise is the load's timing: printed; > 0 over the LBA arms required). The prompts LBA admitted are printed by size, '(restore)' for a
 * follow-up turn's (round 85: 5-8 a run over the four arms, all fresh 50-56-token newcomers -- the follow-up turns, sent right behind
 * the long head with rests of 56 / 52 rows, went in by the ordinary walk's share; a restore LBA admits takes admit_one's path as theirs). */
TEST(p86_lba_admits_short_rests_past_a_long_head_and_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> swa = { "RADIANCE_LLAMA_TEST_SWA=24" };
    const std::vector<int32_t> head = prompt_ids(86, 300), longp = prompt_ids(860, 700);
    auto plus = [&](int seed, int n) {
        std::vector<int32_t> v = head;
        for (int32_t x : prompt_ids(seed, n)) v.push_back(x);
        return v;
    };
    const std::vector<int32_t> f1 = plus(861, 56), f2 = plus(862, 100), f3 = plus(863, 52);   /* rests past the 16-row share, one 64-row piece */
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(13);
        out[0] = complete(port, head, 8);   /* primes the head's snapshots */
        std::vector<std::future<void>> cl;
        cl.push_back(std::async(std::launch::async, [&] { out[1] = complete(port, prompt_ids(864, 90), 64); }));
        cl.push_back(std::async(std::launch::async, [&] { out[2] = complete(port, prompt_ids(865, 70), 64); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        cl.push_back(std::async(std::launch::async, [&] { out[12] = complete(port, longp, 8); }));   /* the long head */
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        /* follow-up turns right behind the long head (hits restoring the primed head's snapshots: short rests LBA may admit), then
         * newcomers that fill the BG lanes' inboxes, then the rest */
        cl.push_back(std::async(std::launch::async, [&] { out[7] = complete(port, f3, 12); }));
        cl.push_back(std::async(std::launch::async, [&] { out[3] = complete(port, f1, 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        for (int k = 0; k < 4; ++k)
            cl.push_back(std::async(std::launch::async, [&, k] { out[(size_t)(8 + k)] = complete(port, prompt_ids(866 + k, 48 + 2 * k), 8); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        cl.push_back(std::async(std::launch::async, [&] { out[4] = complete(port, prompt_ids(870, 50), 10); }));
        cl.push_back(std::async(std::launch::async, [&] { out[5] = complete(port, f2, 12); }));
        cl.push_back(std::async(std::launch::async, [&] { out[6] = complete(port, prompt_ids(871, 56), 10); }));
        for (auto& f : cl) f.get();
        return out;
    };
    const std::vector<std::string> ext = { "--max-num-seqs", "12", "--max-num-batched-tokens", "64", "--max-model-len", "1024",
                                           "--checkpoint-interval", "64" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", cat(ext, { "--no-prefix-cache" }), swa));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { const char* name; int lanes; const char* cut; int bg; std::vector<std::string> env; };
    long long adm_all = 0, lba_rst_all = 0;
    for (const Arm& a : { Arm{ "LBG 2 + RBG 1", 4, "1,3", 2, { "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=2" } },
                          Arm{ "LBG 2 + LBA 256 + RBG 1", 4, "1,3", 2, { "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=130" } },
                          Arm{ "LBG 2 + LBA 256 + RBG 2 + SNH 1 + WSH 258", 4, "1,3", 2,
                               { "RADIANCE_PP_BG_RESTORE=2", "RADIANCE_PP_LONG_BG=130", "RADIANCE_PP_SNAP_HEAD=1", "RADIANCE_PP_WAIT_STEAL=258" } },
                          Arm{ "LBG 2 + LBA 256 + RBG 1", 4, "0,2", 2, { "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=130" } },
                          Arm{ "LBG 1 + LBA 256 + RBG 1", 3, "0,2", 1, { "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=129" } } }) {
        const std::vector<std::string> base_env = { "RADIANCE_LLAMA_TEST_SWA=24", "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_SEG_LAYERS=1",
                                                    "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0",
                                                    "RADIANCE_PP_BG_LANE=" + std::to_string(a.bg) };
        Serving sv;
        REQUIRE(sv.start(a.cut, cat(ext, { "--pp-lanes", std::to_string(a.lanes) }), cat(base_env, a.env)));
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long rs = -1, sa = -1, wb = -1;
        if (const size_t at = flog.find("checkpoint restore(s) and "); at != std::string::npos)
            if (const size_t ls = flog.rfind("follower: ", at); ls != std::string::npos)
                std::sscanf(flog.c_str() + ls, "follower: %lld checkpoint restore(s) and %lld save(s) mirrored from the leader's steps, "
                                               "%lld window", &rs, &sa, &wb);
        long long plans = -1, rows = -1, asks = -1, adm = -1;
        int v = 0, n = 0;
        if (const size_t q = llog.rfind("two-node pipeline: lever LBA (fn4 pp_long_bg "); q != std::string::npos)
            (void)std::sscanf(llog.c_str() + q, "two-node pipeline: lever LBA (fn4 pp_long_bg %d now = rests of <= %d rows, tp8 loop P86): %lld "
                                                "plans ran LBG's walk before the admission walk and took %lld rows out", &v, &n, &plans, &rows);
        if (const size_t q = llog.rfind("asks past a head refused for budget admitted "); q != std::string::npos) {
            const size_t b = llog.rfind("; ", q);
            if (b != std::string::npos) (void)std::sscanf(llog.c_str() + b, "; %lld asks past a head refused for budget admitted %lld", &asks, &adm);
        }
        long long lbg = -1;
        if (const size_t q = llog.rfind("; lever LBG (fn4 pp_long_bg "); q != std::string::npos) {
            int vv = 0;
            (void)std::sscanf(llog.c_str() + q, "; lever LBG (fn4 pp_long_bg %d now, tp8 loop P59b): %lld", &vv, &lbg);
        }
        const bool lba = a.env[1] != "RADIANCE_PP_LONG_BG=2";
        const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
        fprintf(stderr, "    W(%s) %d lanes BG %d, window 24, %s: %d of %zu requests differ from one process (cache off); KV copy %s; the "
                        "follower mirrored %lld restore(s), %lld save(s); LBG pieces %lld; LBA: %lld plans took %lld rows out, %lld asks, %lld "
                        "admitted\n", a.cut, a.lanes, a.bg, a.name, differ, ref.size(), kv_equal ? "byte-equal" : "DIFFERS", rs, sa, lbg, plans,
                rows, asks, adm);
        if (differ || !kv_equal) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 20).c_str());
        /* the prompts LBA admitted (their lanes lines' P86 part): size, and whether the line names a snapshot restore (a follow-up turn) */
        std::string who;
        int lba_restores = 0;
        for (size_t at = llog.find("; tp8 loop P86: admitted past"); at != std::string::npos; at = llog.find("; tp8 loop P86: admitted past", at + 1)) {
            const size_t b = llog.rfind("'s prompt of ", at);
            const size_t ls = llog.rfind('\n', at);
            const std::string line = llog.substr(ls == std::string::npos ? 0 : ls + 1, at - (ls == std::string::npos ? 0 : ls + 1));
            const bool rst = line.find("for a snapshot restore") != std::string::npos && line.find("kept home beside decode rows for a snapshot restore, 0") == std::string::npos;
            const bool lent_rst = line.find("lent to a BG lane with the restore") != std::string::npos;
            if (rst || lent_rst) ++lba_restores;
            if (b != std::string::npos) who += " " + std::to_string(std::atoi(llog.c_str() + b + 13)) + (rst || lent_rst ? "(restore)" : "");
        }
        fprintf(stderr, "      LBA admitted:%s\n", who.empty() ? " none" : who.c_str());
        if (lba && lba_restores > 0) lba_rst_all += lba_restores;
        CHECK_EQ(differ, 0);
        CHECK(kv_equal);
        CHECK(rs > 0);
        if (lba) {
            CHECK(llog.find("(tp8 loop P86, LBA): LBG's walk runs before the admission walk") != std::string::npos);   /* the start line */
            CHECK(plans >= 0);   /* the run-end line */
            CHECK(asks >= 0);
            CHECK_EQ(n, 256);
            if (adm > 0) adm_all += adm;
        } else {
            CHECK(llog.find("tp8 loop P86") == std::string::npos);   /* off: no line names it */
        }
    }
    fprintf(stderr, "    LBA admissions over the four LBA arms: %lld (follow-up turns with a snapshot restore among them: %lld)\n", adm_all, lba_rst_all);
    CHECK(adm_all > 0);
}

/* tp8 loop P70 (lever SNH, fn4 pp_snap_head = core switch 123, RADIANCE_PP_SNAP_HEAD=1 its start value; PREFILL round 76): follow-up turns
 * -- three clients, each turn's prompt = its last prompt + that reply + 16 new ids (the Claude Code shape: every turn a prefix hit) --
 * with the switch ON at BEST's lane shape (4 lanes, BG lanes 2, levers RBG + LBG 2, READY_FIRST) at the wrap-around cut W(1,3) with
 * the KV copy checked, and at 2 lanes W(0,2) (h = 0): every turn = one process's tokens, KV copies byte-equal, 0 E lines; the leader
 * names the lever at start (W(1,3)) or says there is nothing to save by part (h = 0), and its run-end line counts the snapshots saved
 * by node part. This host family has no state group (REVIEW-S6 O3: no snapshot is ever taken), so the count is 0 and the head / tail
 * split itself is checked on cards (READY 76's A/B); here the switch's other paths (the walk, the run lines, the h = 0 refusal) serve
 * one process's tokens. */
TEST(p70_snap_head_on_serves_follow_up_turns_one_process_tokens) {
    REQUIRE(world().ok);
    auto cnt = [](const std::string& s, const std::string& what) {
        size_t n = 0;
        for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + what.size())) ++n;
        return n;
    };
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(9);
        std::vector<std::future<void>> cl;
        for (int c = 0; c < 3; ++c)
            cl.push_back(std::async(std::launch::async, [&, c] {
                std::vector<int32_t> p = prompt_ids(7000 + c, 300 + 40 * c);
                for (int k = 0; k < 3; ++k) {
                    std::vector<int32_t>& o = out[(size_t)(3 * c + k)];
                    o = complete(port, p, 10 + 2 * c);
                    p.insert(p.end(), o.begin(), o.end());
                    const std::vector<int32_t> more = prompt_ids(7100 + 10 * c + k, 16);
                    p.insert(p.end(), more.begin(), more.end());
                }
            }));
        for (auto& f : cl) f.get();
        return out;
    };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "6" }));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int bg; };
    for (const Arm arm : { Arm{ 4, "1,3", 2 }, Arm{ 2, "0,2", 0 } }) {
        std::vector<std::string> env = { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                                         "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_LLAMA_PP_KVCOPY=1",
                                         "RADIANCE_PP_KV_CHECK=1", "RADIANCE_PP_SNAP_HEAD=1" };
        if (arm.bg > 0) env = cat(env, { "RADIANCE_PP_BG_LANE=" + std::to_string(arm.bg), "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=2" });
        Serving sv;
        REQUIRE(sv.start(arm.cut, { "--max-num-seqs", "6", "--pp-lanes", std::to_string(arm.lanes) }, env));
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long saved = -1;
        int now = -1;
        if (const size_t at = llog.find("lever SNH (fn4 pp_snap_head "); at != std::string::npos)
            (void)std::sscanf(llog.c_str() + at, "lever SNH (fn4 pp_snap_head %d now, tp8 loop P70): %lld", &now, &saved);
        const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
        const size_t elines = cnt(llog, "\nE ") + cnt(flog, "\nE ");
        const size_t on_line = cnt(llog, "RADIANCE_PP_SNAP_HEAD=1 (tp8 loop P70, lever SNH"),
                     h0_line = cnt(llog, "RADIANCE_PP_SNAP_HEAD=1 (tp8 loop P70) at h = 0");
        const size_t hits = cnt(llog, "I lanes: request ");
        fprintf(stderr, "    %d lanes W(%s), BG lanes %d, pp_snap_head 1: %d of %zu turns differ; KV copy %s; start line %zu / h = 0 line %zu; "
                        "run-end: pp_snap_head %d now, %lld snapshots saved by node part; lanes lines %zu; %zu E lines\n", arm.lanes, arm.cut,
                arm.bg, differ, ref.size(), kv_equal ? "byte-equal" : "DIFFERS", on_line, h0_line, now, saved, hits, elines);
        CHECK_EQ(differ, 0);
        CHECK(kv_equal);
        CHECK_EQ(elines, (size_t)0);
        CHECK_EQ(now, 1);
        CHECK_EQ(saved, 0LL);   /* no state group on this family: nothing is ever saved by part */
        CHECK_EQ(on_line, arm.cut[0] != '0' ? (size_t)1 : (size_t)0);
        CHECK_EQ(h0_line, arm.cut[0] == '0' ? (size_t)1 : (size_t)0);
        CHECK_EQ(cnt(llog, "tp8 loop P70: "), (size_t)0);   /* no lanes line claims a part save */
        if (differ || elines) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
    }
}

/* tp8 loop P34 (RADIANCE_PP_SPAN_FIRST=F with RADIANCE_PP_SPAN_SHORT): the switch acts only where the chunk geometry has a
 * checkpoint interval (a linear state, or a window under a prefix cache: sched_test lanes_span_first_* cuts DeepSeek's plan,
 * window keys and every row checked); the four-layer llama here has neither, so at 2 lanes W(0,2) / W(1,3) and 3 lanes W(0,3)
 * with F = 512 / 256 (--prefill-span 2 --checkpoint-interval 1024) the pipeline plans and serves exactly as without it --
 * one process's tokens, the same plan -- and the leader's start line names the switch. */
TEST(span_first_changes_nothing_without_a_checkpoint_interval_and_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "6", "--max-num-batched-tokens", "2112", "--max-model-len", "4096",
                                           "--prefill-span", "2", "--checkpoint-interval", "1024" };
    for (size_t n : { 3300, 1900 }) {
        const std::vector<int32_t> p = prompt_ids(77 + n, n);
        std::vector<int32_t> ref;
        {
            Serving one;
            REQUIRE(one.start("", ext, { "RADIANCE_LOG_STEPS=1" }));
            ref = complete(one.port, p, 24);
            kill(one.lead.child.pid, SIGTERM);
            CHECK_EQ(one.lead.finish(60), 0);
        }
        /* arm 0: the pipeline without the switch (its plan is the reference for the arms' plans); then the switch's arms */
        struct Arm { int lanes; const char* cut; const char* first; };
        std::vector<std::pair<int, int>> base;
        for (const Arm a : { Arm{ 2, "0,2", nullptr }, Arm{ 2, "0,2", "512" }, Arm{ 2, "1,3", "256" }, Arm{ 3, "0,3", "512" } }) {
            std::vector<std::string> ex = ext;
            ex.push_back("--pp-lanes");
            ex.push_back(std::to_string(a.lanes));
            std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_LOG_STEPS=1", "RADIANCE_PP_SPAN_SHORT=24576" });
            if (a.first) env.push_back(std::string("RADIANCE_PP_SPAN_FIRST=") + a.first);
            Serving pp;
            REQUIRE(pp.start(a.cut, ex, env));
            const std::vector<int32_t> got = complete(pp.port, p, 24);
            kill(pp.lead.child.pid, SIGTERM);
            CHECK_EQ(pp.lead.finish(60), 0);
            CHECK_EQ(pp.fol.finish(30), 0);
            const std::string llog = pp.lead.output();
            const std::vector<std::pair<int, int>> plan = chunks_of(llog);
            CHECK(!ref.empty());
            CHECK(got == ref);
            if (!a.first) {
                base = plan;
                fprintf(stderr, "    %zu-token prompt, %d lanes W(%s), SPAN_SHORT only: %zu chunks, first [0, %d), tokens %s\n", p.size(),
                        a.lanes, a.cut, plan.size(), plan.empty() ? -1 : plan.front().second, got == ref ? "identical" : "DIFFERENT");
                continue;
            }
            fprintf(stderr, "    %zu-token prompt, %d lanes W(%s), SPAN_FIRST %s: %zu chunks (without it %zu), first [0, %d), plan %s, "
                            "tokens %s\n", p.size(), a.lanes, a.cut, a.first, plan.size(), base.size(),
                    plan.empty() ? -1 : plan.front().second, plan == base ? "= without it" : "DIFFERENT",
                    got == ref ? "identical" : "DIFFERENT");
            CHECK(!base.empty());
            CHECK(plan == base);
            CHECK(llog.find("RADIANCE_PP_SPAN_FIRST, tp8 loop P34") != std::string::npos);
        }
    }
}

/* tp8 loop P7 (RADIANCE_PP_PF_TIMELINE=1 on the leader): a cold multi-chunk prompt at 2 and 3 lanes with the prefill
 * timeline on serves one process's tokens and plan, and the leader prints the prompt's timeline line once its first
 * token is in -- as many chunks as the plan has, every head after the first read from its events (the host backend's
 * events carry host stamps), nothing dropped -- and its per-chunk lines. tp8 loop P22: the follower, with the same switch,
 * prints its side -- the prompt's passes (as many as the chunks, every one read), their rows and X1 waits. */
TEST(the_prefill_timeline_names_a_cold_prompts_chunks_and_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<int32_t> p = prompt_ids(977, 1000);
    std::vector<int32_t> ref;
    std::vector<std::pair<int, int>> ref_plan;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }, { "RADIANCE_LOG_STEPS=1" }));
        ref = complete(sv.port, p, 24);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        ref_plan = chunks_of(sv.lead.output());
    }
    CHECK(ref_plan.size() >= 4);
    for (const char* lanes : { "2", "3" })
    for (const char* cut : { "0,2", "1,3" }) {
        Serving sv;
        REQUIRE(sv.start(cut, { "--max-num-seqs", "6", "--pp-lanes", lanes },
                         cat(kSplitEnv, { "RADIANCE_LOG_STEPS=1", "RADIANCE_PP_PF_TIMELINE=1" })));
        const std::vector<int32_t> got = complete(sv.port, p, 24);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output();
        CHECK(chunks_of(llog) == ref_plan);
        CHECK(!ref.empty());
        CHECK(got == ref);
        CHECK(llog.find("RADIANCE_PP_PF_TIMELINE=1 -- a lone prefill's chunks are timed") != std::string::npos);
        const size_t tl = llog.find("prefill timeline (RADIANCE_PP_PF_TIMELINE=1");
        CHECK(tl != std::string::npos);
        if (tl == std::string::npos) continue;
        const std::string line = llog.substr(tl, llog.find('\n', tl) - tl);
        char want_n[96], want_h[48];
        std::snprintf(want_n, sizeof want_n, ", %zu chunks, %zu rows;", ref_plan.size(), p.size());
        std::snprintf(want_h, sizeof want_h, "(%zu; ", ref_plan.size());
        CHECK(line.find(want_n) != std::string::npos);
        CHECK(line.find(want_h) != std::string::npos);   /* every head read */
        CHECK(line.find("events dropped 0, unread 0") != std::string::npos);
        CHECK(llog.find("prefill timeline request ") != std::string::npos);   /* the per-chunk lines */
        fprintf(stderr, "    %s lanes W(%s): tokens %s, plan %s\n    %s\n", lanes, cut, got == ref ? "identical" : "DIFFERENT",
                chunks_of(llog) == ref_plan ? "identical" : "DIFFERENT", line.c_str());
        /* tp8 loop R78: the head -> tail line, every chunk of the first 16 read (host releases and the card's head start -> tail start) */
        const size_t ht = llog.find("head -> tail (RADIANCE_PP_PF_TIMELINE=1, tp8 loop R78) chunks 0-");
        CHECK(ht != std::string::npos);
        if (ht != std::string::npos) {
            const std::string hl = llog.substr(ht, llog.find('\n', ht) - ht);
            char hwant[32];
            std::snprintf(hwant, sizeof hwant, "; %zu read): 0: ", std::min<size_t>(ref_plan.size(), 16));
            CHECK(hl.find(hwant) != std::string::npos);
            CHECK(hl.find("|-1.0|") == std::string::npos);   /* no card A -> C unread */
            fprintf(stderr, "    %s\n", hl.c_str());
        }
        /* tp8 loop P22: the follower's side -- the same switch there times the prompt's lone prefill passes (as many as the
         * plan's chunks, every one read, its rows), printed once the prompt's first decode step arrived */
        const std::string flog = sv.fol.output();
        CHECK(flog.find("follower: RADIANCE_PP_PF_TIMELINE=1 -- a lone prefill's passes are timed") != std::string::npos);
        const size_t ft = flog.find("follower prefill timeline (RADIANCE_PP_PF_TIMELINE=1");
        CHECK(ft != std::string::npos);
        if (ft == std::string::npos) continue;
        const std::string fline = flog.substr(ft, flog.find('\n', ft) - ft);
        char fwant[96], fread[48];
        std::snprintf(fwant, sizeof fwant, "prompt 1, %zu passes, %zu rows (context 0 .. %zu)", ref_plan.size(), p.size(), p.size());
        std::snprintf(fread, sizeof fread, "(%zu read;", ref_plan.size());
        CHECK(fline.find(fwant) != std::string::npos);
        CHECK(fline.find(fread) != std::string::npos);
        CHECK(fline.find("events dropped 0, unread 0") != std::string::npos);
        CHECK(flog.find("follower prefill timeline prompt 1 passes 0-") != std::string::npos);
        fprintf(stderr, "    %s\n", fline.c_str());
    }
}

/* tp8 loop P37 (RADIANCE_PP_KV_CHECK_DEFER=1 with RADIANCE_PP_KV_CHECK=N): a cold multi-chunk prompt at the wrap-around cut
 * W(1,3) with the KV copy on, at 2 and 3 lanes, N = its chunks - 1 (so a check comes due inside the prompt and 2N lies past
 * its last chunk). Without the switch the due check drains the pipeline inside the prompt and the leader says so; with it
 * the check waits for the prompt's rows to be out (a line says it was deferred, none says a drain with prompt rows) -- one
 * process's tokens and chunk plan in every arm, and every check finds the copy byte-equal (the follower's lines). */
TEST(a_kv_check_deferred_past_a_cold_prompt_keeps_one_process_tokens_and_the_kv_copy) {
    REQUIRE(world().ok);
    const std::vector<int32_t> p = prompt_ids(1039, 1000);
    std::vector<int32_t> ref;
    std::vector<std::pair<int, int>> ref_plan;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }, { "RADIANCE_LOG_STEPS=1" }));
        ref = complete(sv.port, p, 24);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        ref_plan = chunks_of(sv.lead.output());
    }
    REQUIRE(ref_plan.size() >= 4);
    const std::string every = std::to_string(ref_plan.size() - 1);
    struct Arm { const char* lanes; bool defer; };
    for (const Arm a : { Arm{ "2", false }, Arm{ "2", true }, Arm{ "3", true } }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_LOG_STEPS=1", "RADIANCE_LLAMA_PP_KVCOPY=1",
                                                        std::string("RADIANCE_PP_KV_CHECK=") + every });
        if (a.defer) env.push_back("RADIANCE_PP_KV_CHECK_DEFER=1");
        Serving sv;
        REQUIRE(sv.start("1,3", { "--max-num-seqs", "6", "--pp-lanes", a.lanes }, env));
        const std::vector<int32_t> got = complete(sv.port, p, 24);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        auto occ = [](const std::string& log, const char* tag) {
            long long n = 0;
            for (size_t at = log.find(tag); at != std::string::npos; at = log.find(tag, at + 1)) ++n;
            return n;
        };
        const long long drained = occ(llog, "drained the pipeline with prompt rows in flight");
        const long long deferred = occ(llog, "deferred while prompt rows were in flight");
        const long long eq = occ(flog, "on both nodes (");
        fprintf(stderr, "    %s lanes W(1,3), KV check every %s, defer %d: tokens %s, plan %s; checks equal %lld, due with prompt "
                        "rows in flight: drained %lld, deferred %lld\n", a.lanes, every.c_str(), a.defer ? 1 : 0,
                got == ref ? "identical" : "DIFFERENT", chunks_of(llog) == ref_plan ? "identical" : "DIFFERENT", eq, drained,
                deferred);
        CHECK(!ref.empty());
        CHECK(got == ref);
        CHECK(chunks_of(llog) == ref_plan);
        CHECK(eq >= 1);
        CHECK(flog.find("NOT the owner's bytes") == std::string::npos);
        if (a.defer) {
            CHECK(llog.find("RADIANCE_PP_KV_CHECK_DEFER=1 (tp8 loop P37)") != std::string::npos);
            CHECK(deferred >= 1);
            CHECK_EQ(drained, 0);
        } else {
            CHECK(llog.find("RADIANCE_PP_KV_CHECK_DEFER=1 (tp8 loop P37)") == std::string::npos);
            CHECK(drained >= 1);
            CHECK_EQ(deferred, 0);
        }
    }
    /* Under load (the recording: requests alone, then eight at once of different lengths = prompt rows beside decode rows
     * most rounds) with the check due every 4 trunk steps (deferred at most 4 more), at 2 lanes and at 3 lanes with a BG
     * lane: one process's recording, every check equal, and checks due with prompt rows in flight seen (deferred, or
     * drained at the bound). (At N = 1 the bound is one step: every such check drains there, as without the env.) */
    tiny::TempDir d("pp_p37");
    const std::string rec = record_single(d / "single", { "--max-num-seqs", "6" });
    REQUIRE(!rec.empty());
    struct Load { int lanes; const char* bg; };
    for (const Load a : { Load{ 2, nullptr }, Load{ 3, "RADIANCE_PP_BG_LANE=1" } }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=4", "RADIANCE_PP_KV_CHECK_DEFER=1" });
        if (a.bg) env.push_back(a.bg);
        const std::string out = d / ("load-" + std::to_string(a.lanes));
        const PipeRun pr = record_pipeline(out, "1,3", env, lane_shape(a.lanes), lane_shape(a.lanes), env);
        CHECK_EQ(pr.leader, 0);
        CHECK_EQ(pr.follower, 0);
        std::string why;
        const bool same = pr.leader == 0 && same_recording(rec, out, &why);
        long long eq = 0, dfr = 0, drn = 0;
        for (size_t at = pr.flog.find("on both nodes ("); at != std::string::npos; at = pr.flog.find("on both nodes (", at + 1)) ++eq;
        for (size_t at = pr.llog.find("deferred while prompt rows"); at != std::string::npos; at = pr.llog.find("deferred while prompt rows", at + 1)) ++dfr;
        for (size_t at = pr.llog.find("at the deferral's bound"); at != std::string::npos; at = pr.llog.find("at the deferral's bound", at + 1)) ++drn;
        fprintf(stderr, "    load, %d lanes%s W(1,3), KV check every 4 + defer: recording %s; checks equal %lld, deferred %lld, drained at "
                        "the bound %lld\n", a.lanes, a.bg ? " + BG lane" : "", same ? "identical" : why.c_str(), eq, dfr, drn);
        CHECK(same);
        CHECK(eq >= 2);
        CHECK(dfr + drn >= 1);
        CHECK(pr.flog.find("NOT the owner's bytes") == std::string::npos);
        CHECK(pr.llog.find("RADIANCE_PP_KV_CHECK_DEFER=1 (tp8 loop P37)") != std::string::npos);
    }
}

/* tp8 loop P31 (RADIANCE_SLOW_ISSUE_MS on both nodes): a cold multi-chunk prompt at 2 and 3 lanes, W(0,2) and W(1,3), with
 * every issue over the threshold (0.0001 ms, passes of >= 1 row) serves one process's tokens and plan; each node says the switch at start and
 * prints slow-issue lines (op, kernel, band, own + launch, the first-launch resolves) up to its budget of 128, the 128th
 * saying so; the leader's prefill timeline names the first chunk's and the longest chunk's head issue. RADIANCE_AQL_PRELOAD=2
 * on the host backend says it has nothing to load and changes nothing; RADIANCE_AQL_MEMSET_OWNQ=1 says itself (the AQL
 * backend's hipMemset is a card's; the host backend never takes it) and changes nothing. */
TEST(a_slow_issue_line_names_the_issues_and_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<int32_t> p = prompt_ids(1013, 1000);
    std::vector<int32_t> ref;
    std::vector<std::pair<int, int>> ref_plan;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }, { "RADIANCE_LOG_STEPS=1" }));
        ref = complete(sv.port, p, 24);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        ref_plan = chunks_of(sv.lead.output());
    }
    CHECK(ref_plan.size() >= 4);
    for (const char* lanes : { "2", "3" })
    for (const char* cut : { "0,2", "1,3" }) {
        Serving sv;
        REQUIRE(sv.start(cut, { "--max-num-seqs", "6", "--pp-lanes", lanes },
                         cat(kSplitEnv, { "RADIANCE_LOG_STEPS=1", "RADIANCE_PP_PF_TIMELINE=1", "RADIANCE_SLOW_ISSUE_MS=0.0001",
                                          "RADIANCE_SLOW_ISSUE_ROWS=1", "RADIANCE_AQL_PRELOAD=2",
                                          "RADIANCE_AQL_MEMSET_OWNQ=1" })));
        const std::vector<int32_t> got = complete(sv.port, p, 24);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        CHECK(chunks_of(llog) == ref_plan);
        CHECK(!ref.empty());
        CHECK(got == ref);
        for (const std::string* lg : { &llog, &flog }) {
            CHECK(lg->find("RADIANCE_SLOW_ISSUE_MS=0.0001 (tp8 loop P31)") != std::string::npos);
            CHECK(lg->find("RADIANCE_AQL_PRELOAD=2: not the AQL backend here; nothing to load") != std::string::npos);
            CHECK(lg->find("RADIANCE_AQL_MEMSET_OWNQ=1 (tp8 loop P31)") != std::string::npos);
            const size_t s0 = lg->find("slow issue (RADIANCE_SLOW_ISSUE_MS, tp8 loop P31): card ");
            CHECK(s0 != std::string::npos);
            if (s0 == std::string::npos) continue;
            const std::string sl = lg->substr(s0, lg->find('\n', s0) - s0);
            CHECK(sl.find(": op '") != std::string::npos);
            CHECK(sl.find(" kernel ") != std::string::npos);
            CHECK(sl.find(" ms + launch ") != std::string::npos);
            CHECK(sl.find("first-launch resolve(s)") != std::string::npos);
            if (lg == &llog) fprintf(stderr, "    %s\n", sl.c_str());
            const size_t p0 = lg->find("slow pass issue (RADIANCE_SLOW_ISSUE_MS, tp8 loop P31): card ");
            if (p0 != std::string::npos && lg == &llog)
                fprintf(stderr, "    %s\n", lg->substr(p0, lg->find('\n', p0) - p0).c_str());
            /* the budget: 128 lines, the 128th says so, none after it */
            size_t k = 0, at = 0;
            while ((at = lg->find("slow issue (RADIANCE_SLOW_ISSUE_MS", at)) != std::string::npos) { ++k; ++at; }
            CHECK_EQ(k, (size_t)128);
            CHECK(lg->find("(the 128th: no more issue lines)") != std::string::npos);
        }
        const size_t tl = llog.find("prefill timeline (RADIANCE_PP_PF_TIMELINE=1");
        CHECK(tl != std::string::npos);
        if (tl == std::string::npos) continue;
        const std::string line = llog.substr(tl, llog.find('\n', tl) - tl);
        CHECK(line.find("(the ranks' issue; the first chunk's ") != std::string::npos);
        CHECK(line.find(", the longest ") != std::string::npos);
        CHECK(line.find("events dropped 0, unread 0") != std::string::npos);
        fprintf(stderr, "    %s lanes W(%s): tokens %s, plan %s, pass lines leader %s\n    %s\n", lanes, cut,
                got == ref ? "identical" : "DIFFERENT", chunks_of(llog) == ref_plan ? "identical" : "DIFFERENT",
                llog.find("slow pass issue (RADIANCE_SLOW_ISSUE_MS") != std::string::npos ? "yes" : "none >= 10 ms",
                line.c_str());
    }
    /* the default row floor (512): this model's passes are <= 64 rows, so nothing prints, and the tokens are the same */
    {
        Serving sv;
        REQUIRE(sv.start("0,2", { "--max-num-seqs", "6", "--pp-lanes", "2" },
                         cat(kSplitEnv, { "RADIANCE_LOG_STEPS=1", "RADIANCE_SLOW_ISSUE_MS=0.0001" })));
        const std::vector<int32_t> got = complete(sv.port, p, 24);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        CHECK(got == ref);
        for (const std::string& lg : { sv.lead.output(), sv.fol.output() }) {
            CHECK(lg.find("RADIANCE_SLOW_ISSUE_MS=0.0001 (tp8 loop P31)") != std::string::npos);
            CHECK(lg.find("slow issue (RADIANCE_SLOW_ISSUE_MS") == std::string::npos);
            CHECK(lg.find("slow pass issue (RADIANCE_SLOW_ISSUE_MS") == std::string::npos);
        }
    }
}

/* tp8 dev D8 (RADIANCE_PP_NODE_IDLE=1 on both nodes): a cold multi-chunk prompt and its decode at 2 lanes, W(0,2) and
 * W(1,3), serve one process's tokens, and each node prints its node-idle line for the run at stop -- parts read from
 * their events (none dropped or unread), rank 0's receives of the other node's crossing counted (the leader's X2, the
 * follower's X1: at W(0,2) the embedding's output), parts + gaps within the wall. */
TEST(the_node_idle_line_times_both_nodes_and_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<int32_t> p = prompt_ids(978, 700);
    std::vector<int32_t> ref;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }, {}));
        ref = complete(sv.port, p, 32);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
    }
    CHECK(!ref.empty());
    for (const char* cut : { "0,2", "1,3" }) {
        Serving sv;
        REQUIRE(sv.start(cut, { "--max-num-seqs", "6", "--pp-lanes", "2" }, cat(kSplitEnv, { "RADIANCE_PP_NODE_IDLE=1" })));
        const std::vector<int32_t> got = complete(sv.port, p, 32);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        CHECK(got == ref);
        for (const auto& [log, who] : { std::pair<std::string, const char*>{ sv.lead.output(), "leader" },
                                        std::pair<std::string, const char*>{ sv.fol.output(), "follower" } }) {
            CHECK(log.find("RADIANCE_PP_NODE_IDLE=1 -- rank 0's card time") != std::string::npos);
            const std::string key = std::string("two-node pipeline, ") + who + " node idle (RADIANCE_PP_NODE_IDLE=1";
            const size_t at = log.find(key);
            CHECK(at != std::string::npos);
            if (at == std::string::npos) continue;
            const size_t run = log.find("over the run (", at);
            CHECK(run != std::string::npos);
            if (run == std::string::npos) continue;
            const std::string line = log.substr(run, log.find('\n', run) - run);
            double wall = -1, cov = -1, left = -1, part = -1, ppct = -1, wait = -1, wpct = -1, gap = -1;
            long long idles = -1, parts = -1, recvs = -1;
            const int got_n = std::sscanf(line.c_str(), "over the run (%lf s wall, %lf s covered; %lld gaps > %*s s left out, %lf s): "
                                          "in parts %lf s (%lf %%, %lld parts), of which waiting on the card for the other node's "
                                          "%*s %lf s (%lf %%, %lld receives); between parts %lf s",
                                          &wall, &cov, &idles, &left, &part, &ppct, &parts, &wait, &wpct, &recvs, &gap);
            CHECK_EQ(got_n, 11);
            CHECK(parts > 0);
            CHECK(recvs > 0);   /* the leader's X2 every tail; the follower's X1 every pass (h = 0: the embedding) */
            CHECK(wait >= 0 && wait <= part + 0.05);
            CHECK(part >= 0 && gap >= 0 && part + gap <= cov + 0.15 && cov <= wall + 0.05);
            CHECK_EQ(idles, 0);   /* one request, no pause */
            CHECK(line.find("events dropped 0, unread 0") != std::string::npos);
            fprintf(stderr, "    W(%s) %s: tokens %s\n    %s\n", cut, who, got == ref ? "identical" : "DIFFERENT", line.c_str());
            /* tp8 loop DECODE round 20: the node's VRAM line for the run, every rank's card named (four host devices) */
            const std::string vkey = std::string("two-node pipeline, ") + who + " node VRAM (RADIANCE_PP_NODE_IDLE=1): the least "
                                     "free a card had over the run, by the driver's counter: ";
            const size_t vat = log.find(vkey);
            CHECK(vat != std::string::npos);
            if (vat != std::string::npos) {
                const std::string vline = log.substr(vat, log.find('\n', vat) - vat);
                int cards = 0;
                for (size_t q = vline.find("card "); q != std::string::npos; q = vline.find("card ", q + 5)) ++cards;
                CHECK(cards >= 1);
                fprintf(stderr, "    %s\n", vline.c_str());
            }
        }
    }
}

/* (review of S6) The prefix hit across the cut with the KV copy on (RADIANCE_LLAMA_PP_KVCOPY + RADIANCE_PP_KV_CHECK=1):
 * the second request's hit reuses blocks whose copied layer the follower wrote in the first request's steps, and every
 * check over the handed-out blocks finds the copy = the owner's; and RADIANCE_PP_PREFIX_CACHE=0 (S4's rule, both nodes):
 * no hit at all, the same tokens (the chunk plan is the cache's either way). */
TEST(a_prefix_hit_with_the_kv_copy_and_the_cache_off_switch) {
    REQUIRE(world().ok);
    const std::vector<int32_t> base = prompt_ids(41, 300);
    std::vector<int32_t> longer = base;
    const std::vector<int32_t> more = prompt_ids(42, 40);
    longer.insert(longer.end(), more.begin(), more.end());
    struct Arm { const char* cut; std::vector<std::string> env; };
    const Arm arms[] = { { "", {} },
                         { "1,3", { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" } },
                         { "1,3", { "RADIANCE_PP_PREFIX_CACHE=0" } } };
    std::vector<std::vector<int32_t>> out[3];
    double hits[3] = { -1, -1, -1 };
    std::string flog[3], llog[3];
    for (int k = 0; k < 3; ++k) {
        Serving sv;
        REQUIRE(sv.start(arms[k].cut, {}, arms[k].env));
        out[k].push_back(complete(sv.port, base, 16));
        out[k].push_back(complete(sv.port, longer, 16));
        out[k].push_back(complete(sv.port, base, 8));
        hits[k] = metric(get(sv.port, "/metrics"), "radiance:attn_cached_tokens_total");
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        llog[k] = sv.lead.output();
        if (*arms[k].cut) {
            CHECK_EQ(sv.fol.finish(30), 0);
            flog[k] = sv.fol.output();
        }
    }
    fprintf(stderr, "    attention-cached prompt tokens: one process %.0f, W(1,3) + KV copy %.0f, W(1,3) cache off %.0f\n",
            hits[0], hits[1], hits[2]);
    CHECK(hits[0] > 0);
    CHECK_EQ(hits[1], hits[0]);
    CHECK_EQ(hits[2], 0.0);
    size_t eq = 0, at = 0;
    while ((at = flog[1].find("on both nodes (", at)) != std::string::npos) { ++eq; ++at; }
    fprintf(stderr, "    W(1,3) + KV copy: %zu KV-copy checks equal\n", eq);
    CHECK(eq >= 4);
    CHECK(flog[1].find("NOT the owner's bytes") == std::string::npos);
    CHECK(llog[2].find("RADIANCE_PP_PREFIX_CACHE=0") != std::string::npos);
    CHECK(flog[2].find("RADIANCE_PP_PREFIX_CACHE=0") != std::string::npos);
    for (int k = 1; k < 3; ++k) {
        REQUIRE_EQ(out[k].size(), out[0].size());
        for (size_t i = 0; i < out[0].size(); ++i) {
            CHECK(!out[0][i].empty());
            if (out[k][i] != out[0][i]) fprintf(stderr, "    arm %d request %zu: the pipeline's tokens differ\n", k, i);
            CHECK(out[k][i] == out[0][i]);
        }
    }
}

/* ------------------------------------------------------------------ tp8 dev 1a */
/* RADIANCE_PP_FOLLOWER_EMBED=1: at W(0, t) the follower looks the step's embedding up itself (the same op over the same
 * table) and the leader's head part issues neither the lookup nor X1. Tokens at one, two and three lanes, alone and
 * beside other requests, and the KL recordings at two and three lanes, are one process's; the follower never takes an
 * X1 (no "mid" stamp: those start at X1's arrival); at W(1,3) X1 is layer 0's residual and the setting is not taken. */
TEST(the_followers_own_embedding_serves_and_records_what_one_process_does) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_fe");
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "6" }));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; };
    for (const Arm a : { Arm{ 1, "0,2" }, Arm{ 2, "0,2" }, Arm{ 3, "0,2" }, Arm{ 2, "0,3" }, Arm{ 2, "1,3" } }) {
        const std::string prefix = d / ("st-" + std::to_string(a.lanes) + "-" + a.cut);
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_FOLLOWER_EMBED=1");
        env.push_back("RADIANCE_PP_STAMPS=" + prefix);
        Serving pp;
        REQUIRE(pp.start(a.cut, lane_shape(a.lanes), env));
        const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        const bool h0 = a.cut[0] == '0';
        size_t mids = 0, heads = 0;
        {
            std::istringstream in(tiny::read_text(prefix + ".follower"));
            std::string line;
            while (std::getline(in, line)) mids += line.rfind("mid ", 0) == 0;
            std::istringstream il(tiny::read_text(prefix + ".leader"));
            while (std::getline(il, line)) heads += line.rfind("head ", 0) == 0;
        }
        fprintf(stderr, "    follower embeds, %d lane(s) W(%s): %d of %zu prompts differ; leader head parts %zu, follower "
                        "passes from an X1 %zu; pieces lent %lld\n", a.lanes, a.cut, differ, ref.size(), heads, mids,
                log_count(llog, "newcomer split: "));
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
        if (h0) {
            CHECK(llog.find("RADIANCE_PP_FOLLOWER_EMBED=1 -- the follower looks") != std::string::npos);
            CHECK(flog.find("RADIANCE_PP_FOLLOWER_EMBED=1 -- the follower looks") != std::string::npos);
            CHECK_EQ(mids, (size_t)0);     /* the follower never started from an X1 */
            if (a.lanes > 1) CHECK(heads > 0);
        } else {
            CHECK(llog.find("RADIANCE_PP_FOLLOWER_EMBED=1 is not taken at W(1,3)") != std::string::npos);
            CHECK(mids > 0);
        }
    }
    /* the KL recordings (every scored position's log-probabilities) */
    const std::string rec = record_single(d / "single", { "--max-num-seqs", "6" });
    REQUIRE(!rec.empty());
    for (const int lanes : { 1, 2, 3 }) {
        const std::string out = d / ("pp-" + std::to_string(lanes));
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_FOLLOWER_EMBED=1");
        const PipeRun pr = record_pipeline(out, "0,2", env, lane_shape(lanes), lane_shape(lanes), env);
        if (pr.leader != 0 || pr.follower != 0)
            fprintf(stderr, "    %d lanes: leader %d, follower %d\n    leader:\n%s\n    follower:\n%s\n", lanes, pr.leader,
                    pr.follower, tail(pr.llog).c_str(), tail(pr.flog).c_str());
        CHECK_EQ(pr.leader, 0);
        CHECK_EQ(pr.follower, 0);
        std::string why;
        const bool same = pr.leader == 0 && same_recording(rec, out, &why);
        fprintf(stderr, "    follower embeds, %d lane(s) W(0,2): recording %s; pieces lent %lld\n", lanes,
                same ? "identical" : why.c_str(), log_count(pr.llog, "newcomer split: "));
        CHECK(same);
    }
}

/* ------------------------------------------------------------------ tp8 dev 1b */
/* RADIANCE_PP_TAIL_AHEAD=1 with the follower's own embedding: a lane step's model part goes out before the lane ahead of
 * it is collected, its sampler and drafter after that commit. Tokens at two and three lanes at W(0,2) / W(0,3), alone and
 * beside other requests, and the KL recordings at two and three lanes, are one process's; the leader counts the parts
 * issued ahead. Without RADIANCE_PP_FOLLOWER_EMBED=1, or at W(1,3), the setting is not taken. */
TEST(tails_issued_ahead_serve_and_record_what_one_process_does) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_ta");
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "6" }));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; bool fe; };
    for (const Arm a : { Arm{ 2, "0,2", true }, Arm{ 3, "0,2", true }, Arm{ 2, "0,3", true }, Arm{ 2, "1,3", true },
                         Arm{ 2, "0,2", false } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_TAIL_AHEAD=1");
        if (a.fe) env.push_back("RADIANCE_PP_FOLLOWER_EMBED=1");
        Serving pp;
        REQUIRE(pp.start(a.cut, lane_shape(a.lanes), env));
        const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        const bool taken = a.fe && a.cut[0] == '0';
        const long long ahead = log_count(llog, "two-node pipeline: ");   /* the last such line: the count below */
        const size_t at = llog.rfind(" lane steps' model parts were issued ahead");
        long long n_ahead = -1;
        if (at != std::string::npos) {
            const size_t b = llog.rfind("two-node pipeline: ", at);
            n_ahead = b == std::string::npos ? -1 : std::atoll(llog.c_str() + b + 19);
        }
        (void)ahead;
        fprintf(stderr, "    tail ahead, %d lane(s) W(%s)%s: %d of %zu prompts differ; model parts issued ahead %lld; "
                        "pieces lent %lld\n", a.lanes, a.cut, a.fe ? " + follower embeds" : "", differ, ref.size(), n_ahead,
                log_count(llog, "newcomer split: "));
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
        if (taken) {
            CHECK(llog.find("RADIANCE_PP_TAIL_AHEAD=1 -- a lane step's model part") != std::string::npos);
            CHECK(n_ahead > 0);
        } else {
            CHECK(llog.find("RADIANCE_PP_TAIL_AHEAD=1 is not taken") != std::string::npos);
            CHECK_EQ(n_ahead, -1ll);
        }
    }
    const std::string rec = record_single(d / "single", { "--max-num-seqs", "6" });
    REQUIRE(!rec.empty());
    for (const int lanes : { 2, 3 }) {
        const std::string out = d / ("pp-" + std::to_string(lanes));
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_FOLLOWER_EMBED=1");
        env.push_back("RADIANCE_PP_TAIL_AHEAD=1");
        const PipeRun pr = record_pipeline(out, "0,2", env, lane_shape(lanes), lane_shape(lanes), env);
        if (pr.leader != 0 || pr.follower != 0)
            fprintf(stderr, "    %d lanes: leader %d, follower %d\n    leader:\n%s\n    follower:\n%s\n", lanes, pr.leader,
                    pr.follower, tail(pr.llog).c_str(), tail(pr.flog).c_str());
        CHECK_EQ(pr.leader, 0);
        CHECK_EQ(pr.follower, 0);
        std::string why;
        const bool same = pr.leader == 0 && same_recording(rec, out, &why);
        fprintf(stderr, "    tail ahead + follower embeds, %d lane(s) W(0,2): recording %s; pieces lent %lld\n", lanes,
                same ? "identical" : why.c_str(), log_count(pr.llog, "newcomer split: "));
        CHECK(same);
        CHECK(pr.llog.find("lane steps' model parts were issued ahead") != std::string::npos);
    }
}

/* ------------------------------------------------------------------ tp8 dev D7 */
/* RADIANCE_PP_DECODE_FIRST=1: each planning round puts the lanes with decode rows alone before those with prompt rows. Tokens
 * at two and three lanes (alone, every lane in turn, and beside other requests, newcomers' chunks lent), with and without the
 * follower's own embedding + tails ahead, and the KL recordings at two and three lanes are one process's; the leader counts
 * the rounds it reordered. */
TEST(decode_lanes_first_serve_and_record_what_one_process_does) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_df");
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "6" }));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; bool ta; };
    for (const Arm a : { Arm{ 2, "0,2", false }, Arm{ 3, "0,2", false }, Arm{ 2, "1,3", false }, Arm{ 2, "0,2", true },
                         Arm{ 3, "0,3", true } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_DECODE_FIRST=1");
        if (a.ta) {
            env.push_back("RADIANCE_PP_FOLLOWER_EMBED=1");
            env.push_back("RADIANCE_PP_TAIL_AHEAD=1");
        }
        Serving pp;
        REQUIRE(pp.start(a.cut, lane_shape(a.lanes), env));
        const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long rounds = -1;
        if (const size_t at = llog.rfind(" planning rounds put a decode lane"); at != std::string::npos) {
            const size_t b = llog.rfind("two-node pipeline: ", at);
            rounds = b == std::string::npos ? -1 : std::atoll(llog.c_str() + b + 19);
        }
        const long long held = log_count(llog, "lane with prompt rows, ");
        fprintf(stderr, "    decode first, %d lane(s) W(%s)%s: %d of %zu prompts differ; rounds reordered %lld, prompt lanes held %lld; "
                        "pieces lent %lld\n", a.lanes, a.cut, a.ta ? " + follower embeds + tails ahead" : "", differ, ref.size(),
                rounds, held, log_count(llog, "newcomer split: "));
        CHECK(held > 0);
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
        CHECK(llog.find("RADIANCE_PP_DECODE_FIRST=1 -- each round plans") != std::string::npos);
        CHECK(rounds > 0);
    }
    const std::string rec = record_single(d / "single", { "--max-num-seqs", "6" });
    REQUIRE(!rec.empty());
    for (const int lanes : { 2, 3 }) {
        const std::string out = d / ("pp-" + std::to_string(lanes));
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_DECODE_FIRST=1");
        const PipeRun pr = record_pipeline(out, "0,2", env, lane_shape(lanes), lane_shape(lanes), env);
        CHECK_EQ(pr.leader, 0);
        CHECK_EQ(pr.follower, 0);
        std::string why;
        const bool same = pr.leader == 0 && same_recording(rec, out, &why);
        fprintf(stderr, "    decode first, %d lane(s) W(0,2): recording %s; pieces lent %lld\n", lanes,
                same ? "identical" : why.c_str(), log_count(pr.llog, "newcomer split: "));
        CHECK(same);
    }
}

/* ------------------------------------------------------------------ tp8 dev M4 */
/* RADIANCE_PP_SEG_LAYERS=1 (the follower's passes of >= RADIANCE_PP_SEG_ROWS rows in one-layer segments, each boundary's stream
 * saved and restored on its rank through the stage ops' loop mode, other lanes' passes between the segments) with
 * RADIANCE_PP_READY_FIRST=1 (the leader takes a later lane's landed tail before a long pass's): tokens at two and three lanes
 * and the KL recordings are one process's; the follower counts its split passes and the passes it ran between segments
 * (RADIANCE_PP_SEG_TEST_WAIT_MS holds each gap open long enough for another lane's frame to arrive on the host backend). */
TEST(follower_segments_serve_and_record_what_one_process_does) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_seg");
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "6" }));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    const std::vector<std::string> seg_env = { "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1" };
    /* the follower's last "N passes ran in M segments, K other passes between their segments, H held" line */
    auto seg_count = [](const std::string& log, const char* what) {
        const size_t at = log.rfind(" passes ran in ");
        if (at == std::string::npos) return -1ll;
        const size_t b = log.rfind("follower: ", at);
        if (b == std::string::npos) return -1ll;
        long long p = -1, n = -1, k = -1, h = -1;
        if (std::sscanf(log.c_str() + b, "follower: %lld passes ran in %lld segments, %lld other passes between their "
                                         "segments, %lld held", &p, &n, &k, &h) != 4) return -1ll;
        const std::string w(what);
        return w == "passes" ? p : w == " segments" ? n : w == " other passes between" ? k : h;
    };
    auto rf_taken = [](const std::string& log) {
        const size_t at = log.rfind(" lane steps' tails went before an older long pass");
        if (at == std::string::npos) return -1ll;
        const size_t b = log.rfind("two-node pipeline: ", at);
        return b == std::string::npos ? -1ll : std::atoll(log.c_str() + b + 19);
    };
    struct Arm { int lanes; const char* cut; bool fe; };
    long long between_all = 0;
    for (const Arm a : { Arm{ 2, "0,2", false }, Arm{ 3, "0,3", false }, Arm{ 2, "1,3", false }, Arm{ 2, "0,2", true },
                         Arm{ 3, "1,3", true } }) {
        std::vector<std::string> env = kSplitEnv;
        env.insert(env.end(), seg_env.begin(), seg_env.end());
        if (a.fe) env.push_back("RADIANCE_PP_FOLLOWER_EMBED=1");
        Serving pp;
        REQUIRE(pp.start(a.cut, lane_shape(a.lanes), env));
        const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        const long long passes = seg_count(flog, "passes"), parts = seg_count(flog, " segments"),
                        between = seg_count(flog, " other passes between");
        between_all += std::max(0ll, between);
        fprintf(stderr, "    segments, %d lane(s) W(%s)%s: %d of %zu prompts differ; %lld passes in %lld segments, %lld passes "
                        "between; ready-first %lld; pieces lent %lld\n", a.lanes, a.cut, a.fe ? " + follower embeds" : "",
                differ, ref.size(), passes, parts, between, rf_taken(llog),
                log_count(llog, "newcomer split: "));
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(flog.find("run in layer segments at the boundaries") != std::string::npos);
        CHECK(flog.find("rows with decode rows (MIXED; RADIANCE_PP_SEG_PREFILL=1") != std::string::npos);
        CHECK(passes > 0);
        CHECK(parts >= 2 * passes);
        CHECK(llog.find("RADIANCE_PP_READY_FIRST=1 -- a later lane step's tail") != std::string::npos);
        CHECK(llog.find("waits for a first X2 (RADIANCE_PP_READY_FIRST=1)") != std::string::npos);
    }
    CHECK(between_all > 0);
    const std::string rec = record_single(d / "single", { "--max-num-seqs", "6" });
    REQUIRE(!rec.empty());
    for (const Arm a : { Arm{ 2, "0,2", false }, Arm{ 3, "0,3", false }, Arm{ 2, "1,3", false } }) {
        const std::string out = d / ("pp-" + std::to_string(a.lanes) + "-" + std::string(a.cut).replace(1, 1, "-"));
        std::vector<std::string> env = kSplitEnv;
        env.insert(env.end(), seg_env.begin(), seg_env.end());
        env.push_back("RADIANCE_PP_SEG_PREFILL=1");   /* the corpus runs alone: its lone prefill chunks in segments too */
        const PipeRun pr = record_pipeline(out, a.cut, env, lane_shape(a.lanes), lane_shape(a.lanes), env);
        if (pr.leader != 0 || pr.follower != 0)
            fprintf(stderr, "    leader %d, follower %d\n    leader:\n%s\n    follower:\n%s\n", pr.leader, pr.follower,
                    tail(pr.llog).c_str(), tail(pr.flog).c_str());
        CHECK_EQ(pr.leader, 0);
        CHECK_EQ(pr.follower, 0);
        std::string why;
        const bool same = pr.leader == 0 && same_recording(rec, out, &why);
        fprintf(stderr, "    segments, %d lane(s) W(%s): recording %s; follower passes in segments %lld, between %lld\n",
                a.lanes, a.cut, same ? "identical" : why.c_str(), seg_count(pr.flog, "passes"),
                seg_count(pr.flog, " other passes between"));
        CHECK(same);
        CHECK(seg_count(pr.flog, "passes") > 0);
    }
}

/* ------------------------------------------------------------------ tp8 dev M5b */
/* RADIANCE_PP_LEND_MIXED=2: a newcomer planned whole beside running decoders is cut at the 512-grid point nearest its middle and
 * its rest lent to the other lane; every request's tokens are one process's (the host backend's kernels are chunking-invariant
 * on this model, so this checks the split's plumbing: the shrunk home entry, the lent token piece, the commit) at 2 / 3 lanes. */
std::vector<std::vector<int32_t>> split_set(int port) {
    std::vector<std::future<std::vector<int32_t>>> f;
    for (uint64_t s : { 41, 42, 43, 44 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 12), 200); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    for (uint64_t s : { 51, 52, 53 }) {
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 680 + 40 * (s - 51)), 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    std::vector<std::vector<int32_t>> out;
    for (auto& x : f) out.push_back(x.get());
    return out;
}

TEST(lend_split_newcomers_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "6", "--max-num-batched-tokens", "1040", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    for (const int lanes : { 2, 3 }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_LEND_MIXED=2");
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(lanes));
        Serving pp;
        REQUIRE(pp.start("0,2", ex, env));
        const std::vector<std::vector<int32_t>> got = split_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long split = -1;
        if (const size_t at = llog.rfind(" newcomers split on the 512 grid beside decode rows"); at != std::string::npos) {
            const size_t b = llog.rfind("; ", at);
            split = std::atoll(llog.c_str() + b + 2);
        }
        fprintf(stderr, "    lend split, %d lanes W(0,2): %d of %zu requests differ; newcomers split %lld, pieces lent %lld\n", lanes,
                differ, ref.size(), split, log_count(llog, "newcomer split: "));
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
        CHECK(llog.find("(RADIANCE_PP_LEND_MIXED=2, tp8 dev M5b)") != std::string::npos);
        CHECK(split > 0);
    }
}

RAD_TEST_MAIN()

/* tp8 loop P10 (RADIANCE_PP_SEND_ASYNC=N, both nodes): a payload of >= N rows is packed into the node's staging buffer
 * on the pass's stream and published from the side stream (the host backend: a helper thread, so the head's pass ends
 * before its X1 is in the ring and the next pass starts at once); passes of >= N rows are issued live. A cold
 * multi-chunk prompt at 2 / 3 lanes serves one process's tokens and chunk plan, the mixed lane set (newcomers beside
 * decoders) one process's tokens, at W(0,2) / W(1,3); the stop lines count the side-stream payloads on both nodes; with
 * the switch off nothing is said. (The tiny model's chunks are ~64 rows: N = 32 here; the cards take N = 2048.) */
TEST(async_crossings_serve_one_process_tokens_and_plan) {
    REQUIRE(world().ok);
    const std::vector<int32_t> p = prompt_ids(1313, 1000);
    std::vector<int32_t> ref;
    std::vector<std::pair<int, int>> ref_plan;
    std::vector<std::vector<int32_t>> ref_set;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }, { "RADIANCE_LOG_STEPS=1" }));
        ref = complete(sv.port, p, 24);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        ref_plan = chunks_of(sv.lead.output());
    }
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }));
        ref_set = lane_set(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
    }
    CHECK(ref_plan.size() >= 4);
    /* "RADIANCE_PP_SEND_ASYNC=32 -- A of this node's B X1 payloads crossed from the side stream" */
    auto async_of = [](const std::string& log, long long* all) {
        const size_t at = log.rfind("payloads crossed from the side stream");
        if (at == std::string::npos) return -1ll;
        const size_t b = log.rfind(" -- ", at);
        long long a = -1, n = -1;
        if (b == std::string::npos || std::sscanf(log.c_str() + b, " -- %lld of this node's %lld", &a, &n) != 2) return -1ll;
        if (all) *all = n;
        return a;
    };
    /* tp8 loop P10b: "RADIANCE_PP_RECV_ASYNC=32 -- A of this node's B X1 receives (all ranks) came through" */
    auto recv_of = [](const std::string& log) {
        const size_t at = log.rfind("receives (all ranks) came through the staging buffers");
        if (at == std::string::npos) return -1ll;
        const size_t b = log.rfind(" -- ", at);
        long long a = -1, n = -1;
        if (b == std::string::npos || std::sscanf(log.c_str() + b, " -- %lld of this node's %lld", &a, &n) != 2) return -1ll;
        return a;
    };
    struct Arm { const char* lanes; const char* cut; bool send, recv; };
    for (const Arm a : { Arm{ "2", "0,2", true, false }, Arm{ "2", "1,3", true, true }, Arm{ "3", "1,3", false, true },
                         Arm{ "3", "0,3", true, true } }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_LOG_STEPS=1" });
        if (a.send) env.push_back("RADIANCE_PP_SEND_ASYNC=32");
        if (a.recv) env.push_back("RADIANCE_PP_RECV_ASYNC=32");
        const std::vector<std::string> shape = { "--max-num-seqs", "6", "--pp-lanes", a.lanes };
        std::vector<int32_t> got;
        long long lall = 0, fall = 0, la = -1, fa = -1, lr = -1, fr = -1;
        bool plan_ok = false;
        {
            Serving sv;
            REQUIRE(sv.start(a.cut, shape, env));
            got = complete(sv.port, p, 24);
            kill(sv.lead.child.pid, SIGTERM);
            CHECK_EQ(sv.lead.finish(60), 0);
            CHECK_EQ(sv.fol.finish(30), 0);
            const std::string llog = sv.lead.output(), flog = sv.fol.output();
            plan_ok = chunks_of(llog) == ref_plan;
            la = async_of(llog, &lall);
            fa = async_of(flog, &fall);
            lr = recv_of(llog);
            fr = recv_of(flog);
            CHECK((llog.find("RADIANCE_PP_SEND_ASYNC=32 -- a X1 payload of >= 32 rows") != std::string::npos) == a.send);
            CHECK((flog.find("RADIANCE_PP_SEND_ASYNC=32 -- a X2 payload of >= 32 rows") != std::string::npos) == a.send);
            CHECK((llog.find("RADIANCE_PP_RECV_ASYNC=32 -- a X2 payload of >= 32 rows") != std::string::npos) == a.recv);
            CHECK((flog.find("RADIANCE_PP_RECV_ASYNC=32 -- a X1 payload of >= 32 rows") != std::string::npos) == a.recv);
            if (got != ref || !plan_ok) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(),
                                                tail(flog, 30).c_str());
        }
        int differ = -1;
        long long sla = -1, slall = 0;
        {
            Serving sv;
            REQUIRE(sv.start(a.cut, shape, env));
            const std::vector<std::vector<int32_t>> got_set = lane_set(sv.port);
            kill(sv.lead.child.pid, SIGTERM);
            CHECK_EQ(sv.lead.finish(60), 0);
            CHECK_EQ(sv.fol.finish(30), 0);
            REQUIRE_EQ(ref_set.size(), got_set.size());
            differ = 0;
            for (size_t i = 0; i < ref_set.size(); ++i) {
                CHECK(!ref_set[i].empty());
                if (ref_set[i] != got_set[i]) ++differ;
            }
            sla = async_of(sv.lead.output(), &slall);
        }
        fprintf(stderr, "    async crossings (send %d, receive %d), %s lanes W(%s): cold tokens %s, plan %s (%zu chunks); "
                        "leader X1 %lld of %lld from the side stream, follower X2 %lld of %lld; receives through staging: "
                        "follower %lld, leader %lld; lane set %d of %zu differ, X1 %lld of %lld async\n", a.send, a.recv,
                a.lanes, a.cut, got == ref ? "identical" : "DIFFERENT", plan_ok ? "identical" : "DIFFERENT", ref_plan.size(),
                la, lall, fa, fall, fr, lr, differ, ref_set.size(), sla, slall);
        CHECK(!ref.empty());
        CHECK(got == ref);
        CHECK(plan_ok);
        CHECK_EQ(differ, 0);
        if (a.send) {
            CHECK(la > 0);          /* the cold prompt's chunks of >= 32 rows */
            CHECK(la < lall);       /* the decode steps' small payloads on the pass's stream */
            CHECK(fa >= 0);
            CHECK(sla > 0);
        }
        if (a.recv) {
            CHECK(fr > 0);          /* X1 of the cold prompt's chunks, every follower rank */
            CHECK(lr >= 0);
        }
    }
    {   /* off: no line, nothing from a side stream */
        Serving sv;
        REQUIRE(sv.start("1,3", kLanes2, kSplitEnv));
        const std::vector<int32_t> got = complete(sv.port, p, 24);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        CHECK(got == ref);
        CHECK(sv.lead.output().find("RADIANCE_PP_SEND_ASYNC") == std::string::npos);
    }
}

/* tp8 loop P46 (RADIANCE_PP_SEND_ASH=N, both nodes; fn4 pp_send_ash): every rank's staging buffer for its share of a row-sharded
 * payload (the budget keeps it), the send rings name them, passes of >= N rows are issued live, and the switch turns the path
 * on / off between steps on both nodes. The tiny model's crossings are not row-sharded (deepseek41's SP passes are) and one rank
 * a node sends no share, so here the plumbing is what is proven: a cold multi-chunk prompt at 2 lanes W(1,3) serves one
 * process's tokens and chunk plan with the env, after POSTing pp_send_ash 0, and after 1 again; both nodes say the start line
 * and the stop line (0 shares: none row-sharded); without the env 1 is refused naming it and nothing is said.
 * (The sharded share's bytes through the staging buffer: ref_test op_stage_send_row_shards_through_rank_staging_world4.) */
TEST(p46_send_ash_staging_and_switch_serve_one_process_tokens_and_plan) {
    REQUIRE(world().ok);
    const std::vector<int32_t> p = prompt_ids(4646, 1000);
    std::vector<int32_t> ref;
    std::vector<std::pair<int, int>> ref_plan;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }, { "RADIANCE_LOG_STEPS=1" }));
        ref = complete(sv.port, p, 24);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        ref_plan = chunks_of(sv.lead.output());
    }
    CHECK(ref_plan.size() >= 4);
    auto post = [](int port, int v, int want, const char* named) {
        std::string out;
        Call c;
        const int st = c.send(port, "/admin/fn4", json{ { "pp_send_ash", v } }.dump()) ? c.read(&out) : -1;
        CHECK_EQ(st, want);
        if (named) CHECK(out.find(named) != std::string::npos);
        if (st != want) fprintf(stderr, "    POST pp_send_ash %d: %d %s\n", v, st, out.c_str());
    };
    {
        Serving sv;
        REQUIRE(sv.start("1,3", kLanes2, { "RADIANCE_LOG_STEPS=1", "RADIANCE_PP_SEND_ASH=32" }));
        const std::vector<int32_t> a = complete(sv.port, p, 24);
        post(sv.port, 0, 200, nullptr);
        const std::vector<int32_t> b = complete(sv.port, p, 24);
        post(sv.port, 1, 200, nullptr);
        const std::vector<int32_t> c = complete(sv.port, p, 24);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        const std::vector<std::pair<int, int>> plan = chunks_of(llog);
        const bool plan_ok = plan.size() >= ref_plan.size() && std::equal(ref_plan.begin(), ref_plan.end(), plan.begin());
        const bool ls = llog.find("RADIANCE_PP_SEND_ASH=32 -- a row-sharded X1 payload of >= 32 rows") != std::string::npos;
        const bool fs = flog.find("RADIANCE_PP_SEND_ASH=32 -- a row-sharded X2 payload of >= 32 rows") != std::string::npos;
        const bool le = llog.find("shares from the side streams by rank 0, 0 share(s) over the staging buffer") != std::string::npos;
        const bool fe = flog.find("shares from the side streams by rank 0, 0 share(s) over the staging buffer") != std::string::npos;
        const bool l01 = llog.find("fn4 pp_send_ash 1 -> 0 on this node's send rings") != std::string::npos &&
                         llog.find("fn4 pp_send_ash 0 -> 1 on this node's send rings") != std::string::npos;
        const bool f01 = flog.find("fn4 pp_send_ash 1 -> 0 on this node's send rings") != std::string::npos &&
                         flog.find("fn4 pp_send_ash 0 -> 1 on this node's send rings") != std::string::npos;
        fprintf(stderr, "    RADIANCE_PP_SEND_ASH=32, 2 lanes W(1,3): tokens %s / %s / %s (env, switch 0, switch 1), plan %s (%zu chunks); "
                        "start lines leader %d follower %d, stop lines %d / %d, switch lines %d / %d\n",
                a == ref ? "identical" : "DIFFERENT", b == ref ? "identical" : "DIFFERENT", c == ref ? "identical" : "DIFFERENT",
                plan_ok ? "identical" : "DIFFERENT", ref_plan.size(), ls, fs, le, fe, l01, f01);
        if (a != ref || !plan_ok || !ls || !fs || !le || !fe)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(!ref.empty());
        CHECK(a == ref);
        CHECK(b == ref);
        CHECK(c == ref);
        CHECK(plan_ok);
        CHECK(ls);
        CHECK(fs);
        CHECK(le);
        CHECK(fe);
        CHECK(l01);
        CHECK(f01);
    }
    {   /* without the env: 1 refused by name, 0 taken; no line */
        Serving sv;
        REQUIRE(sv.start("1,3", kLanes2));
        post(sv.port, 1, 400, "RADIANCE_PP_SEND_ASH=N");
        post(sv.port, 0, 200, nullptr);
        CHECK(complete(sv.port, p, 24) == ref);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        /* (the refusal names the env in the leader's log; the start / stop lines are absent) */
        CHECK(sv.lead.output().find("a row-sharded X1 payload") == std::string::npos);
        CHECK(sv.lead.output().find("shares from the side streams") == std::string::npos);
        CHECK(sv.fol.output().find("RADIANCE_PP_SEND_ASH") == std::string::npos);
    }
}

/* tp8 loop W1s (fn4 aql_waitk = switch 106, lever WAITK in process): POSTed to the leader between requests, the switch reaches BOTH
 * nodes (each applies it to its own AQL waits: a follower switch) and a cold multi-chunk prompt at 2 lanes W(1,3) serves one
 * process's tokens and chunk plan at 1, 2 and 0 again; 3 is refused by name. The host backend issues no AQL packet, so here the
 * switch's path is what is proven; the wait kernel's ordering is device_test's card cases (RAD_TEST_FILTER=waitk), its effect a
 * card start's arm. */
TEST(w1s_aql_waitk_reaches_both_nodes_and_serves_one_process_tokens_and_plan) {
    REQUIRE(world().ok);
    /* three different cold prompts (no prefix hit between them), one a switch value */
    std::vector<std::vector<int32_t>> ps, ref;
    for (int k = 0; k < 3; ++k) ps.push_back(prompt_ids(1061 + 7 * k, 1000));
    std::vector<std::pair<int, int>> ref_plan;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }, { "RADIANCE_LOG_STEPS=1" }));
        for (const std::vector<int32_t>& p : ps) ref.push_back(complete(sv.port, p, 24));
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        ref_plan = chunks_of(sv.lead.output());
    }
    CHECK(ref_plan.size() >= 4);   /* (position pairs, sorted and unique over the three: chunks_of) */
    auto post = [](int port, int v, int want) {
        std::string out;
        Call c;
        const int st = c.send(port, "/admin/fn4", json{ { "aql_waitk", v } }.dump()) ? c.read(&out) : -1;
        CHECK_EQ(st, want);
        if (want == 400) CHECK(out.find("aql_waitk takes 0") != std::string::npos);
        if (st != want) fprintf(stderr, "    POST aql_waitk %d: %d %s\n", v, st, out.c_str());
    };
    Serving sv;
    REQUIRE(sv.start("1,3", kLanes2, { "RADIANCE_LOG_STEPS=1" }));
    std::vector<std::vector<int32_t>> got;
    const int vals[3] = { 1, 2, 0 };
    for (int k = 0; k < 3; ++k) {
        post(sv.port, vals[k], 200);
        got.push_back(complete(sv.port, ps[(size_t)k], 24));
    }
    post(sv.port, 4, 400);   /* DRAFTER round 64: 3 = 2 + lever CBL is taken */
    kill(sv.lead.child.pid, SIGTERM);
    CHECK_EQ(sv.lead.finish(60), 0);
    CHECK_EQ(sv.fol.finish(30), 0);
    const std::string llog = sv.lead.output(), flog = sv.fol.output();
    const std::vector<std::pair<int, int>> plan = chunks_of(llog);
    /* the three requests plan one process's chunks */
    const bool plan_ok = plan == ref_plan;
    int lsw = 0, fsw = 0;
    for (const char* w : { "aql_waitk=1", "aql_waitk=2", "aql_waitk=0" }) {
        const std::string line = std::string("fn4: switches ") + w + " applied at step ";
        lsw += llog.find(line) != std::string::npos;
        fsw += flog.find(line) != std::string::npos;
    }
    fprintf(stderr, "    fn4 aql_waitk 1 / 2 / 0, 2 lanes W(1,3): tokens %s / %s / %s, plan %s (%zu chunks one process, %zu here); "
                    "switch lines leader %d / 3, follower %d / 3\n",
            got[0] == ref[0] ? "identical" : "DIFFERENT", got[1] == ref[1] ? "identical" : "DIFFERENT",
            got[2] == ref[2] ? "identical" : "DIFFERENT", plan_ok ? "identical" : "DIFFERENT", ref_plan.size(), plan.size(), lsw, fsw);
    if (!plan_ok || lsw != 3 || fsw != 3)
        fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
    for (int k = 0; k < 3; ++k) {
        CHECK(!ref[(size_t)k].empty());
        CHECK(got[(size_t)k] == ref[(size_t)k]);
    }
    CHECK(plan_ok);
    CHECK_EQ(lsw, 3);
    CHECK_EQ(fsw, 3);
}

/* tp8 loop IKc (PREFILL round 43) for DECODE W3s (fn4 aql_ika = switch 107, lever IKA in process): with RADIANCE_AQL_IKA=1 at start
 * on both nodes (the switch's 1 needs it; it starts at 1), POSTed to the leader between requests, 0 / 1 / 0 reach BOTH nodes (each
 * applies it to its own played packets: a follower switch) and a cold multi-chunk prompt at 2 lanes W(1,3) serves one process's tokens
 * and chunk plan at each; 3 is refused by name (2 = IKA + IKB since the DRAFTER's cc1c735b: case ik2). The host backend records no AQL tape and its libraries list no self-acquiring kernel,
 * so the switch's path is what is proven here; the packets' fences are a card start's (the W3 INFO line per recorded pass kind). */
TEST(iks_aql_ika_reaches_both_nodes_and_serves_one_process_tokens_and_plan) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> ps, ref;
    for (int k = 0; k < 3; ++k) ps.push_back(prompt_ids(1163 + 7 * k, 1000));
    std::vector<std::pair<int, int>> ref_plan;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }, { "RADIANCE_LOG_STEPS=1" }));
        for (const std::vector<int32_t>& p : ps) ref.push_back(complete(sv.port, p, 24));
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        ref_plan = chunks_of(sv.lead.output());
    }
    CHECK(ref_plan.size() >= 4);
    auto post = [](int port, int v, int want) {
        std::string out;
        Call c;
        const int st = c.send(port, "/admin/fn4", json{ { "aql_ika", v } }.dump()) ? c.read(&out) : -1;
        CHECK_EQ(st, want);
        if (want == 400) CHECK(out.find("aql_ika takes 0") != std::string::npos);
        if (st != want) fprintf(stderr, "    POST aql_ika %d: %d %s\n", v, st, out.c_str());
    };
    Serving sv;
    REQUIRE(sv.start("1,3", kLanes2, { "RADIANCE_LOG_STEPS=1", "RADIANCE_AQL_IKA=1" }));
    std::vector<std::vector<int32_t>> got;
    const int vals[3] = { 0, 1, 0 };
    for (int k = 0; k < 3; ++k) {
        post(sv.port, vals[k], 200);
        got.push_back(complete(sv.port, ps[(size_t)k], 24));
    }
    post(sv.port, 4, 400);   /* DRAFTER round 53: 2 = 1 + lever IKB is taken; round 64: 3 = 2 + lever CBL too */
    kill(sv.lead.child.pid, SIGTERM);
    CHECK_EQ(sv.lead.finish(60), 0);
    CHECK_EQ(sv.fol.finish(30), 0);
    const std::string llog = sv.lead.output(), flog = sv.fol.output();
    const std::vector<std::pair<int, int>> plan = chunks_of(llog);
    const bool plan_ok = plan == ref_plan;
    auto count = [](const std::string& log, const std::string& what) {
        int n = 0;
        for (size_t at = log.find(what); at != std::string::npos; at = log.find(what, at + 1)) ++n;
        return n;
    };
    const int lsw = count(llog, "fn4: switches aql_ika=0 applied at step ") + count(llog, "fn4: switches aql_ika=1 applied at step ");
    const int fsw = count(flog, "fn4: switches aql_ika=0 applied at step ") + count(flog, "fn4: switches aql_ika=1 applied at step ");
    fprintf(stderr, "    fn4 aql_ika 0 / 1 / 0 (RADIANCE_AQL_IKA=1 both), 2 lanes W(1,3): tokens %s / %s / %s, plan %s (%zu chunks one "
                    "process, %zu here); switch lines leader %d / 3, follower %d / 3\n",
            got[0] == ref[0] ? "identical" : "DIFFERENT", got[1] == ref[1] ? "identical" : "DIFFERENT",
            got[2] == ref[2] ? "identical" : "DIFFERENT", plan_ok ? "identical" : "DIFFERENT", ref_plan.size(), plan.size(), lsw, fsw);
    if (!plan_ok || lsw != 3 || fsw != 3)
        fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
    for (int k = 0; k < 3; ++k) {
        CHECK(!ref[(size_t)k].empty());
        CHECK(got[(size_t)k] == ref[(size_t)k]);
    }
    CHECK(plan_ok);
    CHECK_EQ(lsw, 3);
    CHECK_EQ(fsw, 3);
}

/* tp8 loop W9 (fn4 aql_cik = switch 113, lever CIK in process): with RADIANCE_AQL_IKA=1 RADIANCE_AQL_CIK=1 RADIANCE_AQL_CHI=1
 * RADIANCE_AQL_CTA=1 at start on both nodes (the switch starts at 1), POSTed to the leader between requests, 0 / 1 / 8192 (lever CKW) / 0
 * reach BOTH nodes (each applies it to its own issued / played packets: a follower switch) and a cold multi-chunk prompt at 2 lanes W(1,3)
 * serves one process's tokens and chunk plan at each; -1 is refused by name; without RADIANCE_AQL_CIK at start 1 is refused naming the env. The
 * host backend chains nothing, so the switch's path is what is proven here; the packets are a card start's. */
TEST(w9_aql_cik_reaches_both_nodes_and_serves_one_process_tokens_and_plan) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> ps, ref;
    for (int k = 0; k < 4; ++k) ps.push_back(prompt_ids(1171 + 7 * k, 1000));
    std::vector<std::pair<int, int>> ref_plan;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }, { "RADIANCE_LOG_STEPS=1" }));
        for (const std::vector<int32_t>& p : ps) ref.push_back(complete(sv.port, p, 24));
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        ref_plan = chunks_of(sv.lead.output());
    }
    CHECK(ref_plan.size() >= 4);
    auto post = [](int port, int v, int want, const char* says) {
        std::string out;
        Call c;
        const int st = c.send(port, "/admin/fn4", json{ { "aql_cik", v } }.dump()) ? c.read(&out) : -1;
        CHECK_EQ(st, want);
        if (says) CHECK(out.find(says) != std::string::npos);
        if (st != want) fprintf(stderr, "    POST aql_cik %d: %d %s\n", v, st, out.c_str());
    };
    Serving sv;
    REQUIRE(sv.start("1,3", kLanes2, { "RADIANCE_LOG_STEPS=1", "RADIANCE_AQL_IKA=1", "RADIANCE_AQL_CIK=1", "RADIANCE_AQL_CHI=1",
                                       "RADIANCE_AQL_CTA=1" }));
    std::vector<std::vector<int32_t>> got;
    /* tp8 loop W39 (DECODE round 69, review of the DRAFTER's lever CKW): N >= 2 is now a value (CIK's width bound in process, needs
     * the same env as 1); it reaches both nodes like 0 / 1 and serves one process's tokens; a negative value is refused by name */
    const int vals[4] = { 0, 1, 8192, 0 };
    for (int k = 0; k < 4; ++k) {
        post(sv.port, vals[k], 200, nullptr);
        got.push_back(complete(sv.port, ps[(size_t)k], 24));
    }
    post(sv.port, -1, 400, "aql_cik takes 0");
    kill(sv.lead.child.pid, SIGTERM);
    CHECK_EQ(sv.lead.finish(60), 0);
    CHECK_EQ(sv.fol.finish(30), 0);
    const std::string llog = sv.lead.output(), flog = sv.fol.output();
    const std::vector<std::pair<int, int>> plan = chunks_of(llog);
    const bool plan_ok = plan == ref_plan;
    auto count = [](const std::string& log, const std::string& what) {
        int n = 0;
        for (size_t at = log.find(what); at != std::string::npos; at = log.find(what, at + 1)) ++n;
        return n;
    };
    auto applied = [&](const std::string& log) {
        return count(log, "fn4: switches aql_cik=0 applied at step ") + count(log, "fn4: switches aql_cik=1 applied at step ") +
               count(log, "fn4: switches aql_cik=8192 applied at step ");
    };
    const int lsw = applied(llog), fsw = applied(flog);
    fprintf(stderr, "    fn4 aql_cik 0 / 1 / 8192 / 0 (RADIANCE_AQL_CIK=1 + IKA / CHI / CTA both), 2 lanes W(1,3): tokens %s / %s / %s / %s, "
                    "plan %s (%zu chunks one process, %zu here); switch lines leader %d / 4, follower %d / 4\n",
            got[0] == ref[0] ? "identical" : "DIFFERENT", got[1] == ref[1] ? "identical" : "DIFFERENT",
            got[2] == ref[2] ? "identical" : "DIFFERENT", got[3] == ref[3] ? "identical" : "DIFFERENT", plan_ok ? "identical" : "DIFFERENT",
            ref_plan.size(), plan.size(), lsw, fsw);
    if (!plan_ok || lsw != 4 || fsw != 4)
        fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
    for (int k = 0; k < 4; ++k) {
        CHECK(!ref[(size_t)k].empty());
        CHECK(got[(size_t)k] == ref[(size_t)k]);
    }
    CHECK(plan_ok);
    CHECK_EQ(lsw, 4);
    CHECK_EQ(fsw, 4);
    {   /* without the env at start: 1 is refused naming it, 0 taken */
        Serving off;
        REQUIRE(off.start("1,3", kLanes2, { "RADIANCE_LOG_STEPS=1", "RADIANCE_AQL_IKA=1" }));
        post(off.port, 1, 400, "aql_cik 1 needs RADIANCE_AQL_CIK=1 or 2");
        post(off.port, 8192, 400, "aql_cik 8192 needs RADIANCE_AQL_CIK=1 or 2");   /* W39: CKW's N needs the env too */
        post(off.port, 0, 200, nullptr);
        CHECK(complete(off.port, ps[0], 24) == ref[0]);
        kill(off.lead.child.pid, SIGTERM);
        CHECK_EQ(off.lead.finish(60), 0);
        CHECK_EQ(off.fol.finish(30), 0);
    }
    {   /* tp8 loop W11: lever CBL -- fn4 aql_ika 3 with CIK on (core's copies / fills in their chain-capable forms), POSTed with
         * aql_cik 1 to a CIK start, then aql_ika 4 refused: one process's tokens, both nodes apply it */
        Serving cbl;
        REQUIRE(cbl.start("1,3", kLanes2, { "RADIANCE_LOG_STEPS=1", "RADIANCE_AQL_IKA=1", "RADIANCE_AQL_CIK=1", "RADIANCE_AQL_CHI=1",
                                            "RADIANCE_AQL_CTA=1", "RADIANCE_AQL_CRD=16" }));
        auto post_ika = [&](int v, int want) {
            std::string out;
            Call c;
            const int st = c.send(cbl.port, "/admin/fn4", json{ { "aql_ika", v } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, want);
            if (want == 400) CHECK(out.find("aql_ika takes 0") != std::string::npos);
            if (st != want) fprintf(stderr, "    POST aql_ika %d: %d %s\n", v, st, out.c_str());
        };
        post_ika(3, 200);
        CHECK(complete(cbl.port, ps[1], 24) == ref[1]);
        post_ika(4, 400);
        kill(cbl.lead.child.pid, SIGTERM);
        CHECK_EQ(cbl.lead.finish(60), 0);
        CHECK_EQ(cbl.fol.finish(30), 0);
        CHECK(cbl.lead.output().find("fn4: switches aql_ika=3 applied at step ") != std::string::npos);
        CHECK(cbl.fol.output().find("fn4: switches aql_ika=3 applied at step ") != std::string::npos);
    }
}
/* tp8 loop IKR (PREFILL round 44) for the DRAFTER's IKB2 (fn4 aql_ika 2 = lever IKA + lever IKB: core's copies / fills launched
 * self-acquiring) under DECODE W4: with RADIANCE_AQL_IKA=1 at start on both nodes, 2 / 1 / 0 POSTed to the leader between cold
 * multi-chunk prompts reach BOTH nodes (a follower switch) and every prompt serves one process's tokens and chunk plan, at 2 lanes
 * W(1,3) (the wrap-around cut) and 3 lanes W(0,3); 3 is refused by name. The host backend launches no AQL kernel, so the switch's
 * path through the pair is what is proven here; the kernels' fences are device_test's / a card start's (READY 03:25 r53b). */
TEST(ik2_aql_ika_2_reaches_both_nodes_and_serves_one_process_tokens_and_plan) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> ps, ref;
    for (int k = 0; k < 3; ++k) ps.push_back(prompt_ids(1229 + 7 * k, 1000));
    std::vector<std::pair<int, int>> ref_plan;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }, { "RADIANCE_LOG_STEPS=1" }));
        for (const std::vector<int32_t>& p : ps) ref.push_back(complete(sv.port, p, 24));
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        ref_plan = chunks_of(sv.lead.output());
    }
    CHECK(ref_plan.size() >= 4);
    auto post = [](int port, int v, int want) {
        std::string out;
        Call c;
        const int st = c.send(port, "/admin/fn4", json{ { "aql_ika", v } }.dump()) ? c.read(&out) : -1;
        CHECK_EQ(st, want);
        if (want == 400) CHECK(out.find("aql_ika takes 0") != std::string::npos);
        if (st != want) fprintf(stderr, "    POST aql_ika %d: %d %s\n", v, st, out.c_str());
    };
    auto count = [](const std::string& log, const std::string& what) {
        int n = 0;
        for (size_t at = log.find(what); at != std::string::npos; at = log.find(what, at + 1)) ++n;
        return n;
    };
    for (const auto& [lanes, cut] : { std::pair<int, const char*>{ 2, "1,3" }, { 3, "0,3" } }) {
        Serving sv;
        REQUIRE(sv.start(cut, lane_shape(lanes), { "RADIANCE_LOG_STEPS=1", "RADIANCE_AQL_IKA=1" }));
        std::vector<std::vector<int32_t>> got;
        const int vals[3] = { 2, 1, 0 };
        for (int k = 0; k < 3; ++k) {
            post(sv.port, vals[k], 200);
            got.push_back(complete(sv.port, ps[(size_t)k], 24));
        }
        post(sv.port, 4, 400);   /* DRAFTER round 64: 3 = 2 + lever CBL is taken */
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        const std::vector<std::pair<int, int>> plan = chunks_of(llog);
        const bool plan_ok = plan == ref_plan;
        int lsw = 0, fsw = 0;
        for (const char* w : { "aql_ika=2", "aql_ika=1", "aql_ika=0" }) {
            const std::string line = std::string("fn4: switches ") + w + " applied at step ";
            lsw += count(llog, line) > 0;
            fsw += count(flog, line) > 0;
        }
        fprintf(stderr, "    fn4 aql_ika 2 / 1 / 0 (RADIANCE_AQL_IKA=1 both), %d lanes W(%s): tokens %s / %s / %s, plan %s (%zu chunks "
                        "one process, %zu here); switch lines leader %d / 3, follower %d / 3\n",
                lanes, cut, got[0] == ref[0] ? "identical" : "DIFFERENT", got[1] == ref[1] ? "identical" : "DIFFERENT",
                got[2] == ref[2] ? "identical" : "DIFFERENT", plan_ok ? "identical" : "DIFFERENT", ref_plan.size(), plan.size(),
                lsw, fsw);
        if (!plan_ok || lsw != 3 || fsw != 3)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        for (int k = 0; k < 3; ++k) {
            CHECK(!ref[(size_t)k].empty());
            CHECK(got[(size_t)k] == ref[(size_t)k]);
        }
        CHECK(plan_ok);
        CHECK_EQ(lsw, 3);
        CHECK_EQ(fsw, 3);
    }
}

/* ------------------------------------------------------------------ tp8 dev M8 */
/* RADIANCE_PP_BG_LANE=1 (the last lane holds no sequence; a newcomer planned whole beside decoders is lent whole to it) with
 * the follower's segments for that lane's passes (RADIANCE_PP_SEG_LAYERS=1, no RADIANCE_PP_SEG_PREFILL) and ready-first tails:
 * every request's tokens are one process's at 2 / 3 lanes, W(0,2) and W(1,3) (a head-state cut), and the leader counts the
 * newcomers it lent whole, the follower the BG passes it split. */
TEST(bg_lane_newcomers_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "6", "--max-num-batched-tokens", "1040", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int k; bool split; };
    /* tp8 dev round 6: + three decode lanes beside one BG lane (--pp-lanes 4, BG_LANE=1: READY 05:57's settings arm) */
    for (const Arm a : { Arm{ 3, "0,2", 1, false }, Arm{ 2, "0,2", 1, false }, Arm{ 3, "1,3", 1, false }, Arm{ 4, "0,2", 2, false },
                         Arm{ 4, "1,3", 2, false }, Arm{ 4, "0,2", 2, true }, Arm{ 4, "1,3", 2, true }, Arm{ 4, "0,2", 1, false },
                         Arm{ 4, "1,3", 1, false } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        if (a.split) env.push_back("RADIANCE_PP_BG_SPLIT=1");
        if (a.k == 2) env.push_back("RADIANCE_PP_SEG_AHEAD=0");   /* READY 01:56's setting: a segment out only after the last one ran */
        for (const char* v : { "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        const std::vector<std::vector<int32_t>> got = split_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long bg = -1, passes = -1, parts = -1, between = -1, held = -1;
        if (const size_t at = llog.rfind("(RADIANCE_PP_BG_LANE, tp8 dev M8): "); at != std::string::npos)
            bg = std::atoll(llog.c_str() + at + std::strlen("(RADIANCE_PP_BG_LANE, tp8 dev M8): "));
        if (const size_t at = flog.rfind(" passes ran in "); at != std::string::npos)
            if (const size_t b = flog.rfind("follower: ", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "follower: %lld passes ran in %lld segments, %lld other passes between their "
                                                    "segments, %lld held", &passes, &parts, &between, &held);
        long long split = -1;
        if (const size_t at = llog.rfind("(RADIANCE_PP_BG_LANE, tp8 dev M8): "); at != std::string::npos)
            if (const size_t r = llog.find(" rows; ", at); r != std::string::npos) split = std::atoll(llog.c_str() + r + 7);
        fprintf(stderr, "    BG lanes %d%s, %d lanes W(%s): %d of %zu requests differ; %lld newcomers to BG lanes (%lld split); follower %lld "
                        "passes in %lld segments, %lld passes between; pieces lent %lld\n", a.k, a.split ? " + split" : "", a.lanes, a.cut,
                differ, ref.size(), bg, split, passes,
                parts, between, log_count(llog, "newcomer split: "));
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(llog.find("are background prefill lanes (RADIANCE_PP_BG_LANE=") != std::string::npos);
        CHECK(flog.find("and every pass of the BG lane(s)") != std::string::npos);
        CHECK(bg > 0);
        CHECK(passes > 0);
        if (a.split) CHECK(split > 0);
    }
}

/* tp8 loop D62 (fn4 pp_bg_split = core switch 112, the leader's lanes): RADIANCE_PP_BG_SPLIT in process, + 2 = cut a BG newcomer
 * only where both BG lanes are idle. Two BG lanes (RADIANCE_PP_BG_LANE=2) at 3 lanes W(0,2) and 4 lanes W(1,3) (the wrap-around
 * cut), one start each: split_set under pp_bg_split 2, then 1, then 0 (POST /admin/fn4) -- every request's tokens are one
 * process's in every set; the leader's switch lines count the newcomers cut so far, so each set's own count is a difference:
 * 1 cuts, 0 cuts none, 2 cuts at least the set's first newcomer (both BG lanes idle at its arrival). */
TEST(d62_pp_bg_split_in_process_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "6", "--max-num-batched-tokens", "1040", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; };
    for (const Arm a : { Arm{ 3, "0,2" }, Arm{ 4, "1,3" } }) {
        std::vector<std::string> env = kSplitEnv;
        for (const char* v : { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        int differ[3] = { 0, 0, 0 };
        const int modes[3] = { 2, 1, 0 };
        for (int m = 0; m < 3; ++m) {
            Call c;
            std::string out;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_bg_split", modes[m] } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, 200);
            if (st != 200) fprintf(stderr, "    POST pp_bg_split %d: %d %s\n", modes[m], st, out.c_str());
            const std::vector<std::vector<int32_t>> got = split_set(pp.port);
            REQUIRE_EQ(ref.size(), got.size());
            for (size_t i = 0; i < ref.size(); ++i) {
                CHECK(!ref[i].empty());
                if (ref[i] != got[i]) ++differ[m];
            }
        }
        {   /* a value out of range is refused by name, the switch unchanged */
            Call c;
            std::string out;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_bg_split", 3 } }.dump()) ? c.read(&out) : -1;
            CHECK(st != 200);
            CHECK(out.find("pp_bg_split takes 0") != std::string::npos);
        }
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        /* the switch lines: '(tp8 loop D62): so far N newcomers lent to the BG lanes, S of them in two pieces, R whole for want of
         * two lanes' room, B whole for a busy BG lane' at 0 -> 2, 2 -> 1, 1 -> 0; then the run's M8 line */
        std::vector<long long> sp, busy;
        const char* key = "(tp8 loop D62): so far ";
        for (size_t at = llog.find(key); at != std::string::npos; at = llog.find(key, at + 1)) {
            long long n = -1, s2 = -1, r = -1, b = -1;
            (void)std::sscanf(llog.c_str() + at + std::strlen(key), "%lld newcomers lent to the BG lanes, %lld of them in two pieces, "
                                                                    "%lld whole for want of two lanes' room, %lld", &n, &s2, &r, &b);
            sp.push_back(s2);
            busy.push_back(b);
        }
        long long split_end = -1, busy_end = -1;
        if (const size_t at = llog.rfind("(RADIANCE_PP_BG_LANE, tp8 dev M8): "); at != std::string::npos)
            if (const size_t r = llog.find(" rows; ", at); r != std::string::npos) {
                split_end = std::atoll(llog.c_str() + r + 7);
                if (const char* w = std::strstr(llog.c_str() + r, "room, ")) busy_end = std::atoll(w + 6);
            }
        const bool lines_ok = sp.size() == 3 && split_end >= 0;
        const long long s_2 = lines_ok ? sp[1] - sp[0] : -1, s_1 = lines_ok ? sp[2] - sp[1] : -1, s_0 = lines_ok ? split_end - sp[2] : -1;
        fprintf(stderr, "    pp_bg_split 2 / 1 / 0 in process, BG lanes 2, %d lanes W(%s): %d / %d / %d of %zu requests differ; newcomers cut "
                        "%lld / %lld / %lld (kept whole for a busy BG lane under 2: %lld)\n", a.lanes, a.cut, differ[0], differ[1],
                differ[2], ref.size(), s_2, s_1, s_0, lines_ok && busy.size() == 3 ? busy[1] - busy[0] : -1);
        if (!lines_ok || differ[0] || differ[1] || differ[2])
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 20).c_str());
        CHECK_EQ(differ[0], 0);
        CHECK_EQ(differ[1], 0);
        CHECK_EQ(differ[2], 0);
        CHECK(lines_ok);
        CHECK(s_2 >= 1);
        CHECK(s_1 >= 1);
        CHECK_EQ(s_0, 0LL);
        CHECK(busy_end >= 0);
        CHECK(llog.find("two-node pipeline: RADIANCE_PP_BG_SPLIT=") == std::string::npos);   /* no start env: the switch alone */
    }
}

/* tp8 loop W8 (DECODE review of the DRAFTER's levers CHI + CIK + CTA, core/device): their start env on both nodes -- RADIANCE_AQL_IKA=1
 * RADIANCE_AQL_CHI=1 RADIANCE_AQL_CTA=1 with RADIANCE_AQL_CIK=1 or 2 -- on the DSpark-drafted pipeline at 1 lane and 2 lanes at the
 * wrap-around cut W(1,3), 3 lanes W(0,3): every request's tokens are one process's, and the engine's chain decision stays off on both
 * nodes ('chained launches: off'): the host backend writes no chain records, so the plugins never take a chained form there (on the
 * AQL backend CIK=2 turns it on, CIK=1 not: device_test cik_one_leaves_the_plugins_chain_decision_to_the_engine). The packets
 * themselves are the AQL backend's (aql.cpp) and run only on a card. */
TEST(w8_cik_chi_cta_start_env_keeps_one_process_tokens_and_the_chain_decision) {
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    std::vector<Drafted> ref;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", cat(spec, { "--max-num-seqs", "6" })));
        ref = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; const char* cik; };
    for (const Arm a : { Arm{ 1, "1,3", "2" }, Arm{ 2, "1,3", "2" }, Arm{ 3, "0,3", "2" }, Arm{ 2, "1,3", "1" } }) {
        std::vector<std::string> env = kSplitEnv;
        for (const char* v : { "RADIANCE_AQL_IKA=1", "RADIANCE_AQL_CHI=1", "RADIANCE_AQL_CTA=1" }) env.push_back(v);
        env.push_back(std::string("RADIANCE_AQL_CIK=") + a.cik);
        Serving pp;
        pp.model = worldds().llama_rad;
        REQUIRE(pp.start(a.cut, cat(spec, lane_shape(a.lanes)), env));
        const std::vector<Drafted> got = drafted_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        long long accepted = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (ref[i].tok != got[i].tok) ++differ;
            accepted += got[i].accepted;
        }
        fprintf(stderr, "    CIK=%s + IKA / CHI / CTA, %d lane(s) W(%s): %d of %zu requests differ, %lld drafts accepted\n", a.cik, a.lanes,
                a.cut, differ, ref.size(), accepted);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 20).c_str());
        CHECK_EQ(differ, 0);
        CHECK(accepted > 0);
        CHECK(llog.find("chained launches: off") != std::string::npos);
        CHECK(llog.find("chained launches: on") == std::string::npos);
        CHECK(flog.find("chained launches: on") == std::string::npos);
    }
}

/* tp8 loop D45 (RADIANCE_PP_NODE_IDLE=2 + RADIANCE_PP_NODE_IDLE_S=1 on both nodes): the node-idle time BY STRETCH -- with a BG
 * step in flight or without -- beside D8's line, with newcomers lent whole to a BG lane (3 lanes, BG_LANE=1, W(1,3), the
 * follower's one-layer segments): every request's tokens are one process's; each node's run line is D8's (the same text, so
 * kit/d8cell.py reads it) and its by-stretch line splits it -- the two stretches' covered time and parts add up to the run
 * line's, both nodes saw time with a BG step in flight, every share is a share -- and the lines come every second. */
TEST(node_idle_by_stretch_splits_the_card_time_and_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "6", "--max-num-batched-tokens", "1040", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    std::vector<std::string> env = kSplitEnv;
    for (const char* v : { "RADIANCE_PP_BG_LANE=1", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15",
                           "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_NODE_IDLE=2", "RADIANCE_PP_NODE_IDLE_S=1" })
        env.push_back(v);
    std::vector<std::string> ex = ext;
    ex.push_back("--pp-lanes");
    ex.push_back("3");
    Serving pp;
    REQUIRE(pp.start("1,3", ex, env));
    const std::vector<std::vector<int32_t>> got = split_set(pp.port);
    kill(pp.lead.child.pid, SIGTERM);
    CHECK_EQ(pp.lead.finish(60), 0);
    CHECK_EQ(pp.fol.finish(30), 0);
    REQUIRE_EQ(ref.size(), got.size());
    int differ = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(!ref[i].empty());
        if (ref[i] != got[i]) ++differ;
    }
    CHECK_EQ(differ, 0);
    for (const auto& [log, who] : { std::pair<std::string, const char*>{ pp.lead.output(), "leader" },
                                    std::pair<std::string, const char*>{ pp.fol.output(), "follower" } }) {
        CHECK(log.find("RADIANCE_PP_NODE_IDLE=2 -- + the same time by stretch") != std::string::npos);
        const std::string key = std::string("two-node pipeline, ") + who + " node idle (RADIANCE_PP_NODE_IDLE=2, tp8 dev D8): rank 0's card over ";
        const std::string skey = std::string("two-node pipeline, ") + who + " node idle by stretch (RADIANCE_PP_NODE_IDLE=2, tp8 loop D45): "
                                 "rank 0's card over ";
        const auto occ = [&](const std::string& t) {
            long long n = 0;
            for (size_t q = log.find(t); q != std::string::npos; q = log.find(t, q + t.size())) ++n;
            return n;
        };
        const long long n_lines = occ(key), n_split = occ(skey), n_sec = occ(key + "the last 1 s (");
        CHECK(n_lines >= 2);           /* the run's + at least one 1-s window */
        if (n_lines < 2 || n_sec < 1)
            for (size_t q = log.find("NODE_IDLE"); q != std::string::npos; q = log.find("NODE_IDLE", q + 9)) {
                const size_t a0 = log.rfind('\n', q), a1 = log.find('\n', q);
                fprintf(stderr, "    %s: %s\n", who, log.substr(a0 == std::string::npos ? 0 : a0 + 1, std::min<size_t>(260, a1 - a0)).c_str());
                q = a1 == std::string::npos ? q : a1;
            }
        CHECK_EQ(n_split, n_lines);    /* a by-stretch line beside each */
        CHECK(n_sec >= 1);
        const size_t at = log.find(key + "the run (");
        const size_t sat = log.find(skey + "the run: ");
        CHECK(at != std::string::npos);
        CHECK(sat != std::string::npos);
        if (at == std::string::npos || sat == std::string::npos) continue;
        const std::string line = log.substr(at + key.size(), log.find('\n', at) - at - key.size());
        const std::string sline = log.substr(sat + skey.size(), log.find('\n', sat) - sat - skey.size());
        double wall = -1, cov = -1, left = -1, part = -1, ppct = -1, wait = -1, wpct = -1, gap = -1;
        long long idles = -1, parts = -1, recvs = -1;
        CHECK_EQ(std::sscanf(line.c_str(), "the run (%lf s wall, %lf s covered; %lld gaps > %*s s left out, %lf s): in parts %lf s (%lf %%, "
                             "%lld parts), of which waiting on the card for the other node's %*s %lf s (%lf %%, %lld receives); between "
                             "parts %lf s", &wall, &cov, &idles, &left, &part, &ppct, &parts, &wait, &wpct, &recvs, &gap), 11);
        double c[2] = { -1, -1 }, of[2] = { -1, -1 }, ip[2] = { -1, -1 }, wt[2] = { -1, -1 }, bt[2] = { -1, -1 }, wk[2] = { -1, -1 };
        long long np[2] = { -1, -1 };
        const int n = std::sscanf(sline.c_str(), "the run: with a BG step in flight %lf s covered (%lf %% of it): in parts %lf %% (%lld parts), "
                                  "waiting on the card for the other node's %*s %lf %%, between parts %lf %% -> working %lf %%; without %lf s "
                                  "covered (%lf %% of it): in parts %lf %% (%lld parts), waiting on the card for the other node's %*s %lf %%, "
                                  "between parts %lf %% -> working %lf %%", &c[1], &of[1], &ip[1], &np[1], &wt[1], &bt[1], &wk[1], &c[0],
                                  &of[0], &ip[0], &np[0], &wt[0], &bt[0], &wk[0]);
        CHECK_EQ(n, 14);
        fprintf(stderr, "    %s: %s\n    %s: %s\n", who, line.c_str(), who, sline.c_str());
        if (n != 14) continue;
        CHECK(c[1] > 0);                                   /* newcomers ran on the BG lane: both nodes saw BG time */
        CHECK(std::fabs(c[0] + c[1] - cov) <= 0.15);       /* the stretches split the run's covered time (0.1-s rounding) */
        CHECK(std::fabs(of[0] + of[1] - 100.0) <= 0.15);
        CHECK_EQ(np[0] + np[1], parts);
        for (int k = 0; k < 2; ++k) {
            CHECK(ip[k] >= 0 && ip[k] <= 100.05 && bt[k] >= 0 && bt[k] <= 100.05 && wt[k] >= 0);
            CHECK(std::fabs(ip[k] + bt[k] - (c[k] > 0 ? 100.0 : 0.0)) <= 0.15);
            CHECK(wk[k] <= ip[k] + 0.05);
        }
    }
}

/* tp8 loop P22b (RADIANCE_PP_PF_TIMELINE=1 on the follower): a BG newcomer's body in one-layer segments with decode passes
 * between them is read on its own record -- one line a newcomer, every segment read ("(S read;" = its segments), its own
 * lane's X1 wait read, the passes between its segments counted -- and the follower prints the run's BG-body summary at stop
 * with every newcomer of those lines; no split pass reaches P22's prompt lines (none of them unread). Tokens are one
 * process's at 3 lanes BG 1 W(0,2) / W(1,3) and 4 lanes BG 2 at SEG_AHEAD 0 and 1. */
TEST(the_follower_times_a_bg_newcomers_segments_on_its_own_line_and_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "6", "--max-num-batched-tokens", "1040", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int k; const char* ahead; };
    for (const Arm a : { Arm{ 3, "0,2", 1, "1" }, Arm{ 3, "1,3", 1, "0" }, Arm{ 4, "0,2", 2, "0" }, Arm{ 4, "1,3", 2, "1" } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        env.push_back(std::string("RADIANCE_PP_SEG_AHEAD=") + a.ahead);
        for (const char* v : { "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15",
                               "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_PF_TIMELINE=1", "RADIANCE_PP_NODE_IDLE=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        const std::vector<std::vector<int32_t>> got = split_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        CHECK_EQ(differ, 0);
        /* the newcomers' own lines */
        int lines = 0, whole = 0, x1_read = 0, between = 0, segs_min = 1 << 30;
        double own_sum = 0;
        for (size_t at = flog.find("tp8 loop P22b): prompt "); at != std::string::npos;
             at = flog.find("tp8 loop P22b): prompt ", at + 1)) {
            const std::string line = flog.substr(at, flog.find('\n', at) - at);
            ++lines;
            unsigned long segs = 0;
            int nread = -1;
            double own = -1, x1 = -2;
            long long btw = -1;
            if (const size_t s = line.find(" in "); s != std::string::npos) segs = std::strtoul(line.c_str() + s + 4, nullptr, 10);
            if (const size_t c = line.find("rank 0's card: passes "); c != std::string::npos)
                (void)std::sscanf(line.c_str() + c, "rank 0's card: passes %lf ms (%d read;", &own, &nread);
            if (const size_t s = line.find("waiting for X1 "); s != std::string::npos) x1 = std::atof(line.c_str() + s + 15);
            if (const size_t s = line.find("; ", line.find("segment 0 (")); s != std::string::npos) btw = std::atoll(line.c_str() + s + 2);
            if (segs >= 2 && nread == (int)segs && own >= 0) ++whole;
            if (x1 >= 0) ++x1_read;
            if (btw > 0) ++between;
            if ((int)segs < segs_min) segs_min = (int)segs;
            own_sum += own;
            if (lines == 1) fprintf(stderr, "    %s\n", line.c_str());
        }
        long long run_n = -1, x1_unread = -1;
        if (const size_t at = flog.rfind("tp8 loop P22b) over the run: "); at != std::string::npos) {
            run_n = std::atoll(flog.c_str() + at + std::strlen("tp8 loop P22b) over the run: "));
            if (const size_t u = flog.find("X1 unread ", at); u != std::string::npos) x1_unread = std::atoll(flog.c_str() + u + 10);
        }
        /* P22's prompt lines (the decode lanes' lone passes): none unread now that no split pass is one of them */
        int p22 = 0, p22_unread = 0;
        for (size_t at = flog.find("tp8 loop P22): prompt "); at != std::string::npos; at = flog.find("tp8 loop P22): prompt ", at + 1)) {
            const std::string line = flog.substr(at, flog.find('\n', at) - at);
            ++p22;
            if (line.find(", unread 0") == std::string::npos) ++p22_unread;
        }
        fprintf(stderr, "    %d lanes BG %d W(%s) SEG_AHEAD %s: %d of %zu requests differ; %d BG-body lines (%d with every segment "
                        "read, >= %d segments, X1 read %d, passes between %d, own %.1f ms in all), run summary %lld newcomers, X1 "
                        "unread %lld; P22 prompt lines %d (%d not all read)\n", a.lanes, a.k, a.cut, a.ahead, differ, ref.size(),
                lines, whole, segs_min, x1_read, between, own_sum, run_n, x1_unread, p22, p22_unread);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(lines > 0);
        CHECK_EQ(whole, lines);
        CHECK_EQ(x1_read, lines);
        CHECK(between > 0);          /* decode passes ran between some newcomer's segments */
        CHECK_EQ(run_n, (long long)lines);
        CHECK_EQ(x1_unread, 0LL);
        CHECK_EQ(p22_unread, 0);
    }
}

/* tp8 dev M9: RADIANCE_PP_LEAD_SEG=1 -- a BG lane's step runs its leader head [0, h) and tail [t, n) in one-layer segments with
 * the other lanes' parts between them, its frame shipped with the head's last segment. Every request's tokens are one process's
 * at 3 lanes (BG 1) and 4 lanes (BG 1 / BG 2), at cuts with a head boundary (W(2,3): 1), a tail boundary (W(1,2): 3; W(0,2): 3,
 * where the head is the lookup alone) and beside the follower's own segments (W(0,2) / W(1,2) / W(2,3) at SEG_LAYERS=1: the
 * follower of W(2,3) holds one layer, its BG passes run whole); the leader counts its BG steps' segments and the other lanes'
 * tails between them. */
/* tp8 dev M9b: newcomers arriving together beside decoders (the BG lane takes one, the others are kept home as MIXED steps) */
std::vector<std::vector<int32_t>> burst_set(int port) {
    std::vector<std::future<std::vector<int32_t>>> f;
    for (uint64_t s : { 41, 42, 43, 44 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 12), 200); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    for (uint64_t s : { 61, 62, 63, 64 }) {
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 400 + 40 * (s - 61)), 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::vector<std::vector<int32_t>> out;
    for (auto& x : f) out.push_back(x.get());
    return out;
}

TEST(lead_segments_serve_one_process_tokens) {
    REQUIRE(world().ok);
    /* 700 rows a step: a BG lane's inbox holds one of burst_set's 400-520-row newcomers, the next is kept home (a MIXED step) */
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    /* tp8 dev M9b: + RADIANCE_PP_LEAD_SEG_MIXED=1 -- a decode lane's MIXED newcomer step in segments too (one pass on the ring) */
    struct Arm { int lanes; const char* cut; int k; const char* lead_seg; bool mixed; bool ahead = false; };
    long long between_all = 0, msteps_all = 0;
    for (const Arm a : { Arm{ 3, "2,3", 1, "1", false }, Arm{ 3, "1,2", 1, "1", false }, Arm{ 3, "0,2", 1, "1", false },
                         Arm{ 4, "2,3", 1, "1", false }, Arm{ 4, "1,2", 2, "1", false }, Arm{ 3, "2,3", 1, "2", false },
                         Arm{ 3, "2,3", 1, "1", true }, Arm{ 3, "1,2", 1, "1", true }, Arm{ 4, "2,3", 1, "1", true },
                         Arm{ 2, "2,3", 1, "1", true }, Arm{ 3, "2,3", 1, "1", true, true }, Arm{ 3, "1,2", 1, "1", false, true } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        env.push_back(std::string("RADIANCE_PP_LEAD_SEG=") + a.lead_seg);
        if (a.mixed) env.push_back("RADIANCE_PP_LEAD_SEG_MIXED=1");
        if (a.ahead) env.push_back("RADIANCE_PP_LEAD_SEG_AHEAD=1");   /* one segment queued behind the running one */
        for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15",
                               "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        const std::vector<std::vector<int32_t>> got = split_set(pp.port), got_b = burst_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        REQUIRE_EQ(ref_b.size(), got_b.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        for (size_t i = 0; i < ref_b.size(); ++i) {
            CHECK(!ref_b[i].empty());
            if (ref_b[i] != got_b[i]) ++differ;
        }
        long long bg = -1, steps = -1, parts = -1, between = -1, inside = -1, polls = -1;
        if (const size_t at = llog.rfind("(RADIANCE_PP_BG_LANE, tp8 dev M8): "); at != std::string::npos)
            bg = std::atoll(llog.c_str() + at + std::strlen("(RADIANCE_PP_BG_LANE, tp8 dev M8): "));
        if (const size_t at = llog.rfind(" BG steps ran their leader parts in "); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "two-node pipeline: %lld BG steps ran their leader parts in %lld segments, %lld "
                                                    "other lanes' tails while one was in flight (%lld of them between two of its "
                                                    "segments), %lld polls", &steps, &parts, &between, &inside, &polls);
        between_all += std::max(0LL, inside);
        long long msteps = 0;
        if (const size_t at = llog.rfind(" MIXED newcomer steps of decode lanes among them"); at != std::string::npos)
            if (const size_t b = llog.rfind("; ", at); b != std::string::npos) msteps = std::atoll(llog.c_str() + b + 2);
        msteps_all += msteps;
        long long kept = -1;
        if (const size_t at = llog.rfind("the BG lanes' room "); at != std::string::npos) kept = std::atoll(llog.c_str() + at + 19);
        if (a.mixed) fprintf(stderr, "    + LEAD_SEG_MIXED=1: %lld MIXED newcomer steps of decode lanes in segments (%lld newcomers kept home for "
                                     "the BG lane's room)\n", msteps, kept);
        fprintf(stderr, "    LEAD_SEG=%s, BG lanes %d, %d lanes W(%s): %d of %zu requests differ; %lld newcomers to BG lanes; leader: "
                        "%lld BG steps in %lld segments, %lld other tails in flight (%lld between two segments), %lld polls\n",
                a.lead_seg, a.k, a.lanes, a.cut, differ, ref.size() + ref_b.size(), bg, steps, parts, between, inside, polls);
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(llog.find("RADIANCE_PP_LEAD_SEG=") != std::string::npos);
        CHECK(llog.find("is not taken") == std::string::npos || std::strcmp(a.lead_seg, "2") == 0);
        CHECK(bg > 0);
        if (std::strcmp(a.lead_seg, "1") == 0) {
            CHECK(steps > 0);
            CHECK(parts >= steps);
        }
    }
    fprintf(stderr, "    other lanes' tails between two BG segments, all arms: %lld; MIXED newcomer steps in segments: %lld\n",
            between_all, msteps_all);
    CHECK(between_all > 0);
    CHECK(msteps_all > 0);
}

/* tp8 loop D32 (LSP, DECODE round 25): fn4 pp_lead_seg on the leader -- form 2 (decode first: a decode tail whose X2 landed and its
 * lane's next head go before the BG step's next segment, one segment in the stream, parts whole while no decode lane is busy), a
 * stride (every s-th declared boundary), form 0 (whole beside the declared boundaries) and the switch POSTed between the two
 * request sets (2 -> 1 -> 0 in one process). Every request's tokens are one process's at 4 lanes BG 2 (FOL_ORDER 2, the BEST
 * form) and 3 lanes BG 1, at a head boundary (W(2,3)) and a tail one only (W(1,2)); a leader with no boundary declared refuses
 * any form but 0 by name. */
TEST(lead_seg_decode_first_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int k; const char* lead_seg; const char* form; const char* order; const char* post1;
                 const char* post2; bool rings2 = false; };
    long long first_all = 0, parts_all = 0, both_all = 0;
    for (const Arm a : { Arm{ 4, "2,3", 2, "1", "2", "2", nullptr, nullptr }, Arm{ 4, "1,2", 2, "1", "2", "2", nullptr, nullptr },
                         Arm{ 3, "2,3", 1, "1", "2", nullptr, nullptr, nullptr }, Arm{ 4, "2,3", 2, "1", "34", "2", nullptr, nullptr },
                         Arm{ 4, "2,3", 2, "1", "0", "2", nullptr, nullptr }, Arm{ 4, "2,3", 2, "1", "2", "2", "1", "0" },
                         Arm{ 4, "2,3", 2, nullptr, nullptr, "2", "2", nullptr },
                         /* tp8 loop D32: two boundary rings -- both BG lanes in segments at once (form 2, M9, a tail boundary only) */
                         Arm{ 4, "2,3", 2, "1", "2", "2", nullptr, nullptr, true }, Arm{ 4, "2,3", 2, "1", "1", "2", nullptr, nullptr, true },
                         Arm{ 4, "1,2", 2, "1", "2", "2", nullptr, nullptr, true } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        if (a.lead_seg) env.push_back(std::string("RADIANCE_PP_LEAD_SEG=") + a.lead_seg);
        if (a.rings2) env.push_back("RADIANCE_PP_LEAD_SEG_RINGS=2");
        if (a.form) env.push_back(std::string("RADIANCE_PP_LEAD_SEG_FORM=") + a.form);
        if (a.order) env.push_back(std::string("RADIANCE_PP_FOL_ORDER=") + a.order);
        for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15",
                               "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        auto post = [&](const char* v, int want) {
            std::string out;
            Call c;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_lead_seg", std::atoi(v) } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, want);
            if (st != want) fprintf(stderr, "    POST pp_lead_seg %s: %d %s\n", v, st, out.c_str());
            if (want == 400) CHECK(out.find("declared no leader boundary") != std::string::npos);
        };
        if (a.post1 && !a.lead_seg) post(a.post1, 400);   /* no boundary declared: refused by name */
        const std::vector<std::vector<int32_t>> got = split_set(pp.port);
        if (a.post1 && a.lead_seg) post(a.post1, 200);
        const std::vector<std::vector<int32_t>> got_b = burst_set(pp.port);
        if (a.post2) {   /* applied at the next step's release: one short request after it */
            post(a.post2, 200);
            CHECK(!complete(pp.port, prompt_ids(7, 12), 4).empty());
        }
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        REQUIRE_EQ(ref_b.size(), got_b.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        for (size_t i = 0; i < ref_b.size(); ++i) {
            CHECK(!ref_b[i].empty());
            if (ref_b[i] != got_b[i]) ++differ;
        }
        long long steps = -1, parts = -1, between = -1, inside = -1, polls = -1, first = -1, whole = -1, wtail = -1, both = -1;
        int now = -1, rings = -1;
        if (const size_t at = llog.rfind(" BG steps ran their leader parts in "); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "two-node pipeline: %lld BG steps ran their leader parts in %lld segments, %lld "
                                                    "other lanes' tails while one was in flight (%lld of them between two of its "
                                                    "segments), %lld polls", &steps, &parts, &between, &inside, &polls);
        if (const size_t nw = llog.rfind(" now (tp8 loop D32): "); nw != std::string::npos)
            if (const size_t at = llog.rfind("pp_lead_seg ", nw); at != std::string::npos)
            (void)std::sscanf(llog.c_str() + at, "pp_lead_seg %d now (tp8 loop D32): %lld tails taken first while a BG step was in "
                                                 "segments, %lld BG steps ran their head whole and %lld their tail whole with no decode "
                                                 "lane busy; %d boundary ring(s), %lld BG parts began", &now, &first, &whole, &wtail, &rings,
                              &both);
        fprintf(stderr, "    LEAD_SEG=%s FORM=%s%s%s, FOL_ORDER=%s, BG lanes %d, %d lanes W(%s): %d of %zu requests differ; leader: %lld BG "
                        "steps in %lld segments, %lld tails between two segments, %lld taken first, %lld heads / %lld tails whole with no "
                        "decode lane busy, pp_lead_seg %d at the end; %d ring(s), %lld parts began beside another BG step's\n",
                a.lead_seg ? a.lead_seg : "unset", a.form ? a.form : "unset",
                a.post1 ? (std::string(" + POST ") + a.post1).c_str() : "", a.post2 ? (std::string(" + POST ") + a.post2).c_str() : "",
                a.order ? a.order : "unset", a.k, a.lanes, a.cut, differ, ref.size() + ref_b.size(), steps, parts, inside, first, whole,
                wtail, now, rings, both);
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        /* tp8 loop D32: the decode rate beside BG steps (every arm has a BG lane): the run's line counts every decode token */
        {
            long long tb = -1, tn = -1;
            double sb = -1, sn = -1;
            const char* key = "decode beside BG steps over the run (tp8 loop D32): decode tokens with a BG step in flight ";
            if (const size_t at = llog.rfind(key); at != std::string::npos)
                (void)std::sscanf(llog.c_str() + at + std::strlen(key), "%lld in %lf s = %*f tok/s, without %lld in %lf s", &tb, &sb, &tn, &sn);
            fprintf(stderr, "      decode tokens with a BG step in flight %lld in %.2f s, without %lld in %.2f s\n", tb, sb, tn, sn);
            CHECK(tb >= 0 && tn >= 0 && tb + tn > 0);
            CHECK(sb >= 0 && sn >= 0 && sb + sn > 0);
        }
        if (!a.lead_seg) {
            CHECK(steps < 0);   /* no M9 line without the boundaries */
            continue;
        }
        CHECK(llog.find("fn4 pp_lead_seg starts at ") != std::string::npos);
        CHECK_EQ(rings, a.rings2 ? 2 : 1);
        if (a.rings2) {
            CHECK(llog.find("RADIANCE_PP_LEAD_SEG_RINGS=2 -- two boundary rings") != std::string::npos);
            both_all += std::max(0LL, both);
        } else {
            CHECK_EQ(both, 0LL);
        }
        CHECK(now == (a.post2 ? std::atoi(a.post2) : std::atoi(a.form)));
        if (std::strcmp(a.form, "0") == 0) {
            CHECK_EQ(parts, 0LL);   /* form 0: every BG part whole */
        } else {
            CHECK(steps > 0);
            if (std::strcmp(a.cut, "2,3") == 0 && std::strcmp(a.form, "34") != 0) CHECK(parts > steps);
        }
        if ((std::atoi(a.form) & 15) == 2) {
            first_all += std::max(0LL, first);
            parts_all += std::max(0LL, parts);
        }
    }
    fprintf(stderr, "    form 2, all arms: %lld tails taken first while a BG step was in segments, %lld segments; two rings: %lld BG parts "
                    "began their segments beside another BG step's\n", first_all, parts_all, both_all);
    CHECK(first_all > 0);
    CHECK(both_all > 0);
    CHECK(parts_all > 0);
}

/* tp8 loop D49b (DECODE round 35): fn4 pp_lead_seg + 1024 x N -- LSP's segments only while the decode lanes' last steps decoded
 * <= N sequences (Scheduler::decoded_seqs summed over the decode lanes), the parts whole above. Every request's tokens are one
 * process's at 4 lanes BG 2 (FOL_ORDER 2) W(2,3): form 2 + 1024 x 63 (above every load: segments as form 2, the rule never acts),
 * form 2 + 1024 x 1 (the rule acts whenever two or more sequences decode) and the same POSTed back to 2 + 1024 x 63 between the
 * request sets (in process); and at 3 lanes BG 1 with N 1. */
TEST(lead_seg_load_rule_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { const char* form; const char* post; int lanes = 4; };
    long long load_all = 0, steps_all = 0;
    for (const Arm a : { Arm{ "64514", nullptr }, Arm{ "1026", nullptr }, Arm{ "1026", "64514" }, Arm{ "1026", nullptr, 3 } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.lanes == 3 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");   /* 3 lanes: one decode lane pair + BG 1 */
        for (const char* v : { "RADIANCE_PP_LEAD_SEG=1", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_SEG_AHEAD=0",
                               "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15",
                               "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        env.push_back(std::string("RADIANCE_PP_LEAD_SEG_FORM=") + a.form);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start("2,3", ex, env));
        const std::vector<std::vector<int32_t>> got = split_set(pp.port);
        if (a.post) {
            std::string out;
            Call c;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_lead_seg", std::atoi(a.post) } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, 200);
            if (st != 200) fprintf(stderr, "    POST pp_lead_seg %s: %d %s\n", a.post, st, out.c_str());
        }
        const std::vector<std::vector<int32_t>> got_b = burst_set(pp.port);
        if (a.post)   /* applied at the next step's release: one short request after it, so the run line reads the value */
            CHECK(!complete(pp.port, prompt_ids(7, 12), 4).empty());
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        REQUIRE_EQ(ref_b.size(), got_b.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) differ += ref[i] != got[i];
        for (size_t i = 0; i < ref_b.size(); ++i) differ += ref_b[i] != got_b[i];
        long long steps = -1, parts = -1, load = -1;
        int now = -1;
        if (const size_t at = llog.rfind(" BG steps ran their leader parts in "); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "two-node pipeline: %lld BG steps ran their leader parts in %lld segments", &steps,
                                  &parts);
        const char* key = " BG steps ran their parts whole by the decode load rule (+ 1024 x N, tp8 loop D49b)";
        if (const size_t at = llog.rfind(key); at != std::string::npos)
            if (const size_t b = llog.rfind(", ", at); b != std::string::npos) (void)std::sscanf(llog.c_str() + b, ", %lld BG", &load);
        if (const size_t nw = llog.rfind(" now (tp8 loop D32): "); nw != std::string::npos)
            if (const size_t at = llog.rfind("pp_lead_seg ", nw); at != std::string::npos)
                (void)std::sscanf(llog.c_str() + at, "pp_lead_seg %d now", &now);
        fprintf(stderr, "    %d lanes W(2,3) pp_lead_seg %s%s: %d of %zu requests differ; leader: %lld BG steps in %lld segments, %lld BG "
                        "steps whole by the load rule, pp_lead_seg %d at the end\n",
                a.lanes, a.form, a.post ? (std::string(" + POST ") + a.post).c_str() : "", differ, ref.size() + ref_b.size(), steps,
                parts, load, now);
        CHECK_EQ(differ, 0);
        if (differ || load < 0) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(llog.find("; starts with N = ") != std::string::npos);
        CHECK(load >= 0);
        CHECK_EQ(now, std::atoi(a.post ? a.post : a.form));
        if (std::strcmp(a.form, "64514") == 0) {   /* N 63 is above every load (8 sequences): the rule never acts, form 2's segments */
            CHECK_EQ(load, 0LL);
            CHECK(steps > 0);
            CHECK(parts > steps);
        }
        load_all += std::max(0LL, load);
        steps_all += std::max(0LL, steps);
    }
    fprintf(stderr, "    all arms: %lld BG steps whole by the load rule, %lld BG steps in segments\n", load_all, steps_all);
    CHECK(load_all > 0);   /* N 1: the rule acted while two or more sequences decoded */
}

/* tp8 loop D40 (DECODE round 28): fn4 pp_lead_seg + 8 (a BG step's tail whole: no tail boundary kept) and + 512 (the engine's
 * SP word, RadPpInfo.reserved[1] = RAD_PP_LSEG_SP, on the step's HEAD segments only -- the llama stand-in fails any other pass
 * that carries it). Every request's tokens are one process's at 4 lanes BG 2 (FOL_ORDER 2) W(2,3) (a head boundary, no tail one)
 * with form 2 + 8, 2 + 512, 2 + 8 + 512 POSTed to 2 between the request sets, and at W(1,2) (tail boundaries, no head one) with
 * 2 + 512 (no head segment: no word) and 2 + 8 (every tail whole: no segment at all). */
TEST(lead_seg_tail_whole_and_sp_word_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { const char* cut; const char* form; const char* post; };
    long long spseg_all = 0, tw8_all = 0;
    for (const Arm a : { Arm{ "2,3", "10", nullptr }, Arm{ "2,3", "514", nullptr }, Arm{ "2,3", "522", "2" },
                         Arm{ "1,2", "514", nullptr }, Arm{ "1,2", "10", nullptr } }) {
        std::vector<std::string> env = kSplitEnv;
        for (const char* v : { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_LEAD_SEG=1", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_SEG_AHEAD=0",
                               "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15",
                               "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        env.push_back(std::string("RADIANCE_PP_LEAD_SEG_FORM=") + a.form);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back("4");
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        const std::vector<std::vector<int32_t>> got = split_set(pp.port);
        if (a.post) {
            std::string out;
            Call c;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_lead_seg", std::atoi(a.post) } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, 200);
        }
        const std::vector<std::vector<int32_t>> got_b = burst_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        REQUIRE_EQ(ref_b.size(), got_b.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) differ += ref[i] != got[i];
        for (size_t i = 0; i < ref_b.size(); ++i) differ += ref_b[i] != got_b[i];
        long long steps = -1, parts = -1, spseg = -1, tw8 = -1;
        if (const size_t at = llog.rfind(" BG steps ran their leader parts in "); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "two-node pipeline: %lld BG steps ran their leader parts in %lld segments", &steps,
                                  &parts);
        const char* key = " head segments carried the SP word (+ 512), ";
        if (const size_t at = llog.rfind(key); at != std::string::npos)
            if (const size_t b = llog.rfind("; ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "; %lld head segments carried the SP word (+ 512), %lld BG steps kept", &spseg, &tw8);
        const bool tail_b = llog.find("and its tail at [none: whole]") == std::string::npos;
        fprintf(stderr, "    W(%s) pp_lead_seg %s%s: %d of %zu requests differ; leader: %lld BG steps in %lld segments, %lld head segments "
                        "with the SP word, %lld tails kept whole by + 8 (tail boundary declared: %d)\n",
                a.cut, a.form, a.post ? (std::string(" + POST ") + a.post).c_str() : "", differ, ref.size() + ref_b.size(), steps,
                parts, spseg, tw8, (int)tail_b);
        CHECK_EQ(differ, 0);
        if (differ || spseg < 0) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(llog.find("llama: the engine's SP word") == std::string::npos);
        CHECK(flog.find("llama: the engine's SP word") == std::string::npos);
        CHECK(spseg >= 0 && tw8 >= 0);
        CHECK(steps > 0);
        const int f = std::atoi(a.form);
        if (std::strcmp(a.cut, "1,2") == 0) CHECK_EQ(spseg, 0LL);   /* no head boundary: no head segment carries it */
        else if (f & 512) CHECK(spseg > 0);
        else CHECK_EQ(spseg, 0LL);
        if (!(f & 8)) CHECK_EQ(tw8, 0LL);
        else if (tail_b) CHECK(tw8 > 0);
        if (std::strcmp(a.cut, "1,2") == 0 && (f & 8)) CHECK_EQ(parts, 0LL);   /* no head boundary, the tail whole: no segment */
        spseg_all += std::max(0LL, spseg);
        tw8_all += std::max(0LL, tw8);
    }
    fprintf(stderr, "    all arms: %lld head segments with the SP word, %lld tails kept whole by + 8\n", spseg_all, tw8_all);
    CHECK(spseg_all > 0);
    CHECK(tw8_all > 0);
}

/* tp8 loop F75 (DECODE round 28; loop FINDINGS F75, COORDINATOR 20:06): the order levers of lq197's arm `all` that this branch
 * carries -- LSP (pp_lead_seg form 2, every boundary), P23s (RADIANCE_PP_BG_ROOM = MNBT + RADIANCE_PP_BG_JOIN_MS=250: batched BG
 * steps) and R9 (the follower's body reserve from layer 4) -- alone and in every pair / all three, with the KV copy on
 * (RADIANCE_LLAMA_PP_KVCOPY: X1 carries layer h - 1's KV, deepseek41's source 8 at W(10,32)) and the KV-copy check at every
 * trunk step, at W(2,5) of the six-layer llama (head boundary 1, follower segments 3 / 4), 4 lanes BG 2 FOL_ORDER 2, with
 * decoders, whole newcomers in bursts and LONG prompts (3-4 chunks of 700, lent between lanes): every request's tokens are one
 * process's and no check finds the copy different. (MERGE's pp_merge is not on this branch.) */
std::vector<std::vector<int32_t>> f75_set(int port) {
    std::vector<std::future<std::vector<int32_t>>> f;
    for (uint64_t s : { 71, 72, 73, 74 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 12), 160); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    for (uint64_t s : { 81, 82, 83 }) {   /* a burst of whole newcomers (P23s batches them) */
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 220 + 60 * (s - 81)), 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    for (uint64_t s : { 91, 92 }) {       /* long prompts: 3 / 4 chunks */
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 1500 + 700 * (s - 91)), 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    for (uint64_t s : { 84, 85, 86 }) {   /* newcomers beside the long ones */
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 300 + 50 * (s - 84)), 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    std::vector<std::vector<int32_t>> out;
    for (auto& x : f) out.push_back(x.get());
    return out;
}

/* tp8 loop F81: + the position-order guard's count (steps carrying a prompt piece that is not a whole fresh prompt run whole: > 0 over
 * the guarded LSP arms, 0 in 'all-ng' = pp_lead_seg + 65536, the F75 / F81 form without the guard, which segments one step more) */
TEST(f75_order_levers_alone_and_together_keep_the_kv_copy) {
    REQUIRE(world().ok);
    REQUIRE(world6().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "4096" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        one.model = world6().llama_rad;
        REQUIRE(one.start("", ext));
        ref = f75_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    /* tp8 loop F81: noguard = pp_lead_seg + 65536 (LSP without its position-order guard, the F75 / F81 form) */
    struct Arm { const char* name; bool lsp, p23, r9; bool noguard = false; };
    int bad = 0;
    long long guard_all = 0;
    for (const Arm a : { Arm{ "none", false, false, false }, Arm{ "LSP", true, false, false }, Arm{ "P23s", false, true, false },
                         Arm{ "R9", false, false, true }, Arm{ "LSP+P23s", true, true, false }, Arm{ "LSP+R9", true, false, true },
                         Arm{ "P23s+R9", false, true, true }, Arm{ "all", true, true, true }, Arm{ "all-ng", true, true, true, true } }) {
        std::vector<std::string> env = kSplitEnv;
        for (const char* v : { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_SEG_AHEAD=0",
                               "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15",
                               "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1", "RADIANCE_PP_LEAD_SEG=1",
                               "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_LEAD_SEG_RINGS=2" })
            env.push_back(v);
        env.push_back(a.lsp ? (a.noguard ? "RADIANCE_PP_LEAD_SEG_FORM=65538" : "RADIANCE_PP_LEAD_SEG_FORM=2") : "RADIANCE_PP_LEAD_SEG_FORM=0");
        if (a.p23) { env.push_back("RADIANCE_PP_BG_ROOM=700"); env.push_back("RADIANCE_PP_BG_JOIN_MS=250"); }
        if (a.r9) env.push_back("RADIANCE_PP_FOL_RESERVE=4");
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back("4");
        Serving pp;
        pp.model = world6().llama_rad;
        REQUIRE(pp.start("2,5", ex, env));
        const std::vector<std::vector<int32_t>> got = f75_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const bool notowner = flog.find("NOT the owner's bytes") != std::string::npos;
        long long steps = -1, parts = -1, cont = 0;
        if (const size_t at = llog.rfind(" BG steps ran their leader parts in "); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "two-node pipeline: %lld BG steps ran their leader parts in %lld segments", &steps,
                                  &parts);
        long long lent = 0;
        for (size_t at = llog.find(" chunk(s) planned by its lane "); at != std::string::npos; at = llog.find(" chunk(s) planned by its lane ", at + 1)) {
            long long ln = 0, n = 0;
            if (std::sscanf(llog.c_str() + at, " chunk(s) planned by its lane %lld, %lld lent", &ln, &n) == 2) lent += n;
            ++cont;
        }
        long long bg_n = -1, bg_newc = -1, bg_b2 = -1, held = -1;   /* P23's run line, R9's follower line */
        if (const size_t at = llog.rfind("two-node pipeline: BG steps over the run (RADIANCE_PP_BG_ROOM="); at != std::string::npos)
            if (const size_t b = llog.find("): ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "): %lld steps with %lld newcomers; %lld steps", &bg_n, &bg_newc, &bg_b2);
        if (const size_t at = flog.rfind("follower: body reserve "); at != std::string::npos)
            if (const size_t b = flog.find("): ", at); b != std::string::npos) (void)std::sscanf(flog.c_str() + b, "): %lld BG bodies held", &held);
        long long guard = -1;   /* tp8 loop F81: steps the position-order guard kept whole */
        const char* gkey = " steps ran their parts whole by the position-order guard";
        if (const size_t at = llog.rfind(gkey); at != std::string::npos)
            if (const size_t b = llog.rfind(", ", at); b != std::string::npos) guard = std::atoll(llog.c_str() + b + 2);
        fprintf(stderr, "    %-9s: %d of %zu requests differ; KV-copy checks %lld, %lld differ%s; leader: %lld BG steps in %lld segments; "
                        "%lld prompts planned by lanes, %lld chunks lent; P23: %lld BG steps, %lld newcomers, %lld with >= 2; R9: %lld bodies held; "
                        "F81 guard kept %lld steps whole\n",
                a.name, differ, ref.size(), checks, kdiff, notowner ? " (NOT the owner's bytes)" : "", steps, parts, cont, lent, bg_n, bg_newc,
                bg_b2, held, guard);
        if (a.lsp) {
            CHECK(guard >= 0);
            if (!a.noguard) guard_all += std::max(0LL, guard);
            if (a.noguard) CHECK_EQ(guard, 0LL);
        }
        if (a.p23) CHECK(bg_n > 0);
        if (a.r9) CHECK(held >= 0);
        CHECK_EQ(differ, 0);
        CHECK(!notowner);
        CHECK(checks > 0);
        if (differ || notowner) {
            ++bad;
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        }
    }
    fprintf(stderr, "    F81 position-order guard: %lld steps kept whole over the guarded LSP arms\n", guard_all);
    CHECK(guard_all > 0);   /* steps carrying a piece of a longer prompt reach LSP here (P23s or not) */
    CHECK_EQ(bad, 0);
}

/* tp8 loop P27: RADIANCE_PP_LEAD_SEG_SHIP=1 (with LEAD_SEG) -- a segmented head's frame goes to the follower once its last segment
 * has run on rank 0's card, not with that segment's issue; with RADIANCE_PP_LEAD_SEG_SHIP_TEST_WAIT_MS it is held that long past
 * the last issue too, so the frames the leader issues meanwhile (other lanes' heads) reach the follower AHEAD of it. Every
 * request's tokens are one process's at 3 lanes W(2,3) BG 1 (+ LEAD_SEG_AHEAD, + LEAD_SEG_MIXED: a decode lane's MIXED newcomer
 * step's frame held the same way), 4 lanes W(2,3) BG 2 (two BG lanes: two held frames at once), beside the follower's own
 * segments and D15's frame order; at W(1,2) (no head boundary) the switch is refused by name and the run is LEAD_SEG's. */
TEST(lead_seg_ship_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int k; bool ahead; bool mixed; const char* order; const char* wait; };
    long long shipped_all = 0, late_all = 0;
    for (const Arm a : { Arm{ 3, "2,3", 1, false, false, nullptr, "40" }, Arm{ 3, "2,3", 1, true, false, nullptr, "40" },
                         Arm{ 3, "2,3", 1, true, true, nullptr, "40" }, Arm{ 4, "2,3", 2, true, false, "3", "40" },
                         Arm{ 3, "2,3", 1, true, false, "7", nullptr }, Arm{ 3, "1,2", 1, true, false, nullptr, "40" } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        env.push_back("RADIANCE_PP_LEAD_SEG=1");
        env.push_back("RADIANCE_PP_LEAD_SEG_SHIP=1");
        if (a.ahead) env.push_back("RADIANCE_PP_LEAD_SEG_AHEAD=1");
        if (a.mixed) env.push_back("RADIANCE_PP_LEAD_SEG_MIXED=1");
        if (a.order) env.push_back(std::string("RADIANCE_PP_FOL_ORDER=") + a.order);
        if (a.wait) env.push_back(std::string("RADIANCE_PP_LEAD_SEG_SHIP_TEST_WAIT_MS=") + a.wait);
        for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15",
                               "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        const std::vector<std::vector<int32_t>> got = split_set(pp.port), got_b = burst_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        REQUIRE_EQ(ref_b.size(), got_b.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        for (size_t i = 0; i < ref_b.size(); ++i) {
            CHECK(!ref_b[i].empty());
            if (ref_b[i] != got_b[i]) ++differ;
        }
        long long steps = -1, parts = -1;
        if (const size_t at = llog.rfind(" BG steps ran their leader parts in "); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "two-node pipeline: %lld BG steps ran their leader parts in %lld segments", &steps,
                                  &parts);
        long long shipped = -1, ahead = -1, late = -1;
        double avg = -1, mx = -1;
        const char* key = " segmented heads' frames shipped after their last segment ran (RADIANCE_PP_LEAD_SEG_SHIP=1, tp8 loop P27): ";
        if (const size_t at = llog.rfind(key); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos) {
                shipped = std::atoll(llog.c_str() + b + std::strlen("two-node pipeline: "));
                (void)std::sscanf(llog.c_str() + at + std::strlen(key),
                                  "held past the last segment's issue %lf ms on average, the longest %lf; %lld other frames went "
                                  "ahead of them since their first segment, %lld of them", &avg, &mx, &ahead, &late);
            }
        const bool refused = std::strcmp(a.cut, "1,2") == 0;
        fprintf(stderr, "    SHIP%s%s%s%s, BG lanes %d, %d lanes W(%s): %d of %zu requests differ; %lld BG steps in %lld segments; %lld frames "
                        "shipped after the run (held %.2f ms avg, %.2f max past the last issue), %lld frames ahead since the first "
                        "segment, %lld after the last issue%s\n",
                a.ahead ? " + AHEAD" : "", a.mixed ? " + MIXED" : "", a.order ? (std::string(" + FOL_ORDER=") + a.order).c_str() : "",
                a.wait ? (std::string(" + TEST_WAIT ") + a.wait).c_str() : "", a.k, a.lanes, a.cut, differ, ref.size() + ref_b.size(),
                steps, parts, shipped, avg, mx, ahead, late, refused ? " (refused: no head boundary)" : "");
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        if (refused) {
            CHECK(llog.find("RADIANCE_PP_LEAD_SEG_SHIP=1 is not taken: no head boundary") != std::string::npos);
            CHECK_EQ(shipped, -1LL);
            continue;
        }
        CHECK(llog.find("RADIANCE_PP_LEAD_SEG_SHIP=1 -- a segmented head's frame goes") != std::string::npos);
        CHECK(steps > 0);
        CHECK(shipped > 0);
        CHECK(shipped <= steps);
        CHECK(late >= 0);
        CHECK(ahead >= late);
        if (a.wait) CHECK(mx >= 40.0);
        shipped_all += std::max(0LL, shipped);
        late_all += std::max(0LL, late);
    }
    fprintf(stderr, "    frames shipped after their head ran, all arms: %lld; other frames ahead of them after the last issue: %lld\n",
            shipped_all, late_all);
    CHECK(shipped_all > 0);
    CHECK(late_all > 0);   /* the reorder the switch makes did happen, and the tokens stayed one process's */
}

/* tp8 loop P28: RADIANCE_PP_BAND=1 (the leader) with the plugin's band (the llama stand-in RADIANCE_LLAMA_PP_BAND=1, a band of
 * one layer) -- a BG lane's step of fresh prompts runs as a band pass: the leader's head over [0, h + 1), its frame marked, the
 * follower from h + 1 after storing layer h's k / v from the band X1 into its own cache; every other pass is W(h, t)'s, and the
 * follower decodes layer h from that cache afterwards. Every request's tokens are one process's at 3 lanes W(1,3) BG 1 (whole and
 * with the follower's one-layer segments), 4 lanes W(1,3) BG 2, and + the leader's segments (LEAD_SEG: a band head runs whole). */
TEST(band_passes_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; int k; bool fseg; bool lseg; bool skip = false; const char* min_seqs = nullptr; };
    long long band_all = 0, low_all = 0;
    int skip_differ = 0;
    for (const Arm a : { Arm{ 3, 1, false, false }, Arm{ 3, 1, true, false }, Arm{ 4, 2, true, false }, Arm{ 3, 1, true, true },
                         Arm{ 3, 1, false, false, true }, Arm{ 3, 1, true, false, false, "1000" } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        env.push_back("RADIANCE_LLAMA_PP_BAND=1");
        env.push_back("RADIANCE_PP_BAND=1");
        env.push_back("RADIANCE_PP_READY_FIRST=1");
        if (a.fseg)
            for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15" })
                env.push_back(v);
        if (a.lseg) { env.push_back("RADIANCE_PP_LEAD_SEG=1"); env.push_back("RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15"); }
        if (a.skip) env.push_back("RADIANCE_PP_TEST_BAND_SKIP=1");   /* negative control: the follower leaves the band's KV out */
        if (a.min_seqs) env.push_back(std::string("RADIANCE_PP_BAND_MIN_SEQS=") + a.min_seqs);   /* never reached here: no band pass */
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start("1,3", ex, env));
        const std::vector<std::vector<int32_t>> got = split_set(pp.port), got_b = burst_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        REQUIRE_EQ(ref_b.size(), got_b.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        for (size_t i = 0; i < ref_b.size(); ++i) {
            CHECK(!ref_b[i].empty());
            if (ref_b[i] != got_b[i]) ++differ;
        }
        long long band = -1;
        const char* key = " lane steps ran as band passes (RADIANCE_PP_BAND=1, tp8 loop P28)";
        if (const size_t at = llog.rfind(key); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                band = std::atoll(llog.c_str() + b + std::strlen("two-node pipeline: "));
        fprintf(stderr, "    BAND (llama stand-in, one layer), %d lanes BG %d W(1,3)%s%s%s: %d of %zu requests differ; %lld lane steps ran as "
                        "band passes\n", a.lanes, a.k, a.fseg ? " + follower segments" : "", a.lseg ? " + LEAD_SEG" : "",
                a.skip ? " + the store LEFT OUT (negative control)" : "", differ, ref.size() + ref_b.size(), band);
        if (a.skip) {
            skip_differ = differ;
            CHECK(band > 0);
            continue;
        }
        CHECK_EQ(differ, 0);
        if (a.min_seqs) {   /* RADIANCE_PP_BAND_MIN_SEQS above the load: every fresh BG step stays W(h, t)'s, and is counted */
            long long low = -1;
            const char* lk = " fresh BG steps ran W(h, t)'s under RADIANCE_PP_BAND_MIN_SEQS=";
            if (const size_t at = llog.rfind(lk); at != std::string::npos)
                if (const size_t b = llog.rfind("; ", at); b != std::string::npos) low = std::atoll(llog.c_str() + b + 2);
            fprintf(stderr, "    + RADIANCE_PP_BAND_MIN_SEQS=%s: %lld band passes, %lld fresh BG steps kept W(1,3)'s\n", a.min_seqs, band, low);
            CHECK_EQ(band, 0LL);
            CHECK(low > 0);
            low_all += std::max(0LL, low);
            continue;
        }
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(llog.find("RADIANCE_PP_BAND=1 -- a BG lane's step of fresh prompts runs as a band pass") != std::string::npos);
        CHECK(band > 0);
        band_all += std::max(0LL, band);
    }
    fprintf(stderr, "    band passes, all arms: %lld; the negative control: %d requests differ\n", band_all, skip_differ);
    CHECK(band_all > 0);
    CHECK(skip_differ > 0);   /* the test sees a band pass whose KV did not reach the decode owner */
}

/* tp8 loop D39 (RADIANCE_PP_TAIL_BAND=1 on the leader, RADIANCE_LLAMA_PP_TBAND=1 on both): a BG step of fresh prompts runs as a
 * TAIL band pass -- the follower over [1, 2) of W(1,3), X2 at 2, then only layer 2's k / v from its own rows into its own cache
 * (the layer's first ops at the same rows); the leader's tail from 2 (layer 2 declared there too) -- and every request's tokens
 * are one process's at 2 lanes BG 1, 3 lanes BG 1 (whole, + follower segments), 4 lanes BG 2 (FOL_ORDER 2); negative control: the
 * follower leaves the k / v stores out (RADIANCE_PP_TEST_TBAND_SKIP=1) -> requests differ (the decode owner reads keys it never
 * got). Step 2c (DECODE round 31): fn4 pp_tband, the leader's in-process control -- 0 before the first set (its fresh BG steps run
 * W(1,3)'s, the band layer declared: counted on the end line), 1 before the second (tail band passes again), the same tokens; and
 * without RADIANCE_PP_TAIL_BAND the leader refuses pp_tband 1 by name (400) and runs no tail band pass. */
TEST(tail_band_passes_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    /* sw: 0 = fn4 pp_tband 0 then 1 (the in-process control), 1 = pp_tband 1 refused (RADIANCE_PP_TAIL_BAND unset), -1 none */
    struct Arm { int lanes; int k; bool fseg; bool fo2 = false; bool skip = false; int sw = -1; };
    long long tb_all = 0, off_all = 0;
    int skip_differ = 0;
    for (const Arm a : { Arm{ 3, 1, false }, Arm{ 3, 1, true }, Arm{ 4, 2, true, true }, Arm{ 2, 1, false },
                         Arm{ 3, 1, true, false, false, 0 }, Arm{ 3, 1, false, false, false, 1 }, Arm{ 3, 1, false, false, true } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        env.push_back("RADIANCE_LLAMA_PP_TBAND=1");
        if (a.sw != 1) env.push_back("RADIANCE_PP_TAIL_BAND=1");
        env.push_back("RADIANCE_PP_READY_FIRST=1");
        if (a.fseg)
            for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15" })
                env.push_back(v);
        if (a.fo2) env.push_back("RADIANCE_PP_FOL_ORDER=2");
        if (a.skip) env.push_back("RADIANCE_PP_TEST_TBAND_SKIP=1");
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start("1,3", ex, env));
        auto post = [&](int v, int want) {   /* step 2c: fn4 pp_tband on the leader */
            std::string out;
            Call c;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_tband", v } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, want);
            if (st != want) fprintf(stderr, "    POST pp_tband %d: %d %s\n", v, st, out.c_str());
            if (want == 400) CHECK(out.find("RADIANCE_PP_TAIL_BAND=1 on the leader at start") != std::string::npos);
        };
        if (a.sw == 0) post(0, 200);
        if (a.sw == 1) post(1, 400);
        const std::vector<std::vector<int32_t>> got = split_set(pp.port);
        if (a.sw == 0) post(1, 200);
        const std::vector<std::vector<int32_t>> got_b = burst_set(pp.port);
        /* loop lq215 (DECODE round 32): the kit's arm undo POSTs the start's read-back, -1 = the start's RADIANCE_PP_TAIL_BAND --
         * taken with and without a tail band */
        if (a.sw >= 0) post(-1, 200);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        REQUIRE_EQ(ref_b.size(), got_b.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        for (size_t i = 0; i < ref_b.size(); ++i) {
            CHECK(!ref_b[i].empty());
            if (ref_b[i] != got_b[i]) ++differ;
        }
        long long tb = -1;
        const char* key = " lane steps ran as tail band passes (RADIANCE_PP_TAIL_BAND=1, tp8 loop D39)";
        if (const size_t at = llog.rfind(key); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                tb = std::atoll(llog.c_str() + b + std::strlen("two-node pipeline: "));
        long long off = -1;   /* step 2c: fresh BG steps fn4 pp_tband 0 kept W(1,3)'s */
        if (const size_t at = llog.rfind(" fresh BG steps ran W(h, t)'s under fn4 pp_tband 0"); at != std::string::npos)
            if (const size_t b = llog.rfind("; ", at); b != std::string::npos) off = std::atoll(llog.c_str() + b + 2);
        fprintf(stderr, "    TAIL BAND (llama stand-in, one layer), %d lanes BG %d W(1,3)%s%s%s%s: %d of %zu requests differ; %lld lane steps "
                        "ran as tail band passes, %lld fresh BG steps W(1,3)'s under pp_tband 0\n", a.lanes, a.k,
                a.fseg ? " + follower segments" : "", a.fo2 ? " + FOL_ORDER 2" : "",
                a.sw == 0 ? " + fn4 pp_tband 0 (first set) / 1 (second)" : a.sw == 1 ? " WITHOUT RADIANCE_PP_TAIL_BAND (pp_tband 1 refused)" : "",
                a.skip ? " + the k / v stores LEFT OUT (negative control)" : "", differ, ref.size() + ref_b.size(), tb, off);
        if (a.skip) {
            skip_differ = differ;
            CHECK(tb > 0);
            continue;
        }
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK_EQ(differ, 0);
        if (a.sw == 1) {   /* not taken: no tail band pass, no end line */
            CHECK(llog.find("RADIANCE_PP_TAIL_BAND=1 -- a BG lane's step of fresh prompts runs as a tail band pass") == std::string::npos);
            CHECK(tb < 0);
            continue;
        }
        CHECK(llog.find("RADIANCE_PP_TAIL_BAND=1 -- a BG lane's step of fresh prompts runs as a tail band pass") != std::string::npos);
        CHECK(tb > 0);
        if (a.sw == 0) {
            CHECK(off > 0);
            off_all += std::max(0LL, off);
        } else {
            CHECK_EQ(off, 0LL);
        }
        tb_all += std::max(0LL, tb);
    }
    fprintf(stderr, "    tail band passes, all arms: %lld; kept W(1,3)'s under pp_tband 0: %lld; the negative control: %d requests differ\n",
            tb_all, off_all, skip_differ);
    CHECK(tb_all > 0);
    CHECK(off_all > 0);
    CHECK(skip_differ > 0);
}

/* tp8 loop D39j2 step 1 (DECODE round 32, QUEUE D39j2): the engine's tail band at DEPTH 2 -- RADIANCE_LLAMA_PP_TBAND=2 declares
 * layers t - 2 and t - 1 on the leader too; a BG step of fresh prompts runs W(0,3) as the follower over [0, 1), X2 at 1, then layer 1
 * whole and layer 2's k / v from its own rows (the decode owner's keys of both band layers; llama's attention is not windowed, so
 * the stand-in saves nothing -- this proves the engine's j = 2 plumbing: frames, the follower's pass end, the leader's tail from
 * t - 2, the KV of both layers on the owner), the leader's tail from 1: every request's tokens = one process's at 3 lanes BG 1
 * (whole, + follower segments) and 4 lanes BG 2 (FOL_ORDER 2); negative control: the follower's stores left out -> requests differ. */
TEST(tail_band_at_depth_two_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; int k; bool fseg; bool fo2 = false; bool skip = false; };
    long long tb_all = 0;
    int skip_differ = 0;
    for (const Arm a : { Arm{ 3, 1, false }, Arm{ 3, 1, true }, Arm{ 4, 2, true, true }, Arm{ 3, 1, false, false, true } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        env.push_back("RADIANCE_LLAMA_PP_TBAND=2");
        env.push_back("RADIANCE_PP_TAIL_BAND=1");
        env.push_back("RADIANCE_PP_READY_FIRST=1");
        if (a.fseg)
            for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15" })
                env.push_back(v);
        if (a.fo2) env.push_back("RADIANCE_PP_FOL_ORDER=2");
        if (a.skip) env.push_back("RADIANCE_PP_TEST_TBAND_SKIP=1");
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start("0,3", ex, env));
        const std::vector<std::vector<int32_t>> got = split_set(pp.port);
        const std::vector<std::vector<int32_t>> got_b = burst_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        REQUIRE_EQ(ref_b.size(), got_b.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            if (ref[i] != got[i]) ++differ;
        for (size_t i = 0; i < ref_b.size(); ++i)
            if (ref_b[i] != got_b[i]) ++differ;
        long long tb = -1;
        const char* key = " lane steps ran as tail band passes (RADIANCE_PP_TAIL_BAND=1, tp8 loop D39)";
        if (const size_t at = llog.rfind(key); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                tb = std::atoll(llog.c_str() + b + std::strlen("two-node pipeline: "));
        fprintf(stderr, "    TAIL BAND DEPTH 2 (llama stand-in), %d lanes BG %d W(0,3)%s%s%s: %d of %zu requests differ; %lld lane steps ran as "
                        "tail band passes\n", a.lanes, a.k, a.fseg ? " + follower segments" : "", a.fo2 ? " + FOL_ORDER 2" : "",
                a.skip ? " + the k / v stores LEFT OUT (negative control)" : "", differ, ref.size() + ref_b.size(), tb);
        CHECK(tb > 0);
        if (a.skip) {
            skip_differ = differ;
            continue;
        }
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK_EQ(differ, 0);
        /* the engine's start line names the depth: the follower's pass ends at t - 2 = 1 */
        CHECK(llog.find("RADIANCE_PP_TAIL_BAND=1 -- a BG lane's step of fresh prompts runs as a tail band pass") != std::string::npos);
        tb_all += std::max(0LL, tb);
    }
    fprintf(stderr, "    depth-2 tail band passes, all arms: %lld; the negative control: %d requests differ\n", tb_all, skip_differ);
    CHECK(tb_all > 0);
    CHECK(skip_differ > 0);
}

/* tp8 loop D46 step 1 (DECODE round 33): the tail band's COPY -- with RADIANCE_LLAMA_PP_TBAND_COPY=1 beside TBAND=1 every pass that is
 * no tail band pass carries layer t - 1's q|k|v rows in X2 and the leader stores its k / v into its own layer t - 1 cache, so the
 * leader holds that layer's cache of every sequence, and fn4 pp_tband 3 / RADIANCE_PP_TAIL_BAND=3 runs a DECODE lane's step as a
 * tail band pass too while a BG step is in flight (the leader's layer t - 1 reads its own cache). At W(1,3) of the four-layer llama
 * (band layer 2), with S6's X1 copy and the KV-copy check on every trunk step (now two copies: layer 0 on the follower, layer 2 on
 * the leader): every request's tokens are one process's at 3 lanes BG 1 (+ follower segments), 4 lanes BG 2 FOL_ORDER 2, pp_tband 1
 * then 3 by POST in one process (the in-process control), and no check differs; decode lanes' steps ran as band passes (> 0).
 * Negative control: the leader's store left out (RADIANCE_PP_TEST_TCOPY_SKIP=1) -> tokens differ or the check names the copy. No
 * copy declared: RADIANCE_PP_TAIL_BAND=3 runs as 1 (named) and a POST of 3 is refused. tp8 loop D50: fn4 pp_tband 4 (decode steps
 * band in clean stretches too: band passes with no BG step in flight > 0), RADIANCE_PP_TAIL_BAND=1028 (4 + 1024 x 1: the load rule
 * judges clean steps) and 64516 (N = 63: every clean step kept W(1,3)'s, BG stretches still band) -- the same tokens. */
TEST(tail_band_copy_runs_decode_lane_steps_as_band_passes_with_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    /* sw: 13 = POST pp_tband 1 before the first set and 3 before the second; nocopy = TBAND_COPY unset (3 runs as 1, POST 3 refused) */
    /* tp8 loop D50: tb = the start's RADIANCE_PP_TAIL_BAND (3; 1028 = 4 + 1024 x 1), tv = fn4 pp_tband POSTed before the first set
     * (4 = 3 in every stretch: decode band passes with no BG step in flight) */
    /* tp8 loop D51: bound = RADIANCE_PP_TAIL_BAND=5 with the follower's load report (RADIANCE_PP_NODE_IDLE=1 + RADIANCE_PP_LOAD_REPORT_MS
     * on both: the follower reports, the leader reads its own share) -- the band follows the measured bound */
    /* tp8 loop D63: xenv = more start env on both nodes (space-separated): START DC8's all-levers arm on the stand-in -- form 5 + D62's
     * idle-lane split + D61's 1812 (barrier / drafter end / frame) + D63's 1-us timer slack */
    /* tp8 loop D65: bsw = fn4 pp_tband_bound POSTed before the first set (then 3000 = a 3-s window with H 0 before the second, -1 at
     * the end): the window / hysteresis in process on both nodes */
    struct Arm { int lanes; int k; bool fseg; bool fo2 = false; bool skip = false; int sw = -1; bool nocopy = false; const char* tb = "3";
                 int tv = -1; bool bound = false; const char* xenv = nullptr; int bsw = 0; };
    long long dec_all = 0, clean_all = 0, low_all = 0;
    int skip_bad = 0;
    for (const Arm a : { Arm{ 3, 1, false }, Arm{ 3, 1, true }, Arm{ 4, 2, true, true }, Arm{ 3, 1, true, false, false, 13 },
                         Arm{ 3, 1, false, false, false, -1, true }, Arm{ 3, 1, false, false, true },
                         Arm{ 3, 1, true, false, false, -1, false, "3", 4 }, Arm{ 4, 2, true, true, false, -1, false, "1028" },
                         Arm{ 3, 1, false, false, false, -1, false, "64516" },
                         Arm{ 3, 1, true, false, false, -1, false, "5", -1, true },
                         Arm{ 4, 2, true, true, false, -1, false, "5", -1, true, "RADIANCE_PP_BG_SPLIT=2 RADIANCE_HOST_SPIN=1812 RADIANCE_HOST_SLACK=1" },
                         Arm{ 3, 1, true, false, false, -1, false, "5", -1, true, nullptr, 20 },
                         Arm{ 4, 2, true, true, false, -1, false, "5", -1, true, "RADIANCE_PP_BG_SPLIT=2 RADIANCE_HOST_SPIN=1812 RADIANCE_HOST_SLACK=1", 200050 } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        env.push_back(std::string("RADIANCE_PP_TAIL_BAND=") + a.tb);
        for (const char* v : { "RADIANCE_LLAMA_PP_TBAND=1", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" })
            env.push_back(v);
        if (!a.nocopy) env.push_back("RADIANCE_LLAMA_PP_TBAND_COPY=1");
        if (a.fseg)
            for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15" })
                env.push_back(v);
        if (a.fo2) env.push_back("RADIANCE_PP_FOL_ORDER=2");
        if (a.skip) env.push_back("RADIANCE_PP_TEST_TCOPY_SKIP=1");
        if (a.bound)
            for (const char* v : { "RADIANCE_PP_NODE_IDLE=1", "RADIANCE_PP_LOAD_REPORT_MS=5", "RADIANCE_PP_TBAND_BOUND_MS=100" })
                env.push_back(v);
        if (a.xenv) {
            std::string w;
            for (const char* c = a.xenv;; ++c) {
                if (*c == ' ' || !*c) { if (!w.empty()) env.push_back(w); w.clear(); if (!*c) break; } else w += *c;
            }
        }
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start("1,3", ex, env));
        auto post = [&](int v, int want, const char* why) {
            std::string out;
            Call c;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_tband", v } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, want);
            if (st != want) fprintf(stderr, "    POST pp_tband %d: %d %s\n", v, st, out.c_str());
            if (why) CHECK(out.find(why) != std::string::npos);
        };
        if (a.sw == 13) post(1, 200, nullptr);
        if (a.nocopy) post(3, 400, "the plugin declared no tail band copy");
        if (a.nocopy) post(4, 400, "the plugin declared no tail band copy");   /* tp8 loop D50 */
        if (a.tv > 0) post(a.tv, 200, nullptr);
        auto postb = [&](int v, int want) {   /* tp8 loop D65 */
            std::string out;
            Call c;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_tband_bound", v } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, want);
            if (st != want) fprintf(stderr, "    POST pp_tband_bound %d: %d %s\n", v, st, out.c_str());
            if (want == 400) CHECK(out.find("pp_tband_bound takes -1 / 0") != std::string::npos);
        };
        if (a.bsw > 0) {
            postb(19, 400);
            postb(a.bsw, 200);
        }
        const std::vector<std::vector<int32_t>> got = split_set(pp.port);
        long long dec_mid = -1;
        if (a.sw == 13) post(3, 200, nullptr);
        if (a.bsw > 0) postb(3000, 200);
        const std::vector<std::vector<int32_t>> got_b = burst_set(pp.port);
        if (a.sw >= 0 || a.tv > 0) post(-1, 200, nullptr);
        if (a.bsw > 0) postb(-1, 200);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        REQUIRE_EQ(ref_b.size(), got_b.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        for (size_t i = 0; i < ref_b.size(); ++i) {
            CHECK(!ref_b[i].empty());
            if (ref_b[i] != got_b[i]) ++differ;
        }
        long long tb = -1, dec = -1, dskip = -1, held = -1;
        const char* key = " lane steps ran as tail band passes (RADIANCE_PP_TAIL_BAND=1, tp8 loop D39)";
        if (const size_t at = llog.rfind(key); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                tb = std::atoll(llog.c_str() + b + std::strlen("two-node pipeline: "));
        const char* dkey = " decode lanes' steps ran as tail band passes while a BG step was in flight (pp_tband 3, tp8 loop D46); ";
        if (const size_t at = llog.rfind(dkey); at != std::string::npos) {
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                dec = std::atoll(llog.c_str() + b + std::strlen("two-node pipeline: "));
            (void)std::sscanf(llog.c_str() + at + std::strlen(dkey), "%lld such steps kept W(h, t)'s for a sequence whose band state the "
                                                                     "leader does not hold; %lld sequences held", &dskip, &held);
        }
        long long dclean = -1, dlow = -1;   /* tp8 loop D50 */
        const char* ckey = " of the band passes had no BG step in flight (pp_tband 4, tp8 loop D50), ";
        if (const size_t at = llog.rfind(ckey); at != std::string::npos) {
            if (const size_t b = llog.rfind("; ", at); b != std::string::npos) dclean = std::atoll(llog.c_str() + b + 2);
            dlow = std::atoll(llog.c_str() + at + std::strlen(ckey));
        }
        (void)dec_mid;
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const bool notowner = flog.find("NOT the owner's bytes") != std::string::npos;
        const bool copy2 = flog.find("layer 2,") != std::string::npos;   /* the check named the band layer's copy */
        if (a.xenv) fprintf(stderr, "    + %s (START DC8's t5all on the stand-in, tp8 loop D63)\n", a.xenv);
        fprintf(stderr, "    TAIL COPY (llama stand-in), %d lanes BG %d W(1,3), TAIL_BAND=%s%s%s%s%s%s%s: %d of %zu requests differ; %lld lane steps "
                        "ran as tail band passes, %lld of them decode lanes' (pp_tband 3 / 4), %lld kept W(1,3)'s for a sequence not held, %lld "
                        "held; %lld band passes with no BG step in flight, %lld clean steps kept W(1,3)'s at a load <= N (D50); KV-copy checks "
                        "%lld, %lld differ%s%s\n", a.lanes, a.k, a.tb, a.fseg ? " + follower segments" : "", a.fo2 ? " + FOL_ORDER 2" : "",
                a.sw == 13 ? " + fn4 pp_tband 1 (first set) / 3 (second)" : "", a.tv > 0 ? " + fn4 pp_tband 4 (both sets)" : "",
                a.nocopy ? " WITHOUT the copy (3 runs as 1)" : "", a.skip ? " + the leader's store LEFT OUT (negative control)" : "", differ,
                ref.size() + ref_b.size(), tb, dec, dskip, held, dclean, dlow, checks, kdiff, notowner ? " (NOT the owner's bytes)" : "",
                copy2 ? "; layer 2 checked" : "");
        if (a.skip) {
            skip_bad = differ + (notowner ? 1 : 0);
            CHECK(dec > 0);
            continue;
        }
        if (differ || notowner) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK_EQ(differ, 0);
        CHECK(!notowner);
        CHECK(checks > 0);
        CHECK_EQ(kdiff, 0LL);
        CHECK(tb > 0);
        if (a.nocopy) {
            CHECK(llog.find("RADIANCE_PP_TAIL_BAND=3 runs as 1: the plugin declared no tail band copy") != std::string::npos);
            CHECK(dec < 0);   /* no copy: no D46 line */
            continue;
        }
        CHECK(copy2);
        CHECK(llog.find("the plugin keeps the tail band layers' state on the leader for every sequence") != std::string::npos);
        CHECK(a.bound ? dec >= 0 : dec > 0);   /* tp8 loop D51: under 5 the measured bound may keep every step on the follower */
        dec_all += std::max(0LL, dec);
        CHECK(dclean >= 0);   /* tp8 loop D50: the run line's counters */
        CHECK(dlow >= 0);
        {   /* ... and the tail band line (periodic at RADIANCE_PP_BGRATE_LINE_S, here the run's end): the same counts + the judged steps */
            long long judged = -1, tbn = -1, tbc = -1;
            const char* tkey = "two-node pipeline: tail band over the run (tp8 loop D46 / D50): ";
            if (const size_t at = llog.rfind(tkey); at != std::string::npos)
                (void)std::sscanf(llog.c_str() + at + std::strlen(tkey), "%lld decode lanes' steps judged, %lld ran as tail band passes (%lld",
                                  &judged, &tbn, &tbc);
            CHECK(judged >= dec);
            CHECK(judged > 0);
            CHECK_EQ(tbn, dec);
            CHECK_EQ(tbc, dclean);
        }
        if (a.tv == 4) CHECK(dclean > 0);   /* 4: decode band passes with no BG step in flight */
        if (a.tv < 0 && std::strcmp(a.tb, "3") == 0) {
            CHECK_EQ(dclean, 0LL);   /* 3: only while a BG step is in flight */
            CHECK_EQ(dlow, 0LL);
        }
        if (std::strcmp(a.tb, "1028") == 0) {
            CHECK(llog.find("RADIANCE_PP_TAIL_BAND=1028 from the start (N = 1)") != std::string::npos);
            CHECK(dclean + dlow > 0);   /* the load rule judged clean steps */
        }
        if (std::strcmp(a.tb, "64516") == 0) {   /* N = 63: the load never above it -- every clean step kept W(1,3)'s, BG ones band */
            CHECK(llog.find("RADIANCE_PP_TAIL_BAND=64516 from the start (N = 63)") != std::string::npos);
            CHECK(dlow > 0);
            CHECK_EQ(dclean, 0LL);
        }
        if (a.bound) {   /* tp8 loop D51: the follower's load reports reached the leader and decided decode steps */
            long long jn = -1, jb = -1, jk = -1, jf = -1;
            unsigned long long rep = 0;
            const char* bkey = "two-node pipeline: the tail band by the measured bound over the run (fn4 pp_tband 5, tp8 loop D51): ";
            if (const size_t at = llog.rfind(bkey); at != std::string::npos) {
                (void)std::sscanf(llog.c_str() + at + std::strlen(bkey), "%lld decode lanes' steps judged by it, %lld banded (the follower "
                                  "busier), %lld kept the band layer on the follower (the leader busier), %lld fell back", &jn, &jb, &jk, &jf);
                if (const size_t r = llog.find("load reports came", at); r != std::string::npos)
                    if (const size_t b = llog.rfind("; ", r); b != std::string::npos) rep = std::strtoull(llog.c_str() + b + 2, nullptr, 10);
            }
            fprintf(stderr, "    BOUND (pp_tband 5): %lld decode steps judged by the measured bound, %lld banded, %lld kept on the follower, "
                            "%lld fell back to 3's rule; %llu load reports came\n", jn, jb, jk, jf, rep);
            CHECK(flog.find("RADIANCE_PP_LOAD_REPORT_MS=5 -- this node's card working share") != std::string::npos);
            CHECK(llog.find("fn4 pp_tband 5 runs a held decode lane's step as a tail band pass while the FOLLOWER's card") != std::string::npos);
            CHECK(llog.find("RADIANCE_PP_TAIL_BAND=5 from the start") != std::string::npos);
            CHECK(rep > 0);
            CHECK(jn > 0);
            CHECK_EQ(jn, jb + jk);
            CHECK(jf >= 0);
        }
        if (a.bsw > 0) {   /* tp8 loop D65: both nodes applied each value; the leader's last judge used 3000 / 0, the follower's report followed */
            const std::string bs = std::to_string(a.bsw);
            CHECK(llog.find("fn4: switches pp_tband_bound=" + bs + " applied") != std::string::npos);
            CHECK(llog.find("fn4: switches pp_tband_bound=3000 applied") != std::string::npos);
            CHECK(flog.find("fn4: switches pp_tband_bound=" + bs + " applied") != std::string::npos);
            CHECK(flog.find("fn4: switches pp_tband_bound=3000 applied") != std::string::npos);
            CHECK(flog.find("follower: the load report now covers this node's last " + std::to_string(a.bsw % 10000) + " ms (fn4 pp_tband_bound") !=
                  std::string::npos);
            CHECK(flog.find("follower: the load report now covers this node's last 3000 ms (fn4 pp_tband_bound") != std::string::npos);
            CHECK(llog.find("over 3000 ms windows, hysteresis 0 permille") != std::string::npos);
            CHECK(llog.find("(window / hysteresis from fn4 pp_tband_bound 3000, tp8 loop D65)") != std::string::npos);
            fprintf(stderr, "    + fn4 pp_tband_bound %d (first set) / 3000 (second) / -1, both nodes (tp8 loop D65)\n", a.bsw);
        } else if (a.bound) {   /* tp8 loop D65: unset = the start's window, no D65 line on either node */
            CHECK(llog.find("over 100 ms windows, hysteresis 20 permille") != std::string::npos);
            CHECK(llog.find("tp8 loop D65") == std::string::npos);
            CHECK(flog.find("tp8 loop D65") == std::string::npos);
        }
        if (a.xenv) {   /* tp8 loop D63: the three start values reached both nodes (each node's own threads / the leader's lanes) */
            CHECK(llog.find("'s sleeps: ") != std::string::npos);   /* host_slack 1 counted the leader's sleeps */
            CHECK(flog.find("'s sleeps: ") != std::string::npos);
            CHECK(llog.find("host_spin 1812's waits: ") != std::string::npos);
        }
        clean_all += std::max(0LL, dclean);
        low_all += std::max(0LL, dlow);
    }
    fprintf(stderr, "    all arms: %lld decode lanes' steps as tail band passes (%lld with no BG step in flight, %lld clean steps kept W(1,3)'s "
                    "by the load rule); negative control: %d requests differ / copy named\n", dec_all, clean_all, low_all, skip_bad);
    CHECK(dec_all > 0);
    CHECK(clean_all > 0);
    CHECK(skip_bad > 0);
}

/* tp8 loop D39 step 2c (DECODE round 31): the tail band in BEST's pipeline shape -- the six-layer llama at W(2,5) (the leader declares
 * layer 4 too), 4 lanes BG 2, FOL_ORDER 2, the follower's segments at every layer, the KV copy (X1 carries layer 1's KV = deepseek41's
 * source 8 at W(10,32)) with its check at EVERY trunk step, over F75's set (decoders, a burst of whole newcomers, long prompts of 3 / 4
 * chunks: their first chunks are band steps, the rest W(2,5)'s, newcomers beside them): every request's tokens = one process's and
 * the copy = the owner's bytes, with the band alone, with P23s's batched BG steps (several fresh prompts in ONE band pass), and with
 * fn4 pp_tband 0 then 1 in process (the control: the same tokens, fewer band passes). Every arm then serves ONE LONE long prompt
 * (1,900 rows: three chunks on its home decode lane, no decoder beside it -- the cold cells' shape). D39b: RADIANCE_PP_TAIL_BAND=2
 * bands those prompt-only steps on any lane, the later chunks while every chunk of the prompt was banded (the leader then holds
 * layer 4's KV of all its rows): the same tokens and copy, band passes with a later chunk > 0; negative control
 * RADIANCE_PP_TEST_TBAND_CONT_ONLY=1 (later chunks banded, first chunks not: the leader's layer 4 reads KV it never wrote) -> differ. */
TEST(d39_tail_band_keeps_one_process_tokens_and_the_kv_copy_in_bests_shape) {
    REQUIRE(world().ok);
    REQUIRE(world6().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "4096" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        one.model = world6().llama_rad;
        REQUIRE(one.start("", ext));
        ref = f75_set(one.port);
        ref.push_back(complete(one.port, prompt_ids(97, 1900), 12));   /* D39b: the lone long prompt */
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { const char* name; bool p23; bool sw; const char* tbv = "1"; bool cont_only = false; };
    long long tb_all = 0, cont_all = 0;
    int ctl_differ = 0;
    for (const Arm a : { Arm{ "band", false, false }, Arm{ "band+P23s", true, false }, Arm{ "band, pp_tband 0 / 1", false, true },
                         Arm{ "band 2 (later chunks)", false, false, "2" }, Arm{ "band 2, CONT_ONLY (ctl)", false, false, "2", true } }) {
        std::vector<std::string> env = kSplitEnv;
        for (const char* v : { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_SEG_AHEAD=0",
                               "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15",
                               "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1", "RADIANCE_LLAMA_PP_TBAND=1" })
            env.push_back(v);
        env.push_back(std::string("RADIANCE_PP_TAIL_BAND=") + a.tbv);
        if (a.cont_only) env.push_back("RADIANCE_PP_TEST_TBAND_CONT_ONLY=1");
        if (a.p23) { env.push_back("RADIANCE_PP_BG_ROOM=700"); env.push_back("RADIANCE_PP_BG_JOIN_MS=250"); }
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back("4");
        Serving pp;
        pp.model = world6().llama_rad;
        REQUIRE(pp.start("2,5", ex, env));
        if (a.sw) {
            std::string out;
            Call c;
            CHECK_EQ(c.send(pp.port, "/admin/fn4", json{ { "pp_tband", 0 } }.dump()) ? c.read(&out) : -1, 200);
        }
        std::vector<std::vector<int32_t>> got = f75_set(pp.port);
        if (a.sw) {   /* the set again with the band back on: the same tokens */
            std::string out;
            Call c;
            CHECK_EQ(c.send(pp.port, "/admin/fn4", json{ { "pp_tband", 1 } }.dump()) ? c.read(&out) : -1, 200);
            const std::vector<std::vector<int32_t>> got2 = f75_set(pp.port);
            REQUIRE_EQ(got2.size() + 1, ref.size());
            for (size_t i = 0; i < got2.size(); ++i) CHECK(got2[i] == ref[i]);
        }
        got.push_back(complete(pp.port, prompt_ids(97, 1900), 12));   /* D39b: the lone long prompt, the cold cells' shape */
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const bool notowner = flog.find("NOT the owner's bytes") != std::string::npos;
        long long tb = -1, off = -1, cont = -1;
        const char* key = " lane steps ran as tail band passes (RADIANCE_PP_TAIL_BAND=1, tp8 loop D39)";
        if (const size_t at = llog.rfind(key); at != std::string::npos) {
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                tb = std::atoll(llog.c_str() + b + std::strlen("two-node pipeline: "));
            if (const size_t b = llog.find("; ", at); b != std::string::npos) off = std::atoll(llog.c_str() + b + 2);
            if (const size_t b = llog.find(" pp_tband 0; ", at); b != std::string::npos) cont = std::atoll(llog.c_str() + b + 13);
        }
        long long bg_n = -1, bg_newc = -1, bg_b2 = -1;
        if (const size_t at = llog.rfind("two-node pipeline: BG steps over the run (RADIANCE_PP_BG_ROOM="); at != std::string::npos)
            if (const size_t b = llog.find("): ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "): %lld steps with %lld newcomers; %lld steps", &bg_n, &bg_newc, &bg_b2);
        fprintf(stderr, "    TAIL BAND W(2,5) 4 lanes BG 2 + KV copy + check, %-24s: %d of %zu requests differ; KV-copy checks %lld, %lld differ%s; "
                        "%lld tail band passes (%lld with a later chunk), %lld fresh BG steps W(2,5)'s under pp_tband 0; P23: %lld BG steps, "
                        "%lld newcomers, %lld with >= 2\n",
                a.name, differ, ref.size(), checks, kdiff, notowner ? " (NOT the owner's bytes)" : "", tb, cont, off, bg_n, bg_newc, bg_b2);
        if (a.cont_only) {   /* the negative control: later chunks banded over a leader that never wrote layer 4 of their first */
            ctl_differ = differ;
            CHECK(cont > 0);
            continue;
        }
        CHECK_EQ(differ, 0);
        if (!std::strcmp(a.tbv, "2")) {
            CHECK(cont > 0);
            cont_all += std::max(0LL, cont);
        } else {
            CHECK_EQ(cont, 0LL);
        }
        CHECK(!notowner);
        CHECK(checks > 0);
        CHECK(tb > 0);
        if (a.sw) CHECK(off > 0);
        if (a.p23) CHECK(bg_n > 0);
        if (differ || notowner) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        tb_all += std::max(0LL, tb);
    }
    fprintf(stderr, "    tail band passes, all arms: %lld (%lld with a later chunk under 2); the negative control: %d requests differ\n", tb_all,
            cont_all, ctl_differ);
    CHECK(tb_all > 0);
    CHECK(cont_all > 0);
    CHECK(ctl_differ > 0);
}

/* tp8 loop D64 (DECODE round 52): fn4 pp_lead_seg + 131072 -- a TAIL BAND BG step (fn4 pp_tband 1 / 3 / 4 / 5) runs its HEAD in
 * LSP's segments, its tail whole (at --pp-cut 10,33 with D51 every fresh BG step is one, and LSP ran such a step whole). The
 * six-layer llama at W(2,5) (the head [0, 2) with LEAD_SEG=1's boundary 1, the band layer 4 on the leader too) and W(3,5) (two
 * head boundaries), F75's set (decoders, a burst of whole newcomers, long prompts of 3 / 4 chunks) with the KV copy and its
 * check at EVERY trunk step: every request's tokens = one process's at 4 lanes BG 2 (FOL_ORDER 2, the follower's segments),
 * 3 lanes BG 1, 2 lanes BG 1; with D46's copy + D51's measured bound + START DC8's other levers; the bit POSTed in process
 * (2 -> 131074 -> 2: the same tokens); D64's steps > 0 wherever the bit is on, 0 without it (the band steps then whole, the
 * tail band count > 0 in both); 1 lane (no BG lane: LSP not taken) = one process. Negative control: the bit on and the
 * follower's band key stores left out (RADIANCE_PP_TEST_TBAND_SKIP=1) -> requests differ (the segmented heads' steps are band
 * passes: the decode owner reads keys it never got). tp8 loop D64b: + 262144 -- the band step's TAIL in segments too, from t - j:
 * at W(2,4) (the tail [4, 6) declares boundary 5) a band pass's tail [3, 6) runs [3, 5) + [5, 6); the same tokens / copy at 4 lanes
 * BG 2, 3 lanes BG 1 and with D51 + DC8's levers, tails in segments > 0 there and 0 without the bit; its own negative control. */
TEST(d64_tail_band_heads_in_lead_segments_serve_one_process_tokens) {
    REQUIRE(world().ok);
    REQUIRE(world6().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "4096" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        one.model = world6().llama_rad;
        REQUIRE(one.start("", ext));
        ref = f75_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    /* form = RADIANCE_PP_LEAD_SEG_FORM; post = 1: POST 131074 before the set and 2 after it, then the set again (in process);
     * tb = RADIANCE_PP_TAIL_BAND (5 with the copy + the follower's load report: D51); xenv = START DC8's other levers */
    /* tp8 loop D76 (DECODE round 70): lenv = the LEADER's own env beside them (BEST S1P14F-STK runs START MCM's scheduler levers
     * leader-only: SEND_ASH / PUB_PROMPT 2 + PUB_HOLD_MS / LANE_ROOM, with RADIANCE_PP_ALLOW_DIFF naming the env keys + switches) */
    struct Arm { const char* name; int lanes; int k; const char* cut; const char* form; const char* tb = "1"; bool post = false;
                 bool skip = false; const char* xenv = nullptr; const char* lenv = nullptr; };
    long long d64_all = 0, tb_all = 0, d64b_all = 0;
    int stk_arms = 0;
    int skip_differ = -1;   /* the smallest differ count over the negative controls */
    for (const Arm a : { Arm{ "D64 4L BG2", 4, 2, "2,5", "131074" }, Arm{ "D64 3L BG1", 3, 1, "2,5", "131074" },
                         Arm{ "D64 2L BG1", 2, 1, "2,5", "131074" }, Arm{ "D64 W(3,5) 4L", 4, 2, "3,5", "131074" },
                         Arm{ "today (form 2)", 4, 2, "2,5", "2" }, Arm{ "in process 2/131074/2", 4, 2, "2,5", "2", "1", true },
                         Arm{ "D64 + D51 + DC8 levers", 4, 2, "2,5", "131074", "5", false, false,
                              "RADIANCE_LLAMA_PP_TBAND_COPY=1 RADIANCE_PP_NODE_IDLE=1 RADIANCE_PP_LOAD_REPORT_MS=5 RADIANCE_PP_TBAND_BOUND_MS=100 "
                              "RADIANCE_PP_BG_SPLIT=2 RADIANCE_HOST_SPIN=1812 RADIANCE_HOST_SLACK=1" },
                         Arm{ "D64 1 lane", 1, 0, "2,5", "131074" },
                         /* tp8 loop D76: START DC8S's all-levers arm (t5ssl5) beside BEST STK's leader-only scheduler levers */
                         Arm{ "D76 DC8 levers + STK leader", 4, 2, "2,5", "131074", "5", false, false,
                              "RADIANCE_LLAMA_PP_TBAND_COPY=1 RADIANCE_PP_NODE_IDLE=1 RADIANCE_PP_LOAD_REPORT_MS=5 RADIANCE_PP_TBAND_BOUND_MS=100 "
                              "RADIANCE_PP_BG_SPLIT=2 RADIANCE_HOST_SPIN=1812 RADIANCE_HOST_SLACK=1",
                              "RADIANCE_PP_SEND_ASH=32 RADIANCE_SCHED_PUB_PROMPT=2 RADIANCE_SCHED_PUB_HOLD_MS=3000 RADIANCE_SCHED_LANE_ROOM=1" },
                         Arm{ "D76 D51 + STK leader, heads whole", 4, 2, "2,5", "2", "5", false, false,
                              "RADIANCE_LLAMA_PP_TBAND_COPY=1 RADIANCE_PP_NODE_IDLE=1 RADIANCE_PP_LOAD_REPORT_MS=5 RADIANCE_PP_TBAND_BOUND_MS=100",
                              "RADIANCE_PP_SEND_ASH=32 RADIANCE_SCHED_PUB_PROMPT=2 RADIANCE_SCHED_PUB_HOLD_MS=3000 RADIANCE_SCHED_LANE_ROOM=1" },
                         /* tp8 loop D64b: + 262144 -- the band step's tail in segments too, from t - j: W(2,4)'s tail [4, 6) declares
                          * boundary 5, so a band pass's tail [3, 6) runs [3, 5) + [5, 6) */
                         Arm{ "D64b W(2,4) 4L BG2", 4, 2, "2,4", "393217" }, Arm{ "D64b W(2,4) 3L BG1", 3, 1, "2,4", "393217" },
                         Arm{ "D64 W(2,4) tail whole", 4, 2, "2,4", "131074" },
                         Arm{ "D64b + D51 + DC8 levers", 4, 2, "2,4", "393217", "5", false, false,
                              "RADIANCE_LLAMA_PP_TBAND_COPY=1 RADIANCE_PP_NODE_IDLE=1 RADIANCE_PP_LOAD_REPORT_MS=5 RADIANCE_PP_TBAND_BOUND_MS=100 "
                              "RADIANCE_PP_BG_SPLIT=2 RADIANCE_HOST_SPIN=1812 RADIANCE_HOST_SLACK=1" },
                         Arm{ "D64b, key stores LEFT OUT (ctl)", 4, 2, "2,4", "393217", "1", false, true },
                         Arm{ "D64, key stores LEFT OUT (ctl)", 4, 2, "2,5", "131074", "1", false, true } }) {
        std::vector<std::string> env = kSplitEnv;
        if (a.k > 0) env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        for (const char* v : { "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1",
                               "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1",
                               "RADIANCE_LLAMA_PP_TBAND=1", "RADIANCE_PP_LEAD_SEG=1", "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15",
                               "RADIANCE_PP_LEAD_SEG_RINGS=2" })
            env.push_back(v);
        env.push_back(std::string("RADIANCE_PP_TAIL_BAND=") + a.tb);
        env.push_back(std::string("RADIANCE_PP_LEAD_SEG_FORM=") + a.form);
        if (a.skip) env.push_back("RADIANCE_PP_TEST_TBAND_SKIP=1");
        if (a.xenv) {
            std::string w;
            for (const char* c = a.xenv;; ++c) {
                if (*c == ' ' || !*c) { if (!w.empty()) env.push_back(w); w.clear(); if (!*c) break; } else w += *c;
            }
        }
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        pp.model = world6().llama_rad;
        if (a.lenv) {   /* tp8 loop D76: the leader's own env; the rendezvous accepts the named keys + switches (BEST's XAD) */
            std::string w;
            for (const char* c = a.lenv;; ++c) {
                if (*c == ' ' || !*c) { if (!w.empty()) pp.lenv_more.push_back(w); w.clear(); if (!*c) break; } else w += *c;
            }
            env.push_back("RADIANCE_PP_ALLOW_DIFF=switches,env RADIANCE_SCHED_PUB_PROMPT,env RADIANCE_SCHED_PUB_HOLD_MS,"
                          "env RADIANCE_SCHED_LANE_ROOM");
        }
        REQUIRE(pp.start(a.cut, ex, env));
        auto post = [&](int v) {
            std::string out;
            Call c;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_lead_seg", v } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, 200);
            if (st != 200) fprintf(stderr, "    POST pp_lead_seg %d: %d %s\n", v, st, out.c_str());
        };
        if (a.post) post(131074);
        std::vector<std::vector<int32_t>> got = f75_set(pp.port);
        if (a.post) {   /* the bit off again in the same process: the same tokens */
            post(2);
            const std::vector<std::vector<int32_t>> got2 = f75_set(pp.port);
            REQUIRE_EQ(got2.size(), ref.size());
            for (size_t i = 0; i < got2.size(); ++i) CHECK(got2[i] == ref[i]);
        }
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const bool notowner = flog.find("NOT the owner's bytes") != std::string::npos;
        long long tb = -1;
        const char* key = " lane steps ran as tail band passes (RADIANCE_PP_TAIL_BAND=1, tp8 loop D39)";
        if (const size_t at = llog.rfind(key); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                tb = std::atoll(llog.c_str() + b + std::strlen("two-node pipeline: "));
        long long d64 = -1, steps = -1, parts = -1, d64b = -1;
        const char* dkey = " tail band BG steps ran their head in segments, their tail whole (+ 131072, tp8 loop D64)";
        if (const size_t at = llog.rfind(dkey); at != std::string::npos)
            if (const size_t b = llog.rfind(", ", at); b != std::string::npos) d64 = std::atoll(llog.c_str() + b + 2);
        const char* tkey = " tail band BG steps ran their tail in segments from t - j (+ 262144, tp8 loop D64b)";
        if (const size_t at = llog.rfind(tkey); at != std::string::npos)
            if (const size_t b = llog.rfind(", ", at); b != std::string::npos) d64b = std::atoll(llog.c_str() + b + 2);
        if (const size_t at = llog.rfind(" BG steps ran their leader parts in "); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "two-node pipeline: %lld BG steps ran their leader parts in %lld segments", &steps,
                                  &parts);
        fprintf(stderr, "    D64 %-30s %d lanes W(%s), TAIL_BAND=%s, LEAD_SEG_FORM=%s: %d of %zu requests differ; KV-copy checks %lld, %lld "
                        "differ%s; %lld tail band passes; leader: %lld BG steps in %lld segments, %lld of them tail band steps' heads (D64), "
                        "%lld their tails too (D64b)\n",
                a.name, a.lanes, a.cut, a.tb, a.form, differ, ref.size(), checks, kdiff, notowner ? " (NOT the owner's bytes)" : "", tb, steps,
                parts, d64, d64b);
        if (a.skip) {   /* the negative control: band passes whose keys the decode owner never stored */
            const int bad = differ + (notowner ? 1 : 0);
            skip_differ = skip_differ < 0 ? bad : std::min(skip_differ, bad);   /* every control must differ */
            CHECK(d64 > 0);
            continue;
        }
        if (differ || notowner) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK_EQ(differ, 0);
        CHECK(!notowner);
        CHECK(checks > 0);
        if (a.lanes == 1) {   /* one lane: no lane loop (no LSP line, no BG lane), one process's tokens */
            CHECK_EQ(d64, -1LL);
            continue;
        }
        CHECK(tb > 0);
        if (!std::strcmp(a.form, "2") && !a.post) {
            CHECK_EQ(d64, 0LL);   /* today's program: a tail band step runs whole */
        } else {
            CHECK(d64 > 0);
            CHECK(parts > steps);
            d64_all += std::max(0LL, d64);
        }
        CHECK(llog.find("fn4 pp_lead_seg starts at ") != std::string::npos);
        if (!std::strcmp(a.form, "131074")) CHECK(llog.find("starts with tail band heads in segments (D64)") != std::string::npos);
        if (a.lenv) {   /* tp8 loop D76: the leader took BEST STK's scheduler levers, the follower none of them (leader-only env) */
            const bool l_ash = llog.find("RADIANCE_PP_SEND_ASH=32 -- a row-sharded X1 payload of >= 32 rows") != std::string::npos;
            const bool l_pub = llog.find("RADIANCE_SCHED_PUB_PROMPT=2 (tp8 loop D55)") != std::string::npos;
            const bool l_hold = llog.find("RADIANCE_SCHED_PUB_HOLD_MS=3000 (tp8 loop D55b)") != std::string::npos;
            const bool l_room = llog.find("RADIANCE_SCHED_LANE_ROOM=1 (tp8 loop D56)") != std::string::npos;
            const bool f_any = flog.find("RADIANCE_PP_SEND_ASH=32 --") != std::string::npos ||
                               flog.find("RADIANCE_SCHED_LANE_ROOM=1 (tp8 loop D56)") != std::string::npos;
            fprintf(stderr, "    D76 %-30s leader: SEND_ASH %d, PUB_PROMPT 2 %d, PUB_HOLD_MS %d, LANE_ROOM %d; follower took one: %d\n", a.name,
                    (int)l_ash, (int)l_pub, (int)l_hold, (int)l_room, (int)f_any);
            CHECK(l_ash);
            CHECK(l_pub);
            CHECK(l_hold);
            CHECK(l_room);
            CHECK(!f_any);
            ++stk_arms;
        }
        if (!std::strcmp(a.form, "393217")) {   /* tp8 loop D64b: tails in segments from t - j (form 1: M9 as built, so the tail segments
                                                     * do not wait for a busy decode lane on the stand-in's short set) */
            CHECK(d64b > 0);
            d64b_all += std::max(0LL, d64b);
        } else {
            CHECK_EQ(d64b, 0LL);
        }
        tb_all += std::max(0LL, tb);
    }
    fprintf(stderr, "    D64: %lld tail band steps' heads in segments over the arms (%lld tails too, D64b), %lld tail band passes; the negative "
                    "control: %d requests differ\n", d64_all, d64b_all, tb_all, skip_differ);
    CHECK(d64_all > 0);
    CHECK(d64b_all > 0);
    CHECK(skip_differ > 0);
    CHECK_EQ(stk_arms, 2);   /* tp8 loop D76 */
}

/* tp8 loop D36 (RADIANCE_PP_LEAD_SEG_BAND=1, the leader): P28's band steps through LSP's head segments -- a band step's head
 * runs [0, 1) then [1, 3) (the last segment through the band layer 2, X1 at 3), the band word on both, the held frame a band
 * frame; every request's tokens are one process's (the six-layer llama) at W(2,5) with 3 lanes BG 1 and the follower's
 * segments, 4 lanes BG 2 with FOL_ORDER 2 and pp_lead_seg form 2 (the BEST form), 3 lanes BG 1 without follower segments,
 * and the switch unset (band heads whole, as P28 built it: 0 heads in segments). */
TEST(band_heads_in_lead_segments_serve_one_process_tokens) {
    REQUIRE(world().ok);
    REQUIRE(world6().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref, ref_b;
    {
        Serving one;
        one.model = world6().llama_rad;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; int k; bool fseg; bool on; const char* form; bool fol_order = false; };
    long long seg_all = 0;
    /* form "258" = 2 + 256: pp_lead_seg's no-band control (every fresh BG step W(2,5)'s, the band layer declared) */
    for (const Arm a : { Arm{ 3, 1, true, true, "1" }, Arm{ 4, 2, true, true, "2", true }, Arm{ 3, 1, false, true, "1" },
                         Arm{ 3, 1, true, false, "1" }, Arm{ 4, 2, true, true, "258", true } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        for (const char* v : { "RADIANCE_LLAMA_PP_BAND=1", "RADIANCE_PP_BAND=1", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_LEAD_SEG=1",
                               "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_SEG_ROWS=16" })
            env.push_back(v);
        env.push_back(std::string("RADIANCE_PP_LEAD_SEG_FORM=") + a.form);
        if (a.on) env.push_back("RADIANCE_PP_LEAD_SEG_BAND=1");
        if (a.fol_order) env.push_back("RADIANCE_PP_FOL_ORDER=2");
        if (a.fseg)
            for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_TEST_WAIT_MS=15" })
                env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        pp.model = world6().llama_rad;
        REQUIRE(pp.start("2,5", ex, env));
        const std::vector<std::vector<int32_t>> got = split_set(pp.port), got_b = burst_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        REQUIRE_EQ(ref_b.size(), got_b.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        for (size_t i = 0; i < ref_b.size(); ++i) {
            CHECK(!ref_b[i].empty());
            if (ref_b[i] != got_b[i]) ++differ;
        }
        long long band = -1, segd = -1, off = -1;
        const char* okey = " fresh BG steps ran W(h, t)'s under pp_lead_seg + 256 (no band passes, tp8 loop D36)";
        if (const size_t at = llog.rfind(okey); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                off = std::atoll(llog.c_str() + b + std::strlen("two-node pipeline: "));
        const char* key = " lane steps ran as band passes (RADIANCE_PP_BAND=1, tp8 loop P28)";
        if (const size_t at = llog.rfind(key); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                band = std::atoll(llog.c_str() + b + std::strlen("two-node pipeline: "));
        const char* skey = " band steps ran their head in segments (RADIANCE_PP_LEAD_SEG_BAND=1, tp8 loop D36)";
        if (const size_t at = llog.rfind(skey); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                segd = std::atoll(llog.c_str() + b + std::strlen("two-node pipeline: "));
        fprintf(stderr, "    LEAD_SEG_BAND %s, form %s, %d lanes BG %d W(2,5)%s%s (6-layer llama): %d of %zu requests differ; %lld band "
                        "passes, %lld of them with the head in segments; %lld fresh BG steps kept W(2,5)'s by + 256\n",
                a.on ? "on" : "unset", a.form, a.lanes, a.k, a.fseg ? " + follower segments" : "", a.fol_order ? " + FOL_ORDER 2" : "",
                differ, ref.size() + ref_b.size(), band, segd, off);
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(llog.find("is not taken") == std::string::npos);
        if (std::atoi(a.form) & 256) {   /* the no-band control: band passes 0, the steps counted */
            CHECK_EQ(band, 0LL);
            CHECK(off > 0);
            continue;
        }
        CHECK(band > 0);
        CHECK_EQ(off, -1LL);
        if (a.on) {
            CHECK(llog.find("RADIANCE_PP_LEAD_SEG_BAND=1 -- a band step's head runs in segments too, the last one [1, 3)") !=
                  std::string::npos);
            CHECK(segd > 0);
            seg_all += std::max(0LL, segd);
        } else {
            CHECK_EQ(segd, -1LL);   /* the switch unset: no line, every band head whole */
        }
    }
    fprintf(stderr, "    band heads in segments, all arms: %lld\n", seg_all);
    CHECK(seg_all > 0);
}

/* tp8 dev D11: RADIANCE_PP_BG_HOLD_MS=N -- a newcomer the BG lanes have no room for is held out of its home's step (that step
 * runs its decoders alone) until a BG lane takes it whole, or runs at home as a MIXED step once N ms ran out. burst_set's four
 * newcomers arrive together beside four decoders at 700 rows a step (a BG lane's inbox holds one of them): every request's tokens
 * are one process's with the hold (60 s: never runs out here) at 3 lanes W(2,3) / W(0,2), 4 lanes W(1,2) BG 1, beside the
 * leader's segments (LEAD_SEG=1) and with a 1 ms hold that runs out; the leader's stop line counts the held newcomers. */
TEST(bg_hold_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; const char* hold; bool lead_seg; };
    long long held_all = 0, lent_all = 0, home_all = 0;
    /* + READY 09:06's S-L1 form: ONE decode lane beside the BG lane (--pp-lanes 2), the leader's segments one queued ahead */
    for (const Arm a : { Arm{ 3, "2,3", "60000", false }, Arm{ 3, "0,2", "60000", false }, Arm{ 4, "1,2", "60000", false },
                         Arm{ 3, "2,3", "60000", true }, Arm{ 3, "1,2", "1", false }, Arm{ 2, "2,3", "1000", true },
                         Arm{ 2, "1,2", "1000", true } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_BG_LANE=1");
        env.push_back(std::string("RADIANCE_PP_BG_HOLD_MS=") + a.hold);
        if (a.lead_seg) env.push_back("RADIANCE_PP_LEAD_SEG=1");
        if (a.lead_seg && a.lanes == 2) env.push_back("RADIANCE_PP_LEAD_SEG_AHEAD=1");
        for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        const std::vector<std::vector<int32_t>> got = split_set(pp.port), got_b = burst_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        REQUIRE_EQ(ref_b.size(), got_b.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        for (size_t i = 0; i < ref_b.size(); ++i) {
            CHECK(!ref_b[i].empty());
            if (ref_b[i] != got_b[i]) ++differ;
        }
        long long bg = -1, held = -1, steps = -1, lent = -1, home = -1;
        if (const size_t at = llog.rfind("(RADIANCE_PP_BG_LANE, tp8 dev M8): "); at != std::string::npos)
            bg = std::atoll(llog.c_str() + at + std::strlen("(RADIANCE_PP_BG_LANE, tp8 dev M8): "));
        const std::string key = std::string("held for the BG lanes' room (RADIANCE_PP_BG_HOLD_MS=") + a.hold + ", tp8 dev D11): ";
        if (const size_t at = llog.rfind(key); at != std::string::npos)
            (void)std::sscanf(llog.c_str() + at + key.size(), "%lld newcomers over %lld steps, %lld then lent to a BG lane, %lld ran at "
                                                                "home", &held, &steps, &lent, &home);
        held_all += std::max(0LL, held);
        lent_all += std::max(0LL, lent);
        home_all += std::max(0LL, home);
        fprintf(stderr, "    BG_HOLD_MS=%s%s%s, %d lanes W(%s): %d of %zu requests differ; %lld newcomers to the BG lane; held %lld over %lld "
                        "steps, %lld then lent, %lld home after the hold\n", a.hold, a.lead_seg ? " + LEAD_SEG=1" : "",
                a.lead_seg && a.lanes == 2 ? " + LEAD_SEG_AHEAD=1 (one decode lane)" : "", a.lanes, a.cut,
                differ, ref.size() + ref_b.size(), bg, held, steps, lent, home);
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(llog.find("RADIANCE_PP_BG_HOLD_MS=") != std::string::npos);
        CHECK(llog.find("RADIANCE_PP_BG_HOLD_MS=" + std::string(a.hold) + " is not taken") == std::string::npos);
        CHECK(bg > 0);
        CHECK(held >= 0);
        if (held > 0) CHECK_EQ(lent + home, held);
    }
    fprintf(stderr, "    all arms: %lld newcomers held, %lld then lent to a BG lane, %lld ran at home after the hold\n", held_all,
            lent_all, home_all);
    CHECK(held_all > 0);
    CHECK(lent_all > 0);
}

/* tp8 loop P23: RADIANCE_PP_BG_ROOM=N -- a BG lane's inbox holds up to N rows of lent newcomers, so newcomers arriving while a BG
 * step runs go to its next step together. Four decoders, then five newcomers of 600-800 rows 40 ms apart, at 2112 rows a step
 * under --prefill-span 2 --checkpoint-interval 1024 (shared budget 1088: one newcomer a BG step without the switch); the BG pass
 * slowed by its one-layer segments' test wait. Tokens = one process (the same flags) at 3 lanes W(2,3) / W(0,2) and 4 lanes W(1,3)
 * (two BG lanes) with BG_ROOM=2112, at W(2,3) without it, and at W(2,3) with the leader's BG segments (LEAD_SEG + AHEAD) / the BG
 * hold; the leader counts the BG steps that carried >= 2 newcomers. */
std::vector<std::vector<int32_t>> bg_room_set(int port) {
    std::vector<std::future<std::vector<int32_t>>> f;
    for (uint64_t s : { 91, 92, 93, 94 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 12), 160); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    for (uint64_t s : { 101, 102, 103, 104, 105 }) {
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 600 + 50 * (s - 101)), 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    std::vector<std::vector<int32_t>> out;
    for (auto& x : f) out.push_back(x.get());
    return out;
}

TEST(bg_room_batches_newcomers_and_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "10", "--max-num-batched-tokens", "2112", "--max-model-len", "2048",
                                           "--prefill-span", "2", "--checkpoint-interval", "1024" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = bg_room_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    /* + two forms the cards may stack on it: the leader's BG segments (M9: LEAD_SEG + AHEAD) and the BG hold (D11) */
    struct Arm { int lanes; const char* cut; const char* bg; const char* room; bool lead_seg = false; bool hold = false;
                 const char* join = nullptr; int sw = 0; };   /* sw: tp8 loop P23s -- the room by POST /admin/fn4 pp_bg_room */
    long long b2_all = 0;
    for (const Arm a : { Arm{ 3, "2,3", "1", "2112" }, Arm{ 3, "0,2", "1", "2112" }, Arm{ 4, "1,3", "2", "2112" },
                         Arm{ 3, "2,3", "1", nullptr }, Arm{ 3, "2,3", "1", "2112", true, false },
                         Arm{ 3, "2,3", "1", "2112", false, true }, Arm{ 3, "2,3", "1", "2112", false, false, "1" },
                         Arm{ 3, "0,2", "1", "2112", false, false, "60000" }, Arm{ 3, "2,3", "1", nullptr, false, false, nullptr, 2112 },
                         Arm{ 4, "1,3", "2", nullptr, false, false, nullptr, 2112 } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(std::string("RADIANCE_PP_BG_LANE=") + a.bg);
        if (a.room) env.push_back(std::string("RADIANCE_PP_BG_ROOM=") + a.room);
        if (a.lead_seg) { env.push_back("RADIANCE_PP_LEAD_SEG=1"); env.push_back("RADIANCE_PP_LEAD_SEG_AHEAD=1"); }
        if (a.hold) env.push_back("RADIANCE_PP_BG_HOLD_MS=60000");
        if (a.join) env.push_back(std::string("RADIANCE_PP_BG_JOIN_MS=") + a.join);   /* tp8 loop P23b */
        /* tp8 loop P22b: the follower's BG-pass lines, a batched pass's too */
        for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_PF_TIMELINE=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        if (a.sw) {   /* tp8 loop P23s: the env's room off, the switch's on before the set */
            Call c;
            std::string out;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_bg_room", a.sw } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, 200);
            if (st != 200) fprintf(stderr, "    POST pp_bg_room: %d %s\n", st, out.c_str());
        }
        const std::vector<std::vector<int32_t>> got = bg_room_set(pp.port);
        if (a.sw) {
            Call g;
            std::string out;
            if (g.send(pp.port, "/admin/fn4", "") && g.read(&out) == 200) {
                const json j = json::parse(out, nullptr, false);
                CHECK(j.is_object() && j.contains("switches") && j["switches"].value("pp_bg_room", -9) == a.sw);
            }
        }
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long bg = -1, steps = -1, b2 = -1, widest = -1;
        if (const size_t at = llog.rfind("(RADIANCE_PP_BG_LANE, tp8 dev M8): "); at != std::string::npos)
            bg = std::atoll(llog.c_str() + at + std::strlen("(RADIANCE_PP_BG_LANE, tp8 dev M8): "));
        const char* key = "tp8 loop P23): ";
        if (const size_t at = llog.rfind("BG steps over the run (RADIANCE_PP_BG_ROOM="); at != std::string::npos)
            if (const size_t k = llog.find(key, at); k != std::string::npos) {
                const char* q = llog.c_str() + k + std::strlen(key);
                steps = std::atoll(q);
                if (const char* w = std::strstr(q, "newcomers; ")) b2 = std::atoll(w + std::strlen("newcomers; "));
                if (const char* w = std::strstr(q, "the widest ")) widest = std::atoll(w + std::strlen("the widest "));
            }
        if (a.room || a.sw) b2_all += std::max(0LL, b2);
        /* tp8 loop P22b: a batched BG pass is one follower line of its prompts, and the run's summary counts them */
        long long fb = 0, fnewc = -1, fpass = -1, fbatched = -1;
        for (size_t at = flog.find("tp8 loop P22b): prompt "); at != std::string::npos; at = flog.find("tp8 loop P22b): prompt ", at + 1)) {
            const std::string line = flog.substr(at, flog.find('\n', at) - at);
            if (const size_t o = line.find(") of "); o != std::string::npos && std::atoi(line.c_str() + o + 5) >= 2) ++fb;
        }
        if (const size_t at = flog.rfind("tp8 loop P22b) over the run: "); at != std::string::npos)
            (void)std::sscanf(flog.c_str() + at, "tp8 loop P22b) over the run: %lld newcomers in %lld passes (%lld passes of >= 2", &fnewc,
                              &fpass, &fbatched);
        fprintf(stderr, "    follower P22b: %lld batched pass lines; run summary %lld newcomers in %lld passes, %lld of >= 2\n", fb, fnewc,
                fpass, fbatched);
        if (b2 > 0 && std::strcmp(a.cut, "2,3") != 0) {   /* W(2,3)'s follower holds one layer: no segments, no split pass */
            CHECK(fb > 0);
            CHECK(fbatched > 0);
            CHECK(fnewc > fpass);
        }
        fprintf(stderr, "    BG_LANE=%s BG_ROOM=%s%s%s, %d lanes W(%s): %d of %zu requests differ; %lld newcomers to the BG lanes; BG steps "
                        "%lld, %lld with >= 2 newcomers, the widest %lld rows\n", a.bg, a.room ? a.room : a.sw ? "2112 by pp_bg_room" : "off",
                a.lead_seg ? " + LEAD_SEG=1 + AHEAD" : a.hold ? " + HOLD" : "", a.join ? (std::string(" + JOIN_MS=") + a.join).c_str() : "",
                a.lanes, a.cut, differ, ref.size(), bg, steps, b2, widest);
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(bg > 0);
        if (a.join) CHECK(llog.find(std::string("RADIANCE_PP_BG_JOIN_MS=") + a.join + " -- ") != std::string::npos);
        if (a.room) {
            CHECK(llog.find("RADIANCE_PP_BG_ROOM=2112 -- ") != std::string::npos);
            CHECK(steps > 0);
            CHECK(widest <= 2112);
        } else if (a.sw) {   /* tp8 loop P23s: no env line, the run's BG-steps line at the switch's room, batched steps */
            CHECK(llog.find("RADIANCE_PP_BG_ROOM=2112 -- ") == std::string::npos);
            CHECK(llog.find("BG steps over the run (RADIANCE_PP_BG_ROOM=2112") != std::string::npos);
            CHECK(steps > 0);
            if (a.lanes == 3) CHECK(b2 > 0);   /* one BG lane batches (the env arm too); two BG lanes rarely need to (the env arm: 0) */
            CHECK(widest <= 2112);
        } else {
            CHECK(llog.find("RADIANCE_PP_BG_ROOM=") == std::string::npos);
        }
    }
    fprintf(stderr, "    all BG_ROOM arms: %lld BG steps with >= 2 newcomers\n", b2_all);
    CHECK(b2_all > 0);
}

/* tp8 loop D47: RADIANCE_PP_BG_ROWS=N -- a BG lane's step slab carves its block tables for N rows (not --max-num-seqs) and
 * lane_split_bg lends into it only below N pieces. bg_room_set's five newcomers under RADIANCE_PP_BG_ROOM=2112 (P23: a BG lane's
 * step may batch several) at N = 1 (one BG lane, W(2,3)) / N = 2 (two BG lanes, 4 lanes W(1,3)), without the room at N = 1, and
 * N set without a BG lane (not taken): tokens = one process (the same flags); the leader's slab / budget / start lines name the
 * rows, its P23 line counts no BG step above N newcomers, and its BG line the lends the cap turned away. */
TEST(bg_rows_cap_the_bg_lanes_slabs_and_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "10", "--max-num-batched-tokens", "2112", "--max-model-len", "2048",
                                           "--prefill-span", "2", "--checkpoint-interval", "1024" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = bg_room_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; const char* bg; const char* room; int rows; };
    long long kept_all = 0;
    for (const Arm a : { Arm{ 3, "2,3", "1", "2112", 1 }, Arm{ 4, "1,3", "2", "2112", 2 }, Arm{ 3, "2,3", "1", nullptr, 1 },
                         Arm{ 3, "2,3", nullptr, nullptr, 1 } }) {
        std::vector<std::string> env = kSplitEnv;
        if (a.bg) env.push_back(std::string("RADIANCE_PP_BG_LANE=") + a.bg);
        if (a.room) env.push_back(std::string("RADIANCE_PP_BG_ROOM=") + a.room);
        env.push_back("RADIANCE_PP_BG_ROWS=" + std::to_string(a.rows));
        for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        const std::vector<std::vector<int32_t>> got = bg_room_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long bg = -1, steps = -1, b2 = -1, b3 = -1, kept = -1;
        if (const size_t at = llog.rfind("(RADIANCE_PP_BG_LANE, tp8 dev M8): "); at != std::string::npos)
            bg = std::atoll(llog.c_str() + at + std::strlen("(RADIANCE_PP_BG_LANE, tp8 dev M8): "));
        if (const size_t at = llog.rfind("BG steps over the run (RADIANCE_PP_BG_ROOM="); at != std::string::npos)
            if (const size_t k = llog.find("tp8 loop P23): ", at); k != std::string::npos) {
                const char* q = llog.c_str() + k + std::strlen("tp8 loop P23): ");
                steps = std::atoll(q);
                if (const char* w = std::strstr(q, "newcomers; ")) b2 = std::atoll(w + std::strlen("newcomers; "));
                if (const char* w = std::strstr(q, " rows), ")) b3 = std::atoll(w + std::strlen(" rows), "));
            }
        const std::string kk = "-row slab turned away ";
        if (const size_t at = llog.rfind(kk); at != std::string::npos) kept = std::atoll(llog.c_str() + at + kk.size());
        if (kept > 0) kept_all += kept;
        const std::string rows_s = std::to_string(a.rows);
        const bool slab_l = llog.find("block tables for " + rows_s + " rows, not 10 (RADIANCE_PP_BG_ROWS") != std::string::npos;
        const bool slab_f = flog.find("block tables for " + rows_s + " rows, not 10 (RADIANCE_PP_BG_ROWS") != std::string::npos;
        const bool budget = llog.find("the lanes' step slabs at their block-table rows (RADIANCE_PP_BG_ROWS " + rows_s + " / ") != std::string::npos;
        fprintf(stderr, "    BG_LANE=%s BG_ROOM=%s BG_ROWS=%d, %d lanes W(%s): %d of %zu requests differ; %lld newcomers to the BG lanes; "
                        "BG steps %lld, %lld with >= 2 newcomers, %lld with >= 3; %lld lends turned away; slab line leader %d follower %d, "
                        "budget line %d\n", a.bg ? a.bg : "-", a.room ? a.room : "off", a.rows, a.lanes, a.cut, differ, ref.size(), bg,
                steps, b2, b3, kept, (int)slab_l, (int)slab_f, (int)budget);
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(llog.find("lent pieces in its inbox beside") == std::string::npos);   /* the take-side guard never fired */
        if (!a.bg) {   /* no BG lane: not taken, every lane's slab as before */
            CHECK(llog.find("RADIANCE_PP_BG_ROWS=1 is not taken (tp8 loop D47): it needs RADIANCE_PP_BG_LANE") != std::string::npos);
            CHECK(!slab_l);
            CHECK(!slab_f);
            CHECK(!budget);
            continue;
        }
        CHECK(llog.find("RADIANCE_PP_BG_ROWS=" + rows_s + " (tp8 loop D47) -- the BG lanes' step slabs carve") != std::string::npos);
        CHECK(slab_l);
        CHECK(slab_f);
        CHECK(budget);
        CHECK(bg > 0);
        if (a.room) {
            CHECK(steps > 0);
            if (a.rows == 1) CHECK_EQ(b2, 0);
            if (a.rows == 2) CHECK_EQ(b3, 0);
        }
    }
    fprintf(stderr, "    all BG_ROWS arms: %lld lends turned away by a BG lane's rows\n", kept_all);
    CHECK(kept_all > 0);
}

/* tp8 loop D47b: RADIANCE_PP_LANE_ROWS=M -- a decode lane's step slab carves its block tables for its own cards + M rows and
 * lane_split_own lends a piece into it only below M pieces. lane_set (seven alone, then eight at once: newcomers' chunks cut
 * over the lanes in 16-row pieces) at 3 lanes W(0,2) / W(1,3), M 1 and 2: tokens = one process; the slab lines on both nodes
 * name the rows (2 cards + M at --max-num-seqs 6), the start line names M, the run-end line counts the lends M turned away;
 * + M 1 beside RADIANCE_PP_BG_ROWS=1 at 4 lanes W(1,3) with a BG lane (bg_room_set). */
TEST(lane_rows_cap_the_decode_lanes_slabs_and_serve_one_process_tokens) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "6" }));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    long long kept_all = 0;
    struct Arm { int lanes; int m; const char* cut; bool rr; };
    for (const Arm a : { Arm{ 3, 1, "0,2", true }, Arm{ 3, 1, "1,3", true }, Arm{ 3, 2, "0,2", true }, Arm{ 2, 1, "0,2", false },
                         Arm{ 2, 1, "1,3", false }, Arm{ 2, 2, "1,3", false } }) {
        const int m = a.m;
        const char* cut = a.cut;
        {
            std::vector<std::string> env = a.rr ? kSplitEnv : std::vector<std::string>{ "RADIANCE_PP_SPLIT_MIN=16" };
            env.push_back("RADIANCE_PP_LANE_ROWS=" + std::to_string(m));
            Serving pp;
            REQUIRE(pp.start(cut, lane_shape(a.lanes), env));
            const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
            kill(pp.lead.child.pid, SIGTERM);
            CHECK_EQ(pp.lead.finish(60), 0);
            CHECK_EQ(pp.fol.finish(30), 0);
            const std::string llog = pp.lead.output(), flog = pp.fol.output();
            REQUIRE_EQ(ref.size(), got.size());
            int differ = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                CHECK(!ref[i].empty());
                if (ref[i] != got[i]) ++differ;
            }
            const std::string rows_s = std::to_string(6 / a.lanes + m);   /* the lane's cards (6 over the lanes) + M */
            const bool slab_l = llog.find("block tables for " + rows_s + " rows, not 6 (RADIANCE_PP_BG_ROWS / RADIANCE_PP_LANE_ROWS") != std::string::npos;
            const bool slab_f = flog.find("block tables for " + rows_s + " rows, not 6 (RADIANCE_PP_BG_ROWS / RADIANCE_PP_LANE_ROWS") != std::string::npos;
            const long long lent = log_count(llog, "newcomer split: ");
            const long long kept = log_count(llog, "tp8 loop D47b) turned away ");
            if (kept > 0) kept_all += kept;
            fprintf(stderr, "    LANE_ROWS=%d, %d lanes W(%s)%s: %d of %zu prompts differ; pieces lent %lld, %lld lends turned away; slab "
                            "line leader %d follower %d\n", m, a.lanes, cut, a.rr ? " rr" : "", differ, ref.size(), lent, kept, (int)slab_l,
                    (int)slab_f);
            CHECK_EQ(differ, 0);
            if (differ) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
            CHECK(llog.find("RADIANCE_PP_LANE_ROWS=" + std::to_string(m) + " (tp8 loop D47b) -- a decode lane's step slab (lanes 1 ..; lane 0, the MERGE target, keeps") != std::string::npos);
            CHECK(llog.find("the lanes' step slabs at their block-table rows (RADIANCE_PP_BG_ROWS 0 / RADIANCE_PP_LANE_ROWS " +
                            std::to_string(m)) != std::string::npos);
            CHECK(slab_l);
            CHECK(slab_f);
            CHECK(lent > 0);
            CHECK(kept >= 0);
            CHECK(llog.find("lent pieces in its inbox beside") == std::string::npos);
        }
    }
    /* lane_split_own put at most one piece in a decode lane's inbox a step in every arm (0 turned away at M = 1): the cap's
     * refusal is D47's lend-time check form (bg_rows_cap... turns lends away), its take-time guard never fired */
    fprintf(stderr, "    all LANE_ROWS arms: %lld lends turned away by a decode lane's rows\n", kept_all);
    CHECK(kept_all >= 0);
    /* + beside RADIANCE_PP_BG_ROWS=1 with a BG lane (bg_room_set's newcomers under BG_ROOM) */
    const std::vector<std::string> ext = { "--max-num-seqs", "10", "--max-num-batched-tokens", "2112", "--max-model-len", "2048",
                                           "--prefill-span", "2", "--checkpoint-interval", "1024" };
    std::vector<std::vector<int32_t>> ref2;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref2 = bg_room_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    std::vector<std::string> env = kSplitEnv;
    for (const char* v : { "RADIANCE_PP_BG_LANE=1", "RADIANCE_PP_BG_ROOM=2112", "RADIANCE_PP_BG_ROWS=1", "RADIANCE_PP_LANE_ROWS=1",
                           "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15",
                           "RADIANCE_PP_READY_FIRST=1" })
        env.push_back(v);
    std::vector<std::string> ex = ext;
    ex.push_back("--pp-lanes");
    ex.push_back("4");
    Serving pp;
    REQUIRE(pp.start("1,3", ex, env));
    const std::vector<std::vector<int32_t>> got = bg_room_set(pp.port);
    kill(pp.lead.child.pid, SIGTERM);
    CHECK_EQ(pp.lead.finish(60), 0);
    CHECK_EQ(pp.fol.finish(30), 0);
    const std::string llog = pp.lead.output();
    REQUIRE_EQ(ref2.size(), got.size());
    int differ = 0;
    for (size_t i = 0; i < ref2.size(); ++i) if (ref2[i] != got[i]) ++differ;
    /* 3 decode lanes over 10 cards: 3 / 3 / 4 cards + 1; the BG lane 1 row */
    const bool s4 = llog.find("block tables for 4 rows, not 10") != std::string::npos, s5 = llog.find("block tables for 5 rows, not 10") != std::string::npos,
               s1 = llog.find("block tables for 1 rows, not 10") != std::string::npos;
    fprintf(stderr, "    BG_ROWS=1 + LANE_ROWS=1, 4 lanes W(1,3) BG 1: %d of %zu requests differ; slab lines 4 rows %d, 5 rows %d, 1 row %d\n", differ,
            ref2.size(), (int)s4, (int)s5, (int)s1);
    CHECK_EQ(differ, 0);
    CHECK(s4);   /* lane 1: 3 cards + 1 (lane 0, the MERGE target, keeps 10) */
    CHECK(s5);   /* lane 2: 4 cards + 1 */
    CHECK(s1);
    /* + the MERGE target: RADIANCE_PP_MERGE=2 (the decode lanes merged into lane 0 always: it holds every card) beside both rows caps;
     * lane 0 keeps --max-num-seqs rows, so the merged lane's steps of all the sequences build */
    std::vector<std::string> envm = env;
    envm.push_back("RADIANCE_PP_MERGE=2");
    Serving pm;
    REQUIRE(pm.start("1,3", ex, envm));
    const std::vector<std::vector<int32_t>> gotm = bg_room_set(pm.port);
    kill(pm.lead.child.pid, SIGTERM);
    CHECK_EQ(pm.lead.finish(60), 0);
    CHECK_EQ(pm.fol.finish(30), 0);
    const std::string mlog = pm.lead.output();
    REQUIRE_EQ(ref2.size(), gotm.size());
    int differm = 0;
    for (size_t i = 0; i < ref2.size(); ++i) if (ref2[i] != gotm[i]) ++differm;
    const bool merged = mlog.find("tp8 MERGE") != std::string::npos;
    fprintf(stderr, "    + RADIANCE_PP_MERGE=2: %d of %zu requests differ; merge lines %d; refused builds %d\n", differm, ref2.size(), (int)merged,
            (int)(mlog.find("exceeds this lane's block tables") != std::string::npos));
    CHECK_EQ(differm, 0);
    CHECK(mlog.find("exceeds this lane's block tables") == std::string::npos);
    CHECK(mlog.find("lent pieces in its inbox beside") == std::string::npos);
}

/* tp8 loop D15: RADIANCE_PP_FOL_ORDER (the follower) -- between a split pass's segments, bit 1: another lane's decode frame is
 * issued once its X1 has landed, the waiting ones in the order their X1s land; bit 2: a held frame (prompt rows, a lent piece)
 * holds only its own lane's frames behind it. Two loads: bg_room_set's five newcomers at 2112 rows a step with BG_ROOM (two BG
 * lanes at 4 lanes: a second BG step's frame arrives during the first one's segments and is held), and split_set + burst_set at
 * 700 rows a step (one BG lane, the other newcomers kept home as MIXED steps: held frames during a BG pass's segments). Tokens =
 * one process (the same flags) at 4 lanes W(1,3) / W(0,2) BG 2 and 3 lanes W(0,2) / W(1,3) BG 1, bits 1 / 2 / 3, and with the
 * follower's own embedding (W(0,2) + RADIANCE_PP_FOLLOWER_EMBED=1: bit 1 is not taken there), and bit 4 (a segment held back
 * up to the 10 ms grace for a frame's X1) at 7 / 5; the follower counts the frames that waited for their X1 / went before an
 * older one / passed a held one; + beside the leader's BG segments (M9 LEAD_SEG=1 + AHEAD) at 4 lanes W(1,3) BG 2, =3 / =7. */
TEST(follower_frame_order_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext_r = { "--max-num-seqs", "10", "--max-num-batched-tokens", "2112", "--max-model-len", "2048",
                                             "--prefill-span", "2", "--checkpoint-interval", "1024" };
    const std::vector<std::string> ext_b = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref_r, ref_s, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext_r));
        ref_r = bg_room_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    {
        Serving one;
        REQUIRE(one.start("", ext_b));
        ref_s = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { bool room; int lanes; const char* cut; const char* bg; const char* order; bool fe = false; bool lseg = false; };
    long long waited_all = 0, jumped_all = 0, passed_all = 0;
    for (const Arm a : { Arm{ true, 4, "1,3", "2", "3" }, Arm{ true, 4, "0,2", "2", "3" }, Arm{ true, 4, "1,3", "2", "1" },
                         Arm{ true, 4, "1,3", "2", "2" }, Arm{ false, 3, "0,2", "1", "3" }, Arm{ false, 3, "1,3", "1", "3" },
                         Arm{ false, 4, "1,3", "2", "3" }, Arm{ false, 3, "0,2", "1", "3", true },
                         Arm{ true, 4, "1,3", "2", "7" }, Arm{ false, 3, "1,3", "1", "5" },
                         Arm{ true, 4, "1,3", "2", "3", false, true }, Arm{ false, 4, "1,3", "2", "7", false, true } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(std::string("RADIANCE_PP_BG_LANE=") + a.bg);
        env.push_back(std::string("RADIANCE_PP_FOL_ORDER=") + a.order);
        if (a.room) env.push_back("RADIANCE_PP_BG_ROOM=2112");
        if (a.fe) env.push_back("RADIANCE_PP_FOLLOWER_EMBED=1");
        if (a.lseg) {   /* + the leader's BG segments (M9): both nodes fill their waits with BG segments */
            env.push_back("RADIANCE_PP_LEAD_SEG=1");
            env.push_back("RADIANCE_PP_LEAD_SEG_AHEAD=1");
            env.push_back("RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15");
        }
        for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        std::vector<std::string> ex = a.room ? ext_r : ext_b;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        std::vector<std::vector<int32_t>> got, ref;
        if (a.room) {
            got = bg_room_set(pp.port);
            ref = ref_r;
        } else {
            got = split_set(pp.port);
            const std::vector<std::vector<int32_t>> got_b = burst_set(pp.port);
            got.insert(got.end(), got_b.begin(), got_b.end());
            ref = ref_s;
            ref.insert(ref.end(), ref_b.begin(), ref_b.end());
        }
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long bg = -1, passes = -1, parts = -1, between = -1, held = -1, waited = -1, jumped = -1, passed = -1;
        if (const size_t at = llog.rfind("(RADIANCE_PP_BG_LANE, tp8 dev M8): "); at != std::string::npos)
            bg = std::atoll(llog.c_str() + at + std::strlen("(RADIANCE_PP_BG_LANE, tp8 dev M8): "));
        if (const size_t at = flog.rfind(" passes ran in "); at != std::string::npos)
            if (const size_t b = flog.rfind("follower: ", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "follower: %lld passes ran in %lld segments, %lld other passes between their "
                                                    "segments, %lld held", &passes, &parts, &between, &held);
        if (const size_t at = flog.rfind("frame order over the run (RADIANCE_PP_FOL_ORDER="); at != std::string::npos)
            if (const size_t k = flog.find("tp8 loop D15): ", at); k != std::string::npos)
                (void)std::sscanf(flog.c_str() + k, "tp8 loop D15): %lld decode frames waited between segments for their X1, %lld "
                                                    "went before an older waiting frame, %lld passed", &waited, &jumped, &passed);
        waited_all += std::max(0LL, waited);
        jumped_all += std::max(0LL, jumped);
        passed_all += std::max(0LL, passed);
        fprintf(stderr, "    FOL_ORDER=%s%s, BG lanes %s%s, %d lanes W(%s): %d of %zu requests differ; %lld newcomers to BG lanes; "
                        "follower %lld passes in %lld segments, %lld passes between, %lld held; %lld waited for X1, %lld went "
                        "before an older one, %lld passed a held frame\n", a.order, a.fe ? " + FE" : a.lseg ? " + LEAD_SEG=1 + AHEAD" : "", a.bg,
                a.room ? " + BG_ROOM=2112" : "", a.lanes, a.cut, differ, ref.size(), bg, passes, parts, between, held, waited,
                jumped, passed);
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(bg > 0);
        CHECK(passes > 0);
        CHECK(flog.find("RADIANCE_PP_FOL_ORDER=") != std::string::npos);
        CHECK(waited >= 0);   /* the stop line was printed */
        if (a.fe) {
            CHECK(flog.find("RADIANCE_PP_FOL_ORDER bit 1 is not taken here") != std::string::npos);
            CHECK_EQ(waited, 0);
        }
        if (a.order[0] == '7' || a.order[0] == '5')
            CHECK(flog.find("RADIANCE_PP_FOL_ORDER bit 4 -- a segment waits up to 10 ms") != std::string::npos);
        if (std::strcmp(a.order, "2") == 0) CHECK_EQ(waited, 0);
        if (std::strcmp(a.order, "1") == 0) CHECK_EQ(passed, 0);
    }
    fprintf(stderr, "    all arms: %lld frames waited for their X1, %lld went before an older one, %lld passed a held frame\n",
            waited_all, jumped_all, passed_all);
    CHECK(waited_all > 0);
    CHECK(passed_all > 0);
}

/* tp8 loop IDEAS #9 (DECODE round 24): RADIANCE_PP_FOL_RESERVE=L (the follower) -- a BG newcomer's body holds its parts from layer L
 * on until another BG lane's frame arrives or RADIANCE_PP_FOL_RESERVE_MS pass; every other frame runs between meanwhile. Tokens =
 * one process (the same flags) at 4 lanes BG 2 at the wrap-around cut W(1,3) (L 2) and at W(0,2) (L 1), with FOL_ORDER 2 / 3 and
 * the BG_ROOM load, and at 3 lanes BG 1 W(1,3) (no other BG lane: every hold ends by the limit, 40 ms); at 2 lanes (no BG lane)
 * and at a boundary that is not declared (W(1,3), L 3 = t) the reserve is refused by name and the pair serves as without it. */
TEST(a_bg_bodys_reserve_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext_r = { "--max-num-seqs", "10", "--max-num-batched-tokens", "2112", "--max-model-len", "2048",
                                             "--prefill-span", "2", "--checkpoint-interval", "1024" };
    const std::vector<std::string> ext_b = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref_r, ref_s, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext_r));
        ref_r = bg_room_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    {
        Serving one;
        REQUIRE(one.start("", ext_b));
        ref_s = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { bool room; int lanes; const char* cut; const char* bg; const char* order; const char* res; const char* ms; int taken;
                 const char* post = nullptr; };
    long long n_all = 0, frame_all = 0, time_all = 0;
    for (const Arm a : { Arm{ false, 4, "1,3", "2", "2", "2", "300", 1 }, Arm{ false, 4, "0,2", "2", "3", "1", "300", 1 },
                         Arm{ true, 4, "1,3", "2", "2", "2", "300", 1 }, Arm{ false, 3, "1,3", "1", "2", "2", "40", 1 },
                         Arm{ false, 2, "1,3", nullptr, "2", "2", "300", 0 }, Arm{ false, 4, "1,3", "2", "2", "3", "300", 0 },
                         Arm{ false, 4, "1,3", "2", "2", nullptr, "300", 2, "2" } }) {
        std::vector<std::string> env = kSplitEnv;
        if (a.bg) env.push_back(std::string("RADIANCE_PP_BG_LANE=") + a.bg);
        env.push_back(std::string("RADIANCE_PP_FOL_ORDER=") + a.order);
        if (a.res) env.push_back(std::string("RADIANCE_PP_FOL_RESERVE=") + a.res);
        env.push_back(std::string("RADIANCE_PP_FOL_RESERVE_MS=") + a.ms);
        if (a.room) env.push_back("RADIANCE_PP_BG_ROOM=2112");
        for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        std::vector<std::string> ex = a.room ? ext_r : ext_b;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        if (a.post) {   /* fn4 pp_fol_reserve: an undeclared boundary is the follower's refusal, then the arm's own value */
            std::string out;
            Call c0;
            int st = c0.send(pp.port, "/admin/fn4", json{ { "pp_fol_reserve", 3 } }.dump()) ? c0.read(&out) : -1;
            CHECK_EQ(st, 400);
            const bool named = out.find("is not a declared segment boundary") != std::string::npos;
            if (!named) fprintf(stderr, "    POST pp_fol_reserve 3: %d %s\n", st, out.c_str());
            CHECK(named);
            Call c1;
            st = c1.send(pp.port, "/admin/fn4", json{ { "pp_fol_reserve", std::atoi(a.post) } }.dump()) ? c1.read(&out) : -1;
            CHECK_EQ(st, 200);
            if (st != 200) fprintf(stderr, "    POST pp_fol_reserve %s: %d %s\n", a.post, st, out.c_str());
        }
        std::vector<std::vector<int32_t>> got, ref;
        if (a.room) {
            got = bg_room_set(pp.port);
            ref = ref_r;
        } else {
            got = split_set(pp.port);
            const std::vector<std::vector<int32_t>> got_b = burst_set(pp.port);
            got.insert(got.end(), got_b.begin(), got_b.end());
            ref = ref_s;
            ref.insert(ref.end(), ref_b.begin(), ref_b.end());
        }
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long n = -1, by_frame = -1, by_time = -1;
        if (const size_t at = flog.rfind("tp8 loop IDEAS #9): "); at != std::string::npos)
            (void)std::sscanf(flog.c_str() + at, "tp8 loop IDEAS #9): %lld BG bodies held their layers L..%*d, %lld released by "
                                                 "another BG lane's frame, %lld by the", &n, &by_frame, &by_time);
        fprintf(stderr, "    RESERVE=%s%s (%s ms), FOL_ORDER=%s, BG lanes %s%s, %d lanes W(%s): %d of %zu requests differ; %lld bodies "
                        "held, %lld released by another BG frame, %lld by the limit\n", a.res ? a.res : "unset",
                a.post ? (std::string(" + POST pp_fol_reserve ") + a.post).c_str() : "", a.ms, a.order, a.bg ? a.bg : "none",
                a.room ? " + BG_ROOM=2112" : "", a.lanes, a.cut, differ, ref.size(), n, by_frame, by_time);
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        if (a.taken) {
            if (a.taken == 1)
                CHECK(flog.find(std::string("follower: RADIANCE_PP_FOL_RESERVE=") + a.res + " -- a BG newcomer's body holds") !=
                      std::string::npos);
            CHECK(n > 0);
            CHECK_EQ(n, by_frame + by_time);
            if (a.bg && a.bg[0] == '1') CHECK_EQ(by_frame, 0);   /* one BG lane: no other BG lane's frame */
            n_all += std::max(0LL, n);
            frame_all += std::max(0LL, by_frame);
            time_all += std::max(0LL, by_time);
        } else {
            CHECK(flog.find(std::string("follower: RADIANCE_PP_FOL_RESERVE=") + a.res + " is not taken here: ") != std::string::npos);
            CHECK_EQ(n, -1);   /* no reserve line */
        }
    }
    fprintf(stderr, "    all arms: %lld bodies held, %lld released by another BG lane's frame, %lld by the limit\n", n_all,
            frame_all, time_all);
    CHECK(n_all > 0);
    CHECK(time_all > 0);
}

/* tp8 loop F71 (RADIANCE_PP_PLAN_RESERVED=1 on the leader, DECODE round 26): a lane's inbox rows count where a plan takes the step's
 * max_tok room (option D's over-budget first prefill, lever NOA's room) -- planning only, so every request's tokens are one process's
 * at 4 lanes BG 2 (FOL_ORDER 2, the BEST form) and 3 lanes BG 1 with lent pieces in the steps, and nothing names a step over its
 * budget (sched_test lanes_an_inbox_piece_counts_against_an_over_budget_first_prefill reproduces the overrun without the env). */
TEST(plan_reserved_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    /* tp8 loop F83: the rule is the default since; the 4-lane arm runs with the env unset (the default), the 3-lane one with it at 1,
     * and a third arm with the rule before (env 0) under F83's inbox guard (RADIANCE_PP_INBOX_DEFER, default on): one process's tokens
     * whether or not a lent piece had to wait a step (its named lines are printed, not required) */
    struct Arm { int lanes; int bg; const char* cut; const char* env; };
    long long lent_all = 0;
    for (const Arm a : { Arm{ 4, 2, "1,3", nullptr }, Arm{ 3, 1, "0,2", "1" }, Arm{ 4, 2, "1,3", "0" } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(std::string("RADIANCE_PP_BG_LANE=") + std::to_string(a.bg));
        if (a.env) env.push_back(std::string("RADIANCE_PP_PLAN_RESERVED=") + a.env);
        for (const char* v : { "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1",
                               "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        const std::vector<std::vector<int32_t>> got = split_set(pp.port);
        const std::vector<std::vector<int32_t>> got_b = burst_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        REQUIRE_EQ(ref_b.size(), got_b.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) differ += ref[i] != got[i];
        for (size_t i = 0; i < ref_b.size(); ++i) differ += ref_b[i] != got_b[i];
        auto occ = [](const std::string& log, const std::string& tag) {
            long long n = 0;
            for (size_t at = log.find(tag); at != std::string::npos; at = log.find(tag, at + 1)) ++n;
            return n;
        };
        const long long lent = occ(llog, " lent to other lanes") - occ(llog, " 0 lent to other lanes");
        const long long named = occ(llog, "rows of other lanes' pieces");
        fprintf(stderr, "    RADIANCE_PP_PLAN_RESERVED=%s, BG lanes %d, %d lanes W(%s): %d of %zu requests differ; %lld prompts with lent chunks; "
                        "%lld 'rows of other lanes' pieces' lines, %lld F83 guard lines\n", a.env ? a.env : "unset (default)", a.bg, a.lanes, a.cut, differ,
                ref.size() + ref_b.size(), lent, named, occ(llog, "tp8 loop F83; the first such step"));
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        if (!a.env || a.env[0] != '0') CHECK_EQ(named, 0LL);
        else CHECK_EQ(occ(llog, "exceeds the pools sized at"), 0LL);   /* the guard: an overrun waits a step, never a refused build */
        lent_all += lent;
        /* tp8 loop D35: the leader's decode-chain host line at the run's end */
        long long dch = -1;
        double dch_p50 = -1, dch_mean = -1;
        const char* dkey = "decode chain on the leader host over the run (tp8 loop D35): ";
        if (const size_t at = llog.rfind(dkey); at != std::string::npos)
            (void)std::sscanf(llog.c_str() + at + std::strlen(dkey), "%lld decode steps of the lanes: their collect -> the lane's next decode "
                                                                    "step shipped p50 %lf / mean %lf", &dch, &dch_p50, &dch_mean);
        fprintf(stderr, "      D35: %lld decode lane steps, collect -> next decode step shipped p50 %.2f / mean %.2f ms\n", dch, dch_p50, dch_mean);
        CHECK(dch > 0);
        CHECK(dch_p50 >= 0 && dch_mean >= 0);
    }
    fprintf(stderr, "    all arms: %lld prompts with lent chunks\n", lent_all);
    CHECK(lent_all > 0);
}

/* tp8 loop D33 (DECODE round 26): the follower's segment set -- RADIANCE_PP_SEG_MAX=N declares at most N - 1 boundaries (the
 * bound before D33, 16, left the follower's last segment [25,32) whole at W(10,32): the end lump), fn4 pp_seg_set picks which
 * declared boundaries split a pass (n + 64 x s: every s-th, then the first n; 0 = all). At W(0,3) SEG_LAYERS=1 the follower
 * declares 1, 2: SEG_MAX=2 declares 1 only ([1,3) whole: the lump's stand-in); in process 128 = {2}, 1 = {1}, 0 = {1, 2}, POSTed
 * between request sets, and RADIANCE_PP_SEG_SET its start value. Every request's tokens are one process's at 4 lanes BG 2
 * (FOL_ORDER 2, the BEST form) and 3 lanes BG 1, and with a body reserve at 2 beside the set {1} (the reserve's boundary splits
 * whatever the set: bodies are held); a value out of range and a follower with no boundary are refused by name. */
TEST(follower_segment_set_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref, ref_b;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        ref_b = burst_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; int bg; bool seg; const char* seg_max; const char* seg_set; const char* res; const char* post1; const char* post2;
                 const char* bounds; };
    long long split_all = 0, held_all = 0;
    for (const Arm a : { Arm{ 4, 2, true, nullptr, nullptr, nullptr, "128", "1", "1, 2" },
                         Arm{ 4, 2, true, "2", nullptr, nullptr, nullptr, nullptr, "1" },
                         Arm{ 3, 1, true, "32", "128", nullptr, nullptr, "0", "1, 2" },
                         Arm{ 4, 2, true, nullptr, "1", "2", nullptr, nullptr, "1, 2" },
                         Arm{ 4, 2, false, nullptr, nullptr, nullptr, "1", nullptr, nullptr },
                         /* tp8 loop R78 (TEST note 20:25): -1 = back to the start's value (here RADIANCE_PP_SEG_SET=1, not 0 = all) */
                         Arm{ 4, 2, true, nullptr, "1", nullptr, "128", "-1", "1, 2" } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(std::string("RADIANCE_PP_BG_LANE=") + std::to_string(a.bg));
        env.push_back("RADIANCE_PP_FOL_ORDER=2");
        if (a.seg_max) env.push_back(std::string("RADIANCE_PP_SEG_MAX=") + a.seg_max);
        if (a.seg_set) env.push_back(std::string("RADIANCE_PP_SEG_SET=") + a.seg_set);
        if (a.res) env.push_back(std::string("RADIANCE_PP_FOL_RESERVE=") + a.res);
        if (a.seg) env.push_back("RADIANCE_PP_SEG_LAYERS=1");
        for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15",
                               "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start("0,3", ex, env));
        auto post = [&](int v, int want, const char* named) {
            std::string out;
            Call c;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_seg_set", v } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, want);
            if (st != want) fprintf(stderr, "    POST pp_seg_set %d: %d %s\n", v, st, out.c_str());
            if (named) {
                const bool has = out.find(named) != std::string::npos;
                if (!has) fprintf(stderr, "    POST pp_seg_set %d: %s\n", v, out.c_str());
                CHECK(has);
            }
        };
        if (a.seg) post(32, 400, "pp_seg_set takes n + 64 x s");
        if (a.post1 && !a.seg) post(std::atoi(a.post1), 400, "declared no segment boundary");
        if (a.post1 && a.seg) post(std::atoi(a.post1), 200, nullptr);
        const std::vector<std::vector<int32_t>> got = split_set(pp.port);
        if (a.post2) post(std::atoi(a.post2), 200, nullptr);
        const std::vector<std::vector<int32_t>> got_b = burst_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        REQUIRE_EQ(ref_b.size(), got_b.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        for (size_t i = 0; i < ref_b.size(); ++i) {
            CHECK(!ref_b[i].empty());
            if (ref_b[i] != got_b[i]) ++differ;
        }
        long long passes = -1, segs = -1, held = -1;
        if (const size_t at = flog.rfind(" passes ran in "); at != std::string::npos)
            if (const size_t b = flog.rfind("follower: ", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "follower: %lld passes ran in %lld segments", &passes, &segs);
        if (const size_t at = flog.rfind("tp8 loop IDEAS #9): "); at != std::string::npos)
            (void)std::sscanf(flog.c_str() + at, "tp8 loop IDEAS #9): %lld BG bodies held", &held);
        std::string sets;
        for (size_t at = flog.find("follower: pp_seg_set "); at != std::string::npos; at = flog.find("follower: pp_seg_set ", at + 1)) {
            const size_t e = flog.find('\n', at);
            const std::string ln = flog.substr(at, e == std::string::npos ? std::string::npos : e - at);
            if (const size_t p = ln.find("now ends its segments at "); p != std::string::npos)
                sets += (sets.empty() ? "" : " | ") + ln.substr(10, ln.find(' ', 21) - 10) + ": " + ln.substr(p + 25);
        }
        fprintf(stderr, "    SEG_LAYERS=%s SEG_MAX=%s SEG_SET=%s RESERVE=%s%s%s, BG lanes %d, %d lanes W(0,3): %d of %zu requests differ; "
                        "follower: %lld passes in %lld segments, %lld bodies held; sets [%s]\n", a.seg ? "1" : "unset",
                a.seg_max ? a.seg_max : "unset", a.seg_set ? a.seg_set : "unset", a.res ? a.res : "unset",
                a.post1 ? (std::string(" + POST ") + a.post1).c_str() : "", a.post2 ? (std::string(" + POST ") + a.post2).c_str() : "",
                a.bg, a.lanes, differ, ref.size() + ref_b.size(), passes, segs, held, sets.c_str());
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        if (!a.seg) {
            CHECK(flog.find("tp8 loop D33") == std::string::npos);   /* nothing of D33 without boundaries */
            continue;
        }
        CHECK(flog.find(std::string("in layer segments at the boundaries ") + a.bounds + " of W(0,3)") != std::string::npos);
        CHECK(passes > 0);
        split_all += std::max(0LL, passes);
        if (a.seg_max || a.seg_set)
            CHECK(flog.find("follower: segment set (tp8 loop D33): ") != std::string::npos);
        else
            CHECK(flog.find("follower: segment set (tp8 loop D33): ") == std::string::npos);
        if (a.post1) CHECK(flog.find(std::string("follower: pp_seg_set ") + a.post1 + " (tp8 loop D33)") != std::string::npos);
        if (a.post2 && std::strcmp(a.post2, "-1") != 0)
            CHECK(flog.find(std::string("follower: pp_seg_set ") + a.post2 + " (tp8 loop D33)") != std::string::npos);
        if (a.post2 && std::strcmp(a.post2, "-1") == 0) {
            /* tp8 loop R78: after 128's set {2}, the follower took -1 and its passes split at the start's set again (1 = {1}) */
            const size_t at128 = flog.find("follower: pp_seg_set 128 (tp8 loop D33): a split pass of W(0,3) now ends its segments at 2 (2 segments)");
            CHECK(at128 != std::string::npos);
            const size_t back = at128 == std::string::npos ? std::string::npos
                                : flog.find("follower: pp_seg_set 1 (tp8 loop D33): a split pass of W(0,3) now ends its segments at 1 (2 segments)", at128);
            if (back == std::string::npos) fprintf(stderr, "    follower:\n%s\n", tail(flog, 30).c_str());
            CHECK(back != std::string::npos);
            CHECK(flog.find("pp_seg_set=-1") != std::string::npos);   /* the follower's fn4 line: the request taken as asked */
        }
        if (a.post1 && std::strcmp(a.post1, "128") == 0)
            CHECK(flog.find("follower: pp_seg_set 128 (tp8 loop D33): a split pass of W(0,3) now ends its segments at 2 (2 segments)") !=
                  std::string::npos);
        if (a.post2 && std::strcmp(a.post2, "1") == 0)
            CHECK(flog.find("follower: pp_seg_set 1 (tp8 loop D33): a split pass of W(0,3) now ends its segments at 1 (2 segments)") !=
                  std::string::npos);
        if (a.seg_set && std::strcmp(a.seg_set, "128") == 0)
            CHECK(flog.find("follower: pp_seg_set 128 (tp8 loop D33): a split pass of W(0,3) now ends its segments at 2 (2 segments)") !=
                  std::string::npos);
        if (a.res) {
            CHECK(held > 0);   /* the reserve's boundary 2 split the bodies under the set {1} */
            held_all += std::max(0LL, held);
        }
    }
    fprintf(stderr, "    all arms: %lld split passes, %lld bodies held under pp_seg_set 1 + reserve 2\n", split_all, held_all);
    CHECK(split_all > 0);
    CHECK(held_all > 0);
}

/* tp8 dev D10 round 2: steps issued ahead beside the BG lanes' split passes, the best c32 start's form (W(0, t), the follower's
 * own lookup from X1's token ids, BG lanes in one-layer segments, ready-first tails): a frame the leader issued ahead arrives
 * about a leader tail before its X1 and waits between the BG pass's segments until X1 has landed. Tokens = one process at
 * 3 lanes (BG 1) and 4 lanes (BG 2), W(0,2) and W(0,3); steps were issued ahead, newcomers went to the BG lanes. */
TEST(issued_ahead_beside_bg_lanes_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "6", "--max-num-batched-tokens", "1040", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int k; };
    long long deferred_all = 0;
    for (const Arm a : { Arm{ 3, "0,2", 1 }, Arm{ 4, "0,2", 2 }, Arm{ 4, "0,3", 2 } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOLLOWER_EMBED=1",
                               "RADIANCE_PP_ISSUE_AHEAD=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        const std::vector<std::vector<int32_t>> got = split_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long bg = -1, n_ahead = -1, deferred = 0, passes = -1, parts = -1, between = -1, held = -1;
        if (const size_t at = llog.rfind("(RADIANCE_PP_BG_LANE, tp8 dev M8): "); at != std::string::npos)
            bg = std::atoll(llog.c_str() + at + std::strlen("(RADIANCE_PP_BG_LANE, tp8 dev M8): "));
        if (const size_t at = llog.rfind(" lane steps issued ahead of the collect"); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos) n_ahead = std::atoll(llog.c_str() + b + 19);
        if (const size_t at = flog.rfind(" frames issued ahead waited between"); at != std::string::npos)
            if (const size_t b = flog.rfind("follower: ", at); b != std::string::npos) deferred = std::atoll(flog.c_str() + b + 10);
        if (const size_t at = flog.rfind(" passes ran in "); at != std::string::npos)
            if (const size_t b = flog.rfind("follower: ", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "follower: %lld passes ran in %lld segments, %lld other passes between their "
                                                    "segments, %lld held", &passes, &parts, &between, &held);
        deferred_all += deferred;
        fprintf(stderr, "    issue ahead + FE + BG lanes %d, %d lanes W(%s): %d of %zu requests differ; %lld lane steps issued ahead, "
                        "%lld waited for their X1 between segments; %lld newcomers to BG lanes; follower %lld passes in %lld segments, "
                        "%lld passes between, %lld held\n", a.k, a.lanes, a.cut, differ, ref.size(), n_ahead, deferred, bg, passes,
                parts, between, held);
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK(n_ahead > 0);
        CHECK(bg > 0);
        CHECK(passes > 0);
        CHECK(flog.find("this node's pass takes the step's token ids from X1") != std::string::npos);
    }
    fprintf(stderr, "    frames issued ahead that waited between segments, all arms: %lld\n", deferred_all);
}

/* ------------------------------------------------------------------ tp8 dev D10 */
/* RADIANCE_PP_ISSUE_AHEAD=1 (both nodes): an undrafted decode lane's next step is planned, its head part released and its frame
 * shipped before the step's collect (Scheduler::step_next + ADV_TRUNK on the leader; the follower reads no token id). Tokens at
 * two and three lanes, W(0,2) and W(1,3) (alone, every lane in turn, and beside newcomers whose chunks are lent), are one
 * process's, and steps are issued ahead; round 2: with the follower's own embedding too (X1 carries the step's token ids, the
 * follower takes them before its lookup), W(0,2) / W(0,3); the KL recordings at two and three lanes are one process's, W(1,3)
 * and W(0,2) with the follower's lookup. */
TEST(lane_steps_issued_ahead_of_the_collect_serve_and_record_what_one_process_does) {
    REQUIRE(world().ok);
    tiny::TempDir d("pp_ia");
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "6" }));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; bool fe; };
    /* tp8 dev D10 round 2: beside the follower's own lookup too (X1 carries the step's token ids, the leader's card's, which
     * the follower takes before its lookup): W(0,2) at two and three lanes, W(0,3) at two */
    for (const Arm a : { Arm{ 2, "0,2", false }, Arm{ 3, "0,2", false }, Arm{ 2, "1,3", false }, Arm{ 3, "1,3", false },
                         Arm{ 2, "0,2", true }, Arm{ 3, "0,2", true }, Arm{ 2, "0,3", true } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_ISSUE_AHEAD=1");
        if (a.fe) env.push_back("RADIANCE_PP_FOLLOWER_EMBED=1");
        Serving pp;
        REQUIRE(pp.start(a.cut, lane_shape(a.lanes), env));
        const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) {
                ++differ;
                if (std::getenv("IA_DEBUG")) {
                    size_t k = 0;
                    while (k < ref[i].size() && k < got[i].size() && ref[i][k] == got[i][k]) ++k;
                    std::string r1, g1;
                    for (size_t j = k > 2 ? k - 2 : 0; j < k + 4 && j < ref[i].size(); ++j) r1 += std::to_string(ref[i][j]) + " ";
                    for (size_t j = k > 2 ? k - 2 : 0; j < k + 4 && j < got[i].size(); ++j) g1 += std::to_string(got[i][j]) + " ";
                    fprintf(stderr, "      prompt %zu: first difference at %zu of %zu / %zu: ref %s| got %s\n", i, k, ref[i].size(),
                            got[i].size(), r1.c_str(), g1.c_str());
                }
            }
        }
        long long n_ahead = -1;   /* the last count line's */
        if (const size_t at = llog.rfind(" lane steps issued ahead of the collect"); at != std::string::npos) {
            const size_t b = llog.rfind("two-node pipeline: ", at);
            if (b != std::string::npos) n_ahead = std::atoll(llog.c_str() + b + 19);
        }
        fprintf(stderr, "    issue ahead, %d lane(s) W(%s)%s: %d of %zu prompts differ; lane steps issued ahead %lld; pieces lent "
                        "%lld\n", a.lanes, a.cut, a.fe ? " + follower embeds" : "", differ, ref.size(), n_ahead,
                log_count(llog, "newcomer split: "));
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 20).c_str());
        CHECK(llog.find("RADIANCE_PP_ISSUE_AHEAD=1 -- an undrafted decode lane's next step") != std::string::npos);
        CHECK(n_ahead > 0);
        if (!a.fe) {
            CHECK(flog.find("follower: RADIANCE_PP_ISSUE_AHEAD=1 -- this node's pass reads no token id") != std::string::npos);
        } else {
            CHECK(llog.find("X1 carries the step's token ids, which the follower takes before it reads any (round 2)") !=
                  std::string::npos);
            CHECK(flog.find("follower: RADIANCE_PP_ISSUE_AHEAD=1 -- this node's pass takes the step's token ids from X1") !=
                  std::string::npos);
        }
    }
    const std::string rec = record_single(d / "single", { "--max-num-seqs", "6" });
    REQUIRE(!rec.empty());
    for (const int lanes : { 2, 3 }) {
        const std::string out = d / ("pp-" + std::to_string(lanes));
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_ISSUE_AHEAD=1");
        const PipeRun pr = record_pipeline(out, "1,3", env, lane_shape(lanes), lane_shape(lanes), env);
        if (pr.leader != 0 || pr.follower != 0)
            fprintf(stderr, "    %d lanes: leader %d, follower %d\n    leader:\n%s\n    follower:\n%s\n", lanes, pr.leader,
                    pr.follower, tail(pr.llog).c_str(), tail(pr.flog).c_str());
        CHECK_EQ(pr.leader, 0);
        CHECK_EQ(pr.follower, 0);
        std::string why;
        const bool same = pr.leader == 0 && same_recording(rec, out, &why);
        long long n_rec = -1;
        if (const size_t at = pr.llog.rfind(" lane steps issued ahead of the collect"); at != std::string::npos) {
            const size_t b = pr.llog.rfind("two-node pipeline: ", at);
            if (b != std::string::npos) n_rec = std::atoll(pr.llog.c_str() + b + 19);
        }
        fprintf(stderr, "    issue ahead, %d lane(s) W(1,3): recording %s; lane steps issued ahead %lld\n", lanes,
                same ? "identical" : why.c_str(), n_rec);
        CHECK(same);
    }
    /* tp8 dev D10 round 2: the recordings with the follower's own lookup from X1's token ids (every pass's X1 carries them,
     * issued ahead or not) at W(0,2), two and three lanes */
    for (const int lanes : { 2, 3 }) {
        const std::string out = d / ("pp-fe-" + std::to_string(lanes));
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_ISSUE_AHEAD=1");
        env.push_back("RADIANCE_PP_FOLLOWER_EMBED=1");
        const PipeRun pr = record_pipeline(out, "0,2", env, lane_shape(lanes), lane_shape(lanes), env);
        if (pr.leader != 0 || pr.follower != 0)
            fprintf(stderr, "    %d lanes FE: leader %d, follower %d\n    leader:\n%s\n    follower:\n%s\n", lanes, pr.leader,
                    pr.follower, tail(pr.llog).c_str(), tail(pr.flog).c_str());
        CHECK_EQ(pr.leader, 0);
        CHECK_EQ(pr.follower, 0);
        std::string why;
        const bool same = pr.leader == 0 && same_recording(rec, out, &why);
        fprintf(stderr, "    issue ahead + follower embeds, %d lane(s) W(0,2): recording %s\n", lanes,
                same ? "identical" : why.c_str());
        CHECK(same);
        CHECK(pr.flog.find("this node's pass takes the step's token ids from X1") != std::string::npos);
    }
}

/* tp8 loop F73 (lq189: a card could not back the KV pool made again right after freeing it -> startup stopped): the remake is
 * retried for ~2 s, then the pool is kept at its old size (a WARN; that card's headroom stays short by the unseen part) instead of
 * stopping the start. RADIANCE_KV_PLACED_TEST_FAIL=N refuses the first N tries: 3 -> made after the retries (given back as
 * before), 400 -> kept on every rank of both nodes; the pair serves one process's greedy tokens at 2 lanes W(1,3) either way. */
TEST(kv_placed_remake_retries_then_keeps_the_pool) {
    REQUIRE(world().ok);
    const std::vector<std::string> big = { "--max-model-len", "262144" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", cat({ "--max-num-seqs", "6" }, big)));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    for (const char* fail : { "3", "400" }) {
        const std::vector<std::string> kvp = { "RADIANCE_KV_PLACED=1", "RADIANCE_KV_PLACED_TEST_MIB=48",
                                               std::string("RADIANCE_KV_PLACED_TEST_FAIL=") + fail };
        Serving pp;
        REQUIRE(pp.start("1,3", cat(lane_shape(2), big), cat(kSplitEnv, kvp)));
        const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) if (ref[i] != got[i]) ++differ;
        int kept = 0, gave = 0;
        for (const std::string* log : { &llog, &flog }) {
            if (log->find("-- kept at ") != std::string::npos && log->find("(tp8 loop F73)") != std::string::npos) ++kept;
            if (log->find("RADIANCE_KV_PLACED=1: the KV pool gave back") != std::string::npos) ++gave;
        }
        fprintf(stderr, "    TEST_FAIL=%s, 2 lanes W(1,3), RADIANCE_KV_PLACED=1: %d of %zu prompts differ; kept on %d node(s), gave back on %d\n",
                fail, differ, ref.size(), kept, gave);
        CHECK_EQ(differ, 0);
        if (std::strcmp(fail, "3") == 0) {
            CHECK_EQ(gave, 2);
        } else {
            CHECK_EQ(kept, 2);
        }
        if (differ || (std::strcmp(fail, "3") == 0 ? gave != 2 : kept != 2))
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 40).c_str());
    }
}

/* tp8 loop F66 (lever KVP): RADIANCE_KV_PLACED=1 on both nodes with RADIANCE_KV_PLACED_TEST_MIB=48 (48 MiB a card
 * "lost beside the budget", the host backend's stand-in for the page tables a card's mapped host memory costs):
 * each KV pool gives it back before the count, the node that pages more returns its pages past the agreed count,
 * and the pair still serves one process's greedy tokens at 1 / 2 / 3 lanes and records one process's KL at a
 * wrap-around cut. */
TEST(kv_placed_pools_serve_and_record_what_one_process_does) {
    REQUIRE(world().ok);
    const std::vector<std::string> kvp = { "RADIANCE_KV_PLACED=1", "RADIANCE_KV_PLACED_TEST_MIB=48" };
    /* a context long enough that the cache takes the whole card (6 x 262144 tokens at 1 KiB a token > 512 MiB):
     * nothing beside the pools absorbs the 48 MiB, as on the cards */
    const std::vector<std::string> big = { "--max-model-len", "262144" };
    const auto check_logs = [](const std::string& llog, const std::string& flog, const char* what, bool lead_back) {
        int gave = 0, back = 0;
        for (const std::string* log : { &llog, &flog }) {
            CHECK(log->find("VRAM placed since the budget read the cards that the budget did not count") != std::string::npos);
            if (log->find("RADIANCE_KV_PLACED=1: the KV pool gave back") != std::string::npos) ++gave;
            if (log->find("paged more than the agreed") != std::string::npos) ++back;
        }
        CHECK_EQ(gave, 2);          /* both nodes gave the 48 MiB a card back before the count */
        /* the leader on the larger card returned its pages past the follower's count (equal cards: nothing past it) */
        if (lead_back) CHECK(llog.find("paged more than the agreed") != std::string::npos);
        else CHECK_EQ(back, 0);
        const std::string tag = "KV capped on both nodes before the carve at ";
        const size_t at_l = llog.find(tag), at_f = flog.find(tag);
        CHECK(at_l != std::string::npos && at_f != std::string::npos);
        if (at_l != std::string::npos && at_f != std::string::npos)
            CHECK_EQ(std::atoll(llog.c_str() + at_l + tag.size()), std::atoll(flog.c_str() + at_f + tag.size()));
        fprintf(stderr, "    %s: gave back on %d node(s), pages past the count returned on %d\n", what, gave, back);
        if (gave != 2 || (lead_back && back < 1))
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 40).c_str());
    };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", cat({ "--max-num-seqs", "6" }, big)));
        ref = lane_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    for (int lanes : { 1, 2, 3 }) {
        Serving pp;
        REQUIRE(pp.start("1,3", cat(lane_shape(lanes), big), cat(kSplitEnv, kvp)));
        const std::vector<std::vector<int32_t>> got = lane_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) if (ref[i] != got[i]) ++differ;
        fprintf(stderr, "    %d lane(s) W(1,3), RADIANCE_KV_PLACED=1: %d of %zu prompts differ\n", lanes, differ, ref.size());
        CHECK_EQ(differ, 0);
        check_logs(pp.lead.output(), pp.fol.output(), lanes == 1 ? "1 lane" : lanes == 2 ? "2 lanes" : "3 lanes", false);
    }
    tiny::TempDir d("pp_kvp_rec");
    const std::string rec = record_single(d / "single", cat({ "--max-num-seqs", "6" }, big));
    REQUIRE(!rec.empty());
    for (const char* cut : { "1,3", "0,2" }) {
        const std::string out = d / (std::string("pp-") + cut);
        const std::vector<std::string> env = cat(kSplitEnv, kvp);
        /* the follower on a smaller card binds; RADIANCE_KV_PLACED is each node's own (rendezvous) */
        const PipeRun pr = record_pipeline(out, cut, cat(env, { "RADIANCE_HOST_VRAM_MIB=384" }), cat(lane_shape(2), big),
                                           cat(lane_shape(2), big), env);
        CHECK_EQ(pr.leader, 0);
        CHECK_EQ(pr.follower, 0);
        std::string why;
        const bool same = pr.leader == 0 && same_recording(rec, out, &why);
        fprintf(stderr, "    2 lanes W(%s), RADIANCE_KV_PLACED=1: recording %s\n", cut, same ? "identical" : why.c_str());
        CHECK(same);
        if (!same) fprintf(stderr, "    leader:\n%s\n", tail(pr.llog, 30).c_str());
        check_logs(pr.llog, pr.flog, cut, true);
    }
}

/* tp8 loop D38a: the DSpark drafter on a pipeline's leader (its tap, layer 3, in the leader's tail at W(0,2) / W(1,3) /
 * W(0,3)), at one lane, two and three: the drafted pair serves the drafted one process's tokens (= the plain greedy
 * tokens) and drafts, some accepted -- the host arm D38 (issue-ahead of drafted lanes) is proved against. A tap given to
 * the follower is refused by name. */
TEST(d38a_a_drafted_pipeline_serves_one_process_tokens_at_one_two_and_three_lanes) {
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    std::vector<Drafted> ref;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", cat(spec, { "--max-num-seqs", "6" })));
        ref = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    for (const auto& [lanes, cut] : { std::pair<int, const char*>{ 1, "0,2" }, { 2, "1,3" }, { 3, "0,3" }, { 2, "0,2" } }) {
        Serving pp;
        pp.model = worldds().llama_rad;
        REQUIRE(pp.start(cut, cat(spec, lane_shape(lanes)), kSplitEnv));
        const std::vector<Drafted> got = drafted_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        REQUIRE_EQ(ref.size(), got.size());
        long long drafted = 0, accepted = 0;
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].tok.empty());
            if (ref[i].tok != got[i].tok) ++differ;
            drafted += got[i].drafted;
            accepted += got[i].accepted;
        }
        fprintf(stderr, "    %d lane(s) W(%s): %d of %zu prompts differ; %lld drafted, %lld accepted\n", lanes, cut, differ,
                ref.size(), drafted, accepted);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(pp.lead.output()).c_str(),
                            tail(pp.fol.output()).c_str());
        CHECK_EQ(differ, 0);
        CHECK(drafted > accepted);
        CHECK(accepted > 0);
    }
    /* W(2,4): the tap (layer 3) is the follower's -- refused by name, the pair does not start */
    {
        Serving pp;
        pp.model = worldds().llama_rad;
        const bool up = pp.start("2,4", cat(spec, lane_shape(2)), kSplitEnv);
        CHECK(!up);
        const std::string f = pp.fol.output() + pp.lead.output();
        const bool named = f.find("every tap must be a leader layer") != std::string::npos;
        if (!named) fprintf(stderr, "    W(2,4):\n%s\n", tail(f).c_str());
        CHECK(named);
    }
}

/* tp8 loop D60 (RADIANCE_PP_POST_PHASES=1, the leader; a log line only): D35's decode chain by phase on the DSpark-DRAFTED fixture
 * -- every request's tokens are one process's with the line on (2 lanes W(1,3), 3 lanes W(0,3), BEST's shape 4 lanes
 * BG 2 W(1,3) + READY_FIRST), the window lines (RADIANCE_PP_BGRATE_LINE_S=1) and the run's line count closed chains, the phases
 * telescope (their means sum to 'collect -> head issued'; drafter finish .. ranks' issue sum to 'the drafter's end -> its next
 * head issued'), and a start without the env (or with a value other than 1, refused by name) prints no D60 line. */
TEST(d60_post_phases_line_on_the_drafted_pipeline_keeps_one_process_tokens) {
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    std::vector<Drafted> ref;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", cat(spec, { "--max-num-seqs", "6" })));
        ref = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; int bg; const char* cut; const char* val; bool dship = false; };
    /* tp8 loop D78: "2" = D60's line + 'release + ship' by part (two arms: 2 lanes and BEST's shape); "3" is refused by name.
     * tp8 loop D79: + RADIANCE_PP_DRAFT_SHIP=1 (the drafter builds out at the drafter wait) at 2 / 3 lanes and BEST's shape */
    for (const Arm a : { Arm{ 2, -1, "1,3", "1" }, Arm{ 3, -1, "0,3", "1" }, Arm{ 4, 2, "1,3", "1" }, Arm{ 2, -1, "1,3", nullptr },
                         Arm{ 2, -1, "1,3", "3" }, Arm{ 2, -1, "1,3", "2" }, Arm{ 4, 2, "1,3", "2" }, Arm{ 2, -1, "1,3", "2", true },
                         Arm{ 3, -1, "0,3", "2", true }, Arm{ 4, 2, "1,3", "2", true } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_BGRATE_LINE_S=1");
        if (a.val) env.push_back(std::string("RADIANCE_PP_POST_PHASES=") + a.val);
        if (a.dship) env.push_back("RADIANCE_PP_DRAFT_SHIP=1");
        if (a.bg >= 0) {
            env.push_back(std::string("RADIANCE_PP_BG_LANE=") + std::to_string(a.bg));
            env.push_back("RADIANCE_PP_READY_FIRST=1");
        }
        Serving pp;
        pp.model = worldds().llama_rad;
        REQUIRE(pp.start(a.cut, cat(spec, lane_shape(a.lanes)), env));
        const std::vector<Drafted> got = drafted_set(pp.port);
        std::this_thread::sleep_for(std::chrono::milliseconds(1200));   /* one window line past the last request */
        (void)drafted_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        long long drafted = 0, accepted = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (ref[i].tok != got[i].tok) ++differ;
            drafted += got[i].drafted;
            accepted += got[i].accepted;
        }
        long long wins = 0;
        for (size_t at = llog.find("by phase over the last "); at != std::string::npos; at = llog.find("by phase over the last ", at + 1))
            ++wins;
        const bool any = llog.find("by phase over") != std::string::npos;
        const char* rkey = "by phase over the run (tp8 loop D60): ";
        long long n = -1, drops = -1;
        double m[10] = {}, p[10] = {}, ended = -1, x2w = -1;
        int got_n = 0;
        if (const size_t at = llog.rfind(rkey); at != std::string::npos)
            got_n = std::sscanf(llog.c_str() + at + std::strlen(rkey),
                                "%lld chains (%lld not closed); p50 / mean ms -- commit %lf / %lf, the drafter's end (card) %lf / %lf (%lf %% "
                                "had ended before the wait), drafter finish %lf / %lf, bookkeeping %lf / %lf, the loop until the lane plans %lf "
                                "/ %lf, plan %lf / %lf, release + ship %lf / %lf, the ranks' issue %lf / %lf; the drafter's end -> its next "
                                "head issued %lf / %lf, collect -> head issued %lf / %lf; another lane's X2 had landed at the drafter's end in "
                                "%lf",
                                &n, &drops, &p[0], &m[0], &p[1], &m[1], &ended, &p[2], &m[2], &p[3], &m[3], &p[4], &m[4], &p[5], &m[5],
                                &p[6], &m[6], &p[7], &m[7], &p[8], &m[8], &p[9], &m[9], &x2w);
        double sum_all = 0, sum_host = 0;
        for (int k = 0; k < 8; ++k) sum_all += m[k];
        for (int k = 2; k < 8; ++k) sum_host += m[k];
        fprintf(stderr, "    %d lanes%s W(%s) POST_PHASES=%s: %d of %zu prompts differ (%lld drafted, %lld accepted); D60 %lld chains (%lld "
                        "not closed), %lld window lines; mean ms commit %.2f, drafter end %.2f (%.0f %% ended), finish %.2f, book %.2f, "
                        "loop %.2f, plan %.2f, ship %.2f, issue %.2f; drafter end -> head %.2f (parts %.2f), collect -> head %.2f "
                        "(parts %.2f); X2 landed %.1f %%\n",
                a.lanes, a.bg >= 0 ? " BG 2" : "", a.cut, a.val ? a.val : "unset", differ, ref.size(), drafted, accepted, n, drops, wins,
                m[0], m[1], ended, m[2], m[3], m[4], m[5], m[6], m[7], m[8], sum_host, m[9], sum_all, x2w);
        CHECK_EQ(differ, 0);
        CHECK(accepted > 0);
        /* tp8 loop D78: the release + ship split's run line (POST_PHASES=2 only) */
        const char* r78 = "release + ship by part over the run (tp8 loop D78): ";
        long long rn = -1;
        double rp[14] = {}, rm8[14] = {}, rdq = -1, rbytes = -1, rsum = -1;
        int got_r = 0;
        if (const size_t at = llog.rfind(r78); at != std::string::npos)
            got_r = std::sscanf(llog.c_str() + at + std::strlen(r78),
                                "%lld decode heads; p50 / mean ms -- the lane loop after the plan %lf / %lf, select + clears %lf / %lf, the "
                                "fn4 switches %lf / %lf, psk_release %lf / %lf, the draft lend / W %lf / %lf, the arena %lf / %lf, the ranks' "
                                "kv.follow %lf / %lf, kvstream runs + bound %lf / %lf, checkpoint restores %lf / %lf, the band choice %lf / "
                                "%lf, the drafter builds sent %lf / %lf (%lf a head), the frame made %lf / %lf (%lf bytes a head), the frame "
                                "sent %lf / %lf, the notes %lf / %lf; their mean sum %lf",
                                &rn, &rp[0], &rm8[0], &rp[1], &rm8[1], &rp[2], &rm8[2], &rp[3], &rm8[3], &rp[4], &rm8[4], &rp[5], &rm8[5],
                                &rp[6], &rm8[6], &rp[7], &rm8[7], &rp[8], &rm8[8], &rp[9], &rm8[9], &rp[10], &rm8[10], &rdq, &rp[11],
                                &rm8[11], &rbytes, &rp[12], &rm8[12], &rp[13], &rm8[13], &rsum);
        double rparts = 0;
        for (int k = 0; k < 14; ++k) rparts += rm8[k];
        const bool any78 = llog.find("(tp8 loop D78)") != std::string::npos;
        /* tp8 loop D79's run line */
        const char* r79 = "drafter builds shipped at the drafter wait over the run (tp8 loop D79): ";
        long long dfl = -1, dbu = -1;
        double dms = -1;
        int got_d = 0;
        if (const size_t at = llog.rfind(r79); at != std::string::npos)
            got_d = std::sscanf(llog.c_str() + at + std::strlen(r79), "%lld flushes, %lld builds, %lf ms a flush", &dfl, &dbu, &dms);
        if (a.dship) fprintf(stderr, "    D79: %lld flushes, %lld builds, %.3f ms a flush\n", dfl, dbu, dms);
        CHECK_EQ(got_d == 3, a.dship);
        if (a.dship) {
            CHECK(dfl > 0);
            CHECK(dbu >= dfl);
            CHECK(rdq <= 0.5);   /* the builds left the head's path (the host stand-in: 2.02-2.04 a head without the env) */
        }
        if (a.val && !std::strcmp(a.val, "2"))
            fprintf(stderr, "    D78: %lld heads, mean ms loop %.3f sel %.3f sw %.3f psk %.3f lend %.3f arena %.3f follow %.3f kvs %.3f restore "
                            "%.3f band %.3f draftq %.3f (%.2f a head) frame %.3f (%.0f B) send %.3f notes %.3f; sum %.2f (parts %.2f) vs D60 "
                            "release + ship %.2f\n", rn, rm8[0], rm8[1], rm8[2], rm8[3], rm8[4], rm8[5], rm8[6], rm8[7], rm8[8], rm8[9], rm8[10],
                    rdq, rm8[11], rbytes, rm8[12], rm8[13], rsum, rparts, m[6]);
        if (a.val && (!std::strcmp(a.val, "1") || !std::strcmp(a.val, "2"))) {
            CHECK_EQ(got_n, 24);
            CHECK(n > 0);
            CHECK(wins > 0);
            CHECK(ended >= 0 && ended <= 100);
            for (int k = 0; k < 10; ++k) CHECK(m[k] >= 0 && p[k] >= 0);
            CHECK(std::fabs(sum_all - m[9]) <= 0.05);    /* the parts telescope: 8 means printed to 0.01 ms */
            CHECK(std::fabs(sum_host - m[8]) <= 0.04);
            CHECK(m[9] + 0.01 >= m[8]);
            if (got_n != 24) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
            if (!std::strcmp(a.val, "2")) {   /* tp8 loop D78 */
                CHECK_EQ(got_r, 32);
                CHECK_EQ(rn, n);                          /* every closed chain's head was split */
                for (int k = 0; k < 14; ++k) CHECK(rm8[k] >= 0 && rp[k] >= 0);
                CHECK(std::fabs(rparts - rsum) <= 0.08);  /* 14 means printed to 0.01 ms */
                CHECK(std::fabs(rsum - m[6]) <= 0.02);    /* = D60's release + ship (the same chains, both from t[6] -> t[7]) */
                CHECK(rdq >= 0);                           /* the drafter builds a head (printed) */
                CHECK(rbytes > 0);
                const bool win78 = llog.find("release + ship by part over the last ") != std::string::npos;
                CHECK(win78);
                if (got_r != 32) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
            } else {
                CHECK(!any78);                             /* level 1: D60's line only */
            }
        } else {
            CHECK(!any);   /* no D60 phase line (a value other than 1 / 2: the refusal's warning only) */
            CHECK(!any78);
            if (a.val) CHECK(llog.find("RADIANCE_PP_POST_PHASES=3 is not taken") != std::string::npos);
        }
    }
}

/* tp8 loop D80 (RADIANCE_PP_POST_AHEAD=1, the leader, beside RADIANCE_PP_ISSUE_AHEAD=1 on both nodes): a DSpark-DRAFTED decode
 * lane's next step is planned right after its commit (Scheduler::step_next_post: every row at its committed end, the drafter's
 * count of drafts whose ids the card writes, ADV_TRUNK), its head released and its frame shipped while the card still runs the
 * step's drafter passes. Every request's tokens are one process's at 1 lane W(0,2) (the classic loop: the env does nothing
 * there), 2 lanes W(1,3) (the wrap-around cut: the
 * leader holds both ends), 3 lanes W(0,3), BEST's shape (4 lanes BG 2 + READY_FIRST, W(1,3)) and with the follower's own lookup
 * from X1's ids (FE, 2 lanes W(0,2)); heads are issued so (the run line's count > 0, with the KV-copy check every 4 trunk steps
 * at 2 lanes: 0 differ); ISSUE_AHEAD alone prints no D80 line; a value other than 0 / 1 / 2 is refused by name (2 = D80c). (KL recordings do
 * not take it: --kld-record reads the ids after the drafter, so the step goes without -- counted 'ids not read early'.) */
TEST(d80_post_commit_issue_ahead_of_drafted_lanes_keeps_one_process_tokens) {
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    std::vector<Drafted> ref;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", cat(spec, { "--max-num-seqs", "6" })));
        ref = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    /* tband: D50 / D51's tail band beside it (RADIANCE_LLAMA_PP_TBAND=1 + _COPY=1, RADIANCE_PP_TAIL_BAND 4 = every held decode step a band
     * pass, 5 = by the measured bound) at BEST's shape -- START DC8S's forms -- with the KV-copy check every 4 trunk steps */
    struct Arm { int lanes; int bg; const char* cut; const char* val; bool fe = false; bool kvc = false; int tband = 0; };
    for (const Arm a : { Arm{ 1, -1, "0,2", "1" }, Arm{ 2, -1, "1,3", "1" }, Arm{ 3, -1, "0,3", "1" }, Arm{ 4, 2, "1,3", "1" },
                         Arm{ 2, -1, "0,2", "1", true }, Arm{ 2, -1, "1,3", "1", false, true }, Arm{ 4, 2, "1,3", "1", false, true, 4 },
                         Arm{ 4, 2, "1,3", "1", false, true, 5 }, Arm{ 2, -1, "1,3", nullptr }, Arm{ 2, -1, "1,3", "3" } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_ISSUE_AHEAD=1");
        if (a.fe) env.push_back("RADIANCE_PP_FOLLOWER_EMBED=1");
        if (a.tband) {
            env.push_back("RADIANCE_LLAMA_PP_TBAND=1");
            env.push_back("RADIANCE_LLAMA_PP_TBAND_COPY=1");
            env.push_back("RADIANCE_PP_TAIL_BAND=" + std::to_string(a.tband));
            if (a.tband == 5) {
                env.push_back("RADIANCE_PP_NODE_IDLE=1");
                env.push_back("RADIANCE_PP_LOAD_REPORT_MS=25");
            }
        }
        if (a.kvc) {   /* the stand-in copies its KV layers so the core's check has something to compare */
            env.push_back("RADIANCE_LLAMA_PP_KVCOPY=1");
            env.push_back("RADIANCE_PP_KV_CHECK=4");
        }
        if (a.bg >= 0) {
            env.push_back(std::string("RADIANCE_PP_BG_LANE=") + std::to_string(a.bg));
            env.push_back("RADIANCE_PP_READY_FIRST=1");
        }
        Serving pp;
        pp.model = worldds().llama_rad;
        if (a.val) pp.lenv_more.push_back(std::string("RADIANCE_PP_POST_AHEAD=") + a.val);
        const bool up = pp.start(a.cut, cat(spec, lane_shape(a.lanes)), env);
        if (a.val && !std::strcmp(a.val, "3")) {   /* refused by name: the leader's loop stops at its start (2 = D80c's: d80c_*) */
            if (up) {
                (void)drafted_set(pp.port);
                kill(pp.lead.child.pid, SIGTERM);
            }
            (void)pp.lead.finish(60);
            (void)pp.fol.finish(30);
            const std::string llog = pp.lead.output();
            const bool named = llog.find("RADIANCE_PP_POST_AHEAD=3: only 1 (tp8 loop D80), 2 (+ D80c) or 0") != std::string::npos;
            if (!named) fprintf(stderr, "    POST_AHEAD=3:\n%s\n", tail(llog, 20).c_str());
            CHECK(named);
            continue;
        }
        REQUIRE(up);
        const std::vector<Drafted> got = drafted_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        long long drafted = 0, accepted = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].tok.empty());
            if (ref[i].tok != got[i].tok) ++differ;
            drafted += got[i].drafted;
            accepted += got[i].accepted;
        }
        const char* key = " lane steps' heads issued in their lane's drafter wait after the commit";
        long long n_post = -1;
        if (const size_t at = llog.rfind(key); at != std::string::npos) {
            const size_t b = llog.rfind("two-node pipeline: ", at);
            if (b != std::string::npos) n_post = std::atoll(llog.c_str() + b + 19);
        }
        long long kv_ok = 0;
        for (size_t at = 0; (at = flog.find("on both nodes (", at)) != std::string::npos; ++at) ++kv_ok;
        long long n_band = -1;   /* D39 / D50's run line: lane steps that ran as tail band passes */
        if (const size_t at = llog.rfind(" lane steps ran as tail band passes"); at != std::string::npos) {
            const size_t b = llog.rfind("two-node pipeline: ", at);
            if (b != std::string::npos) n_band = std::atoll(llog.c_str() + b + 19);
        }
        fprintf(stderr, "    D80 %s, %d lane(s)%s W(%s)%s%s%s: %d of %zu prompts differ; %lld drafted, %lld accepted; heads issued in "
                        "the drafter wait %lld; KV checks equal %lld; tail band passes %lld\n", a.val ? a.val : "unset", a.lanes,
                a.bg >= 0 ? " BG 2" : "", a.cut, a.fe ? " + follower embeds" : "",
                a.kvc ? " + KV check 4" : "",
                a.tband ? (a.tband == 4 ? " + tail band 4" : " + tail band 5") : "", differ, ref.size(), drafted, accepted, n_post,
                kv_ok, n_band);
        if (const size_t at = llog.rfind(key); at != std::string::npos) {   /* the run line itself: why a tail went without */
            const size_t e = llog.find('\n', at);
            fprintf(stderr, "      %s\n", llog.substr(at + 1, e == std::string::npos ? std::string::npos : e - at - 1).c_str());
        }
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 20).c_str());
        CHECK_EQ(differ, 0);
        CHECK(drafted > accepted);
        CHECK(accepted > 0);
        if (a.val && a.lanes == 1) {
            CHECK(llog.find("tp8 loop D80") == std::string::npos);   /* one lane: the classic step loop, which reads no D80 env */
        } else if (a.val) {
            CHECK(llog.find("RADIANCE_PP_POST_AHEAD=1 -- a drafted decode lane's next step is planned after its commit") !=
                  std::string::npos);
            if (n_post <= 0) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
            CHECK(n_post > 0);
            /* tail band 4 bands every held decode step (the in-process control): passes > 0 always; 5 (D51) bands while the
             * follower's card worked more than the leader's -- on a loaded host that can hold for none of this short run's steps
             * (the full set at 76ab31b1, load ~19: 0 passes, 0 of 6 differ), so only its line is asked there */
            if (a.tband == 4) CHECK(n_band > 0);
            if (a.tband == 5) CHECK(n_band >= 0);
            if (a.kvc) {
                CHECK(kv_ok >= 4);
                CHECK(flog.find("NOT the owner's bytes") == std::string::npos);
            }
        } else {
            CHECK(llog.find("tp8 loop D80") == std::string::npos);
        }
    }
}
/* tp8 DRAFTER round 157 (COORD 22:21, DS AGENTX IMAGE): RADIANCE_DRAFT_FORCE_AL (measurement only) on the DSpark-drafted
 * pipeline -- the forced count is drawn on the leader (its card's ADV_ACCEPT and its host's collect_step from one key) and
 * the follower runs no acceptance. Load: eight requests at once, 320 tokens each under ignore_eos (the AgentX harness's
 * form), on the DSpark fixture at its block 3 with the golden DeepSeek V4.1 Flash table (thinking_on depths 1-3). Arms: one
 * process; the pair at 2 lanes W(1,3) with issue-ahead (D10) + post-commit issue-ahead (D80), the env on both nodes; the
 * pair at 4 lanes BG 2 W(1,3) + the KV-copy check every 4 steps, the env on the LEADER only (the follower's names it
 * through RADIANCE_PP_ALLOW_DIFF, as TEST's start kit does). Each arm: both nodes exit 0, every request its 320 tokens, no
 * card / host disagreement ('the card accepted'), the leader's stop line by depth within 4 binomial sigmas (+ 0.002) of
 * the table at every depth with >= 200 verifies and >= 600 verifies over all, 0 cut by a stop token, the follower's
 * own line where it carries the env; the record (RADIANCE_SPEC_DECODE_METRICS=1) on the pair's /v1/completions with
 * mean_acceptance_length = 1 + accepted / steps; the KV-copy check equal on both nodes. */
TEST(fal_forced_acceptance_on_the_drafted_pipeline_is_drawn_on_the_leader_at_the_golden_length) {
    REQUIRE(worldds().ok);
    const std::string table = "1:1.81,2:2.43,3:2.90";
    const double gold[4] = { 0, 1.81, 2.43, 2.90 };
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    const std::vector<std::string> fenv = { "RADIANCE_DRAFT_FORCE_AL=" + table, "RADIANCE_SPEC_DECODE_METRICS=1" };
    struct Arm { int lanes; int bg; const char* cut; bool lead_only; bool kvc; };
    for (const Arm a : { Arm{ 0, -1, "", false, false }, Arm{ 2, -1, "1,3", false, false }, Arm{ 4, 2, "1,3", true, true } }) {
        std::vector<std::string> env = kSplitEnv, extra = spec;
        Serving sv;
        sv.model = worldds().llama_rad;
        if (a.lanes > 0) {
            env.push_back("RADIANCE_PP_ISSUE_AHEAD=1");
            sv.lenv_more.push_back("RADIANCE_PP_POST_AHEAD=1");
            extra = cat(extra, lane_shape(a.lanes));
        } else {
            extra = cat(extra, { "--max-num-seqs", "6" });
        }
        if (a.bg >= 0) {
            env.push_back(std::string("RADIANCE_PP_BG_LANE=") + std::to_string(a.bg));
            env.push_back("RADIANCE_PP_READY_FIRST=1");
        }
        if (a.kvc) {
            env.push_back("RADIANCE_LLAMA_PP_KVCOPY=1");
            env.push_back("RADIANCE_PP_KV_CHECK=4");
        }
        if (a.lead_only) {
            for (const std::string& e : fenv) sv.lenv_more.push_back(e);
            env.push_back("RADIANCE_PP_ALLOW_DIFF=env RADIANCE_DRAFT_FORCE_AL,env RADIANCE_SPEC_DECODE_METRICS");
        } else {
            for (const std::string& e : fenv) env.push_back(e);
        }
        REQUIRE(sv.start(a.cut, extra, env));
        /* the per-request record on the OpenAI body */
        json rec;
        {
            const json b = { { "prompt", prompt_ids(40, 70) }, { "max_tokens", 96 }, { "temperature", 0.0 }, { "ignore_eos", true } };
            Call c;
            std::string out;
            if (c.send(sv.port, "/v1/completions", b.dump()) && c.read(&out) == 200) {
                const json j = json::parse(out, nullptr, false);
                if (j.is_object()) rec = j.value("metrics", json::object()).value("speculative_decoding", json::object());
            }
        }
        std::vector<std::future<Drafted>> f;
        for (uint64_t s : { 41, 42, 43, 44, 45, 46, 47, 48 })
            f.push_back(std::async(std::launch::async, [&sv, s] { return complete_drafted(sv.port, prompt_ids(s, 50 + 7 * s), 320); }));
        int short_replies = 0;
        for (auto& x : f) short_replies += x.get().tok.size() != 320;
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(90), 0);
        if (a.lanes > 0) CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = a.lanes > 0 ? sv.fol.output() : std::string();
        CHECK_EQ(short_replies, 0);
        CHECK(llog.find("RADIANCE_DRAFT_FORCE_AL=" + table + ": MEASUREMENT ONLY") != std::string::npos);
        CHECK(llog.find("the card accepted") == std::string::npos);
        if (a.lanes > 0 && !a.lead_only)
            CHECK(flog.find("RADIANCE_DRAFT_FORCE_AL=" + table + ": the leader's setting -- this follower runs no acceptance") !=
                  std::string::npos);
        if (a.lead_only) CHECK(flog.find("RADIANCE_DRAFT_FORCE_AL") == std::string::npos);
        const size_t at = llog.find("RADIANCE_DRAFT_FORCE_AL (measurement only) at the stop");
        CHECK(at != std::string::npos);
        const std::string line = at == std::string::npos ? std::string() : llog.substr(at, llog.find('\n', at) - at);
        fprintf(stderr, "    %s%s W(%s): %s\n", a.lanes ? "pair, lanes " : "one process", a.lanes ? std::to_string(a.lanes).c_str() : "",
                a.cut, line.c_str());
        CHECK(line.find(", 0 cut below their draw by a stop token") != std::string::npos);
        long long n_all = 0;
        for (int d = 1; d <= 3; ++d) {
            const std::string key = "depth " + std::to_string(d) + ": ";
            const size_t p = line.find(key);
            if (p == std::string::npos) continue;
            long long n = 0;
            double al = 0, want = 0;
            CHECK_EQ(std::sscanf(line.c_str() + p + key.size(), "%lld verifies, AL %lf (target %lf)", &n, &al, &want), 3);
            n_all += n;
            CHECK(std::fabs(want - gold[d]) < 1e-6);
            if (n < 200) continue;
            const double fr = gold[d] - 1.0 - std::floor(gold[d] - 1.0);
            const double tol = 4.0 * std::sqrt(fr * (1.0 - fr) / (double)n) + 0.002;
            if (std::fabs(al - gold[d]) > tol) fprintf(stderr, "      depth %d: AL %.4f vs %.2f, bound %.4f\n", d, al, gold[d], tol);
            CHECK(std::fabs(al - gold[d]) <= tol);
        }
        CHECK(n_all >= 600);
        {
            const int64_t steps = rec.value("num_spec_steps", (int64_t)-1), acc = rec.value("num_accepted_draft_tokens", (int64_t)-1);
            fprintf(stderr, "      record: %s\n", rec.dump().c_str());
            CHECK(steps > 10);
            CHECK(acc > 0);
            CHECK(std::fabs(rec.value("mean_acceptance_length", 0.0) - (1.0 + (double)acc / (double)std::max<int64_t>(steps, 1))) <
                  1e-9);
        }
        if (a.kvc) {
            long long kv_ok = 0;
            for (size_t q = 0; (q = flog.find("on both nodes (", q)) != std::string::npos; ++q) ++kv_ok;
            fprintf(stderr, "      KV checks equal on both nodes: %lld\n", kv_ok);
            CHECK(kv_ok >= 4);
            CHECK(flog.find("NOT the owner's bytes") == std::string::npos);
        }
        if (line.empty() || short_replies) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 20).c_str());
    }
}

/* tp8 loop D80c's load: two long drafted requests, then four newcomers 150 ms apart while they decode -- at BEST's shape each
 * newcomer lands on a decode lane that holds a decoding request, its prompt lent whole to a BG lane (M8), i.e. AWAY. */
std::vector<Drafted> away_set(int port) {
    std::vector<std::future<Drafted>> f;
    for (uint64_t s : { 31, 32 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete_drafted(port, prompt_ids(s, 50 + 7 * s), 72); }));
    for (uint64_t s : { 33, 34, 35, 36 }) {
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        f.push_back(std::async(std::launch::async, [port, s] { return complete_drafted(port, prompt_ids(s, 90 + 5 * s), 20); }));
    }
    std::vector<Drafted> out;
    for (auto& x : f) out.push_back(x.get());
    return out;
}

/* tp8 loop D80c (RADIANCE_PP_POST_AHEAD=2, the leader): D80's post-commit issue-ahead also on a lane whose other running requests
 * are all AWAY -- a newcomer lent whole to a BG lane with its first token's piece (Scheduler::step_next_post) -- so the lane's
 * decoding sequences' next step is planned after the commit and the newcomer joins at the step after. Every request's tokens are
 * one process's at BEST's shape (4 lanes BG 2, READY_FIRST, W(1,3)), with the KV-copy check every 4 trunk steps and D51's tail
 * band (pp_tband 5, START DC8S's t5: the start D51 + D80 is next), and at 3 lanes BG 1 W(0,3); at 2 the run counts steps planned
 * beside an away newcomer (> 0: the case ran), at 1 the same load counts them declined as 'a newcomer away' (> 0) and plans none
 * so; a value other than 0 / 1 / 2 is refused by name. A run where no newcomer happened to be away at a commit is retried (up to 3
 * runs; timing on the host decides where the newcomers land). */
TEST(d80c_post_ahead_beside_an_away_newcomer_keeps_one_process_tokens) {
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    std::vector<Drafted> ref;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", cat(spec, { "--max-num-seqs", "6" })));
        ref = away_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    REQUIRE_EQ(ref.size(), (size_t)6);
    struct Arm { int lanes; int bg; const char* cut; const char* val; bool kvc = false; int tband = 0; };
    for (const Arm a : { Arm{ 4, 2, "1,3", "2" }, Arm{ 4, 2, "1,3", "1" }, Arm{ 4, 2, "1,3", "2", true, 5 }, Arm{ 3, 1, "0,3", "2" },
                         Arm{ 4, 2, "1,3", "3" } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_ISSUE_AHEAD=1");
        env.push_back(std::string("RADIANCE_PP_BG_LANE=") + std::to_string(a.bg));
        env.push_back("RADIANCE_PP_READY_FIRST=1");
        if (a.tband) {
            env.push_back("RADIANCE_LLAMA_PP_TBAND=1");
            env.push_back("RADIANCE_LLAMA_PP_TBAND_COPY=1");
            env.push_back("RADIANCE_PP_TAIL_BAND=" + std::to_string(a.tband));
            env.push_back("RADIANCE_PP_NODE_IDLE=1");
            env.push_back("RADIANCE_PP_LOAD_REPORT_MS=25");
        }
        if (a.kvc) {
            env.push_back("RADIANCE_LLAMA_PP_KVCOPY=1");
            env.push_back("RADIANCE_PP_KV_CHECK=4");
        }
        const bool bad = !std::strcmp(a.val, "3");
        for (int attempt = 0; attempt < (bad ? 1 : 3); ++attempt) {
            Serving pp;
            pp.model = worldds().llama_rad;
            pp.lenv_more.push_back(std::string("RADIANCE_PP_POST_AHEAD=") + a.val);
            const bool up = pp.start(a.cut, cat(spec, lane_shape(a.lanes)), env);
            if (bad) {   /* refused by name: the leader's loop stops at its start */
                if (up) {
                    (void)away_set(pp.port);
                    kill(pp.lead.child.pid, SIGTERM);
                }
                (void)pp.lead.finish(60);
                (void)pp.fol.finish(30);
                const std::string llog = pp.lead.output();
                const bool named = llog.find("RADIANCE_PP_POST_AHEAD=3: only 1 (tp8 loop D80), 2 (+ D80c) or 0") != std::string::npos;
                if (!named) fprintf(stderr, "    POST_AHEAD=3:\n%s\n", tail(llog, 20).c_str());
                CHECK(named);
                break;
            }
            REQUIRE(up);
            const std::vector<Drafted> got = away_set(pp.port);
            kill(pp.lead.child.pid, SIGTERM);
            CHECK_EQ(pp.lead.finish(60), 0);
            CHECK_EQ(pp.fol.finish(30), 0);
            const std::string llog = pp.lead.output(), flog = pp.fol.output();
            REQUIRE_EQ(ref.size(), got.size());
            int differ = 0;
            long long accepted = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                CHECK(!got[i].tok.empty());
                if (ref[i].tok != got[i].tok) ++differ;
                accepted += got[i].accepted;
            }
            long long n_post = -1;
            const char* key = " lane steps' heads issued in their lane's drafter wait after the commit";
            if (const size_t at = llog.rfind(key); at != std::string::npos)
                if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos) n_post = std::atoll(llog.c_str() + b + 19);
            const char* k2 = "step_next_post declined by why (tp8 loop D80c) over the run -- ";
            long long w[9] = { -1, -1, -1, -1, -1, -1, -1, -1, -1 };
            int got_w = 0;
            if (const size_t at = llog.rfind(k2); at != std::string::npos)
                got_w = std::sscanf(llog.c_str() + at + std::strlen(k2),
                                    "just committed state %lld, a request waiting / a held prompt %lld, a newcomer away on another lane "
                                    "%lld (planned beside one at RADIANCE_PP_POST_AHEAD=2: %lld), another request outside the step %lld, "
                                    "a hybrid lookup %lld, a row not decoding / lent / ended %lld, a PRD replay %lld, KV / context / build "
                                    "%lld", &w[0], &w[1], &w[2], &w[3], &w[4], &w[5], &w[6], &w[7], &w[8]);
            long long kv_ok = 0;
            for (size_t at = 0; (at = flog.find("on both nodes (", at)) != std::string::npos; ++at) ++kv_ok;
            fprintf(stderr, "    D80c POST_AHEAD=%s, %d lanes BG %d W(%s)%s%s (run %d): %d of %zu prompts differ; %lld accepted; heads issued in "
                            "the drafter wait %lld; declined: state %lld, waiting %lld, AWAY %lld (planned beside one %lld), other %lld, "
                            "entry %lld, replay %lld, KV %lld; KV checks equal %lld\n", a.val, a.lanes, a.bg, a.cut,
                    a.kvc ? " + KV check 4" : "", a.tband ? " + tail band 5" : "", attempt + 1, differ, ref.size(), accepted, n_post,
                    w[0], w[1], w[2], w[3], w[4], w[6], w[7], w[8], kv_ok);
            if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 20).c_str());
            CHECK_EQ(differ, 0);
            CHECK(accepted > 0);
            CHECK_EQ(got_w, 9);
            if (got_w != 9) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
            CHECK(n_post > 0);
            const bool two = !std::strcmp(a.val, "2");
            CHECK_EQ(two, llog.find("RADIANCE_PP_POST_AHEAD=2 -- D80 (below) and also beside a newcomer AWAY") != std::string::npos);
            if (!two) CHECK_EQ(w[3], 0LL);   /* POST_AHEAD=1 plans none beside an away newcomer */
            if (a.kvc) {
                CHECK(kv_ok >= 4);
                CHECK(flog.find("NOT the owner's bytes") == std::string::npos);
            }
            /* the case ran: at 2 steps planned beside an away newcomer, at 1 declines counted as 'a newcomer away' */
            const bool ran = two ? w[3] > 0 : w[2] > 0;
            if (ran || attempt == 2) {
                CHECK(ran);
                break;
            }
            fprintf(stderr, "      (no newcomer away at a commit in this run: again)\n");
        }
    }
}

/* tp8 loop D68 (RADIANCE_PP_NODE_IDLE_PARTS=1 beside NODE_IDLE, either node; log only): the DSpark-drafted pipeline with the parts'
 * card time kept by kind, phase and sequences -- the leader's heads and its tails with their sampler + drafter, the follower's
 * passes -- serves one process's tokens at 2 lanes W(1,3), 3 lanes W(0,3) and BEST's shape (4 lanes BG 2, READY_FIRST, the stretch
 * split); each node prints its line (window lines a second apart and the run's), the run's keys hold parts with p25 <= p50 <= p75;
 * unset, 0, a bad value or no NODE_IDLE: no such line (a bad value said). */
TEST(d68_parts_by_kind_line_on_the_drafted_pipeline_keeps_one_process_tokens) {
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    std::vector<Drafted> ref;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", cat(spec, { "--max-num-seqs", "6" })));
        ref = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; int bg; const char* cut; const char* idle; const char* parts; };
    std::vector<long long> d8_by_arm;   /* the D8 line's parts over the run, arm by arm (D68b: the same with the setting on) */
    for (const Arm a : { Arm{ 2, -1, "1,3", "1", "1" }, Arm{ 3, -1, "0,3", "2", "1" }, Arm{ 4, 2, "1,3", "2", "1" },
                         Arm{ 2, -1, "1,3", "2", nullptr }, Arm{ 2, -1, "1,3", "2", "0" }, Arm{ 2, -1, "1,3", "2", "2" },
                         Arm{ 2, -1, "1,3", nullptr, "1" } }) {
        std::vector<std::string> env = kSplitEnv;
        if (a.idle) {
            env.push_back(std::string("RADIANCE_PP_NODE_IDLE=") + a.idle);
            env.push_back("RADIANCE_PP_NODE_IDLE_S=1");
        }
        if (a.parts) env.push_back(std::string("RADIANCE_PP_NODE_IDLE_PARTS=") + a.parts);
        if (a.bg >= 0) {
            env.push_back(std::string("RADIANCE_PP_BG_LANE=") + std::to_string(a.bg));
            env.push_back("RADIANCE_PP_READY_FIRST=1");
        }
        Serving pp;
        pp.model = worldds().llama_rad;
        REQUIRE(pp.start(a.cut, cat(spec, lane_shape(a.lanes)), env));
        const std::vector<Drafted> got = drafted_set(pp.port);
        std::this_thread::sleep_for(std::chrono::milliseconds(1200));   /* one window line past the last request */
        (void)drafted_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        long long accepted = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (ref[i].tok != got[i].tok) ++differ;
            accepted += got[i].accepted;
        }
        const char* key = "node parts by kind and sequences (RADIANCE_PP_NODE_IDLE_PARTS=1, tp8 loop D68)";
        auto count = [&](const std::string& lg, const char* k) {
            long long n = 0;
            for (size_t at = lg.find(k); at != std::string::npos; at = lg.find(k, at + 1)) ++n;
            return n;
        };
        /* the run's line (the clean stretch: every arm has decode parts there): its keys' p50 / p25 / p75 and counts */
        auto run_keys = [&](const std::string& lg, const char* kind, long long* parts, int* bad) {
            *parts = 0;
            *bad = 0;
            const std::string rk = std::string(key) + ": rank 0's card over the run, without a BG step in flight";
            const size_t at = lg.rfind(rk);
            if (at == std::string::npos) return 0;
            const size_t nl = lg.find('\n', at);
            const std::string ln = lg.substr(at, nl == std::string::npos ? std::string::npos : nl - at);
            int keys = 0;
            for (size_t k = ln.find(std::string(kind) + " "); k != std::string::npos; k = ln.find(std::string(kind) + " ", k + 1)) {
                const size_t pk = ln.find(": p50 ", k);
                if (pk == std::string::npos) break;
                double p50 = -1, p25 = -1, p75 = -1, rows = -1;
                long long n = -1;
                if (std::sscanf(ln.c_str() + pk, ": p50 %lf ms (p25 %lf, p75 %lf; %lld parts, %lf rows)", &p50, &p25, &p75, &n, &rows) != 5) {
                    ++*bad;
                    continue;
                }
                ++keys;
                *parts += n;
                if (!(p25 >= 0 && p25 <= p50 && p50 <= p75 && n >= 3 && rows > 0)) ++*bad;
            }
            return keys;
        };
        long long hp = 0, tp = 0, fp = 0, dp = 0;
        int hb = 0, tb = 0, fb = 0, db = 0;
        const int hk = run_keys(llog, "head D", &hp, &hb);
        const int tk = run_keys(llog, "tail (+ logits, sampler) D", &tp, &tb);
        const int dk = run_keys(llog, "drafter + step end D", &dp, &db);
        const int fk = run_keys(flog, "pass D", &fp, &fb);
        /* the D8 line's parts over the run: the drafter's own part is a continuation there (the same count as without the setting) */
        long long d8parts = -1;
        if (const size_t at = llog.rfind("node idle (RADIANCE_PP_NODE_IDLE="); at != std::string::npos)
            if (const size_t q = llog.find(" %, ", llog.find("in parts ", at)); q != std::string::npos) d8parts = std::atoll(llog.c_str() + q + 4);
        d8_by_arm.push_back(d8parts);
        const long long lw = count(llog, key), fw = count(flog, key);
        fprintf(stderr, "    D68 %d lanes%s W(%s) NODE_IDLE=%s PARTS=%s: %d of %zu prompts differ (%lld accepted); lines leader %lld / follower "
                        "%lld; the run's clean keys: leader head D %d (%lld parts), tail D %d (%lld parts), drafter D %d (%lld parts), follower "
                        "pass D %d (%lld parts); malformed %d; the D8 line's parts over the run %lld\n",
                a.lanes, a.bg >= 0 ? " BG 2" : "", a.cut, a.idle ? a.idle : "unset", a.parts ? a.parts : "unset", differ, ref.size(), accepted,
                lw, fw, hk, hp, tk, tp, dk, dp, fk, fp, hb + tb + fb + db, d8parts);
        CHECK_EQ(differ, 0);
        CHECK(accepted > 0);
        if (a.idle && a.parts && !std::strcmp(a.parts, "1")) {
            CHECK(lw >= 2);   /* window lines + the run's */
            CHECK(fw >= 2);
            CHECK(hk > 0);
            CHECK(tk > 0);
            CHECK(dk > 0);
            CHECK(fk > 0);
            CHECK(dp > 0 && dp <= tp + 4);   /* a drafter part a tail (the run's clean keys) */
            CHECK_EQ(hb + tb + fb + db, 0);
            CHECK(llog.find("RADIANCE_PP_NODE_IDLE_PARTS=1 -- + the parts' card time by kind") != std::string::npos);
            if (a.lanes == 4)   /* the lines as a start prints them */
                for (const std::string* lg : { &llog, &flog })
                    if (const size_t at = lg->rfind(key); at != std::string::npos) {
                        const size_t b0 = lg->rfind('\n', at), e0 = lg->find('\n', at);
                        fprintf(stderr, "      %s\n", lg->substr(b0 == std::string::npos ? 0 : b0 + 1, e0 == std::string::npos ? std::string::npos : e0 - b0 - 1).c_str());
                    }
            if (lw < 2 || fw < 2 || hk == 0 || tk == 0 || fk == 0)
                fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 12).c_str(), tail(flog, 12).c_str());
        } else {
            CHECK_EQ(lw, 0LL);
            CHECK_EQ(fw, 0LL);
            if (a.parts && !std::strcmp(a.parts, "2") && a.idle)
                CHECK(llog.find("RADIANCE_PP_NODE_IDLE_PARTS=2 is not 1 or 0") != std::string::npos);
        }
        if (a.idle) CHECK(llog.find("node idle (RADIANCE_PP_NODE_IDLE=") != std::string::npos);   /* the D8 lines as before */
    }
    /* D68b: the drafter's part is a continuation in the D8 count -- arm 0 (2 lanes, PARTS 1) counts what arm 3 (2 lanes, unset) does
     * on the same load, within the run-to-run spread (an end + begin split would add one part a tail: ~+45 %) */
    REQUIRE(d8_by_arm.size() >= 4);
    fprintf(stderr, "    D68 the D8 line's parts: 2 lanes PARTS 1 %lld vs unset %lld\n", d8_by_arm[0], d8_by_arm[3]);
    CHECK(d8_by_arm[0] > 0 && d8_by_arm[3] > 0);
    CHECK(std::llabs(d8_by_arm[0] - d8_by_arm[3]) * 10 <= d8_by_arm[3]);
}
/* tp8 loop D69: DRAFTED REQUESTS THAT RUN INTO THE CONTEXT LIMIT, through the pipeline. A long Claude Code session can reach
 * --max-model-len; with a DSpark drafter the verify rows of a step near the limit must stop at it on both nodes (the follower
 * computes the rows the leader planned). At --max-model-len 256 with the drafted fixture: a repetitive 144-token prompt (the
 * drafter follows it) asking 200, then at once prompts of 200 / 230 / 250 / 255 tokens asking 100, one of 256 (no room for a
 * token) and one of 300 (over the limit); each reply's status and tokens are one process's (the near-limit ones end at the
 * limit: 256 - prompt tokens), at 2 lanes W(1,3), 3 lanes W(0,3) and BEST's shape (4 lanes BG 2, READY_FIRST, FOL_ORDER 2)
 * with the DC8L65 levers (TAIL_BAND 5 + the copy, LSP 393217, BG_SPLIT 2, HOST_SPIN, HOST_SLACK) and the llama KV copy
 * checked; both nodes exit 0. */
struct Lim { int status = -1; std::vector<int32_t> tok; long long accepted = 0; };
Lim complete_lim(int port, const std::vector<int32_t>& prompt, int n) {
    const json b = { { "prompt", prompt }, { "n_predict", n }, { "temperature", 0.0 }, { "ignore_eos", true },
                     { "return_tokens", true } };
    Call c;
    std::string out;
    Lim r;
    r.status = c.send(port, "/completion", b.dump()) ? c.read(&out) : -1;
    const json j = json::parse(out, nullptr, false);
    if (j.is_object() && j.contains("tokens")) r.tok = j["tokens"].get<std::vector<int32_t>>();
    if (j.is_object()) r.accepted = j.value(json::json_pointer("/timings/draft_n_accepted"), (long long)0);
    return r;
}
std::vector<Lim> lim_set(int port) {
    std::vector<Lim> out;
    std::vector<int32_t> rep;
    for (int k = 0; k < 6; ++k) for (int32_t t : prompt_ids(21, 24)) rep.push_back(t);
    out.push_back(complete_lim(port, rep, 200));
    std::vector<std::future<Lim>> f;
    for (size_t n : { 200, 230, 250, 255, 256, 300 })
        f.push_back(std::async(std::launch::async, [port, n] { return complete_lim(port, prompt_ids(300 + n, n), 100); }));
    for (auto& x : f) out.push_back(x.get());
    return out;
}
TEST(d69_drafted_requests_that_reach_the_context_limit_serve_one_process_replies) {
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3", "--max-model-len", "256" };
    std::vector<Lim> ref;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", cat(spec, { "--max-num-seqs", "6" })));
        ref = lim_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    REQUIRE_EQ(ref.size(), (size_t)7);
    fprintf(stderr, "    D69 one process: statuses / tokens");
    for (const Lim& r : ref) fprintf(stderr, " %d/%zu", r.status, r.tok.size());
    fprintf(stderr, " (%lld accepted on the repetitive one)\n", ref[0].accepted);
    CHECK_EQ(ref[0].status, 200);
    CHECK_EQ(ref[0].tok.size(), (size_t)(256 - 144));   /* the context limit, not n_predict */
    CHECK(ref[0].accepted > 0);
    for (size_t i = 1; i <= 4; ++i) CHECK_EQ(ref[i].status, 200);
    const std::vector<std::string> dc8 = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_SEG_AHEAD=0",
                                           "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_LLAMA_PP_TBAND=1", "RADIANCE_PP_TAIL_BAND=5",
                                           "RADIANCE_LLAMA_PP_TBAND_COPY=1", "RADIANCE_PP_NODE_IDLE=2", "RADIANCE_PP_NODE_IDLE_PARTS=1",
                                           "RADIANCE_PP_LOAD_REPORT_MS=5", "RADIANCE_PP_LEAD_SEG=1", "RADIANCE_PP_LEAD_SEG_FORM=393217",
                                           "RADIANCE_PP_LEAD_SEG_RINGS=2", "RADIANCE_PP_BG_SPLIT=2", "RADIANCE_HOST_SPIN=1812", "RADIANCE_HOST_SLACK=1",
                                           "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" };
    struct Arm { const char* name; int lanes; const char* cut; bool dc8; };
    for (const Arm a : { Arm{ "2 lanes", 2, "1,3", false }, Arm{ "3 lanes", 3, "0,3", false }, Arm{ "BEST's shape + DC8L65 levers", 4, "1,3", true } }) {
        std::vector<std::string> env = kSplitEnv;
        if (a.dc8) env = cat(env, dc8);
        Serving pp;
        pp.model = worldds().llama_rad;
        REQUIRE(pp.start(a.cut, cat(spec, lane_shape(a.lanes)), env));
        const std::vector<Lim> got = lim_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(got.size(), ref.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            if (got[i].status != ref[i].status || got[i].tok != ref[i].tok) {
                ++differ;
                fprintf(stderr, "    request %zu: status %d, %zu tokens vs one process's %d, %zu\n", i, got[i].status, got[i].tok.size(),
                        ref[i].status, ref[i].tok.size());
            }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        size_t elines = 0;
        for (const std::string* lg : { &llog, &flog })
            for (size_t at = 0; (at = lg->find("\nE ", at)) != std::string::npos; ++at) ++elines;
        fprintf(stderr, "    D69 %-30s %d lanes W(%s): %d of %zu replies differ from one process (status or tokens); %lld accepted on the "
                        "repetitive one; KV-copy checks %lld, %lld differ; %zu E lines\n",
                a.name, a.lanes, a.cut, differ, ref.size(), got[0].accepted, checks, kdiff, elines);
        CHECK_EQ(differ, 0);
        CHECK(got[0].accepted > 0);
        if (a.dc8) {
            CHECK(checks > 0);
            CHECK_EQ(kdiff, 0LL);
        }
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 20).c_str(), tail(flog, 20).c_str());
    }
}
/* tp8 loop D61 (fn4 host_spin, both nodes; timing only): the DSpark-drafted pipeline with every critical-path wait spinning before it
 * blocks -- the rank barrier, the leader's drafter-end wait, the follower's frame receive, the loops' naps -- serves one process's
 * tokens at 1 lane and 2 lanes at the wrap-around cut W(1,3), 3 lanes W(0,3) and BEST's shape (4 lanes, BG 2, READY_FIRST) from the
 * start env, and in process at 2
 * lanes (POST 20 -> 0, both nodes apply it); the leader's spin counts name the sites that waited; a bad env value is said and means
 * 0. The D60 line beside it gives the host's means with and without the spin (the host backend: kernels run at issue). */
TEST(d61_host_spin_on_the_drafted_pipeline_keeps_one_process_tokens) {
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    std::vector<Drafted> ref;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", cat(spec, { "--max-num-seqs", "6" })));
        ref = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    auto post = [](int port, int v, int want) {
        std::string out;
        Call c;
        const int st = c.send(port, "/admin/fn4", json{ { "host_spin", v } }.dump()) ? c.read(&out) : -1;
        CHECK_EQ(st, want);
        if (want == 400) CHECK(out.find("host_spin takes N + 256 x M") != std::string::npos);
        if (st != want) fprintf(stderr, "    POST host_spin %d: %d %s\n", v, st, out.c_str());
    };
    /* a site's waits over the run: the lines that partition it -- each change's 'before that change' line and the engine's end
     * line ('since the last change of host_spin'); the periodic lines are running totals since the last change, not summed */
    auto count = [](const std::string& log, const char* site, bool caught) {
        long long sum = 0;
        const std::string key = std::string(site) + " ";
        for (size_t at = log.find("'s waits: "); at != std::string::npos; at = log.find("'s waits: ", at + 1)) {
            const size_t b0 = log.rfind('\n', at), e0 = log.find('\n', at);
            const std::string line = log.substr(b0 == std::string::npos ? 0 : b0 + 1,
                                                e0 == std::string::npos ? std::string::npos : e0 - (b0 == std::string::npos ? 0 : b0 + 1));
            if (line.find("since the last change of host_spin") == std::string::npos && line.find("before that change") == std::string::npos)
                continue;
            const size_t k = line.find(key);
            if (k == std::string::npos) continue;
            long long a = 0, b = 0;
            if (std::sscanf(line.c_str() + k + key.size(), "%lld caught / %lld blocked", &a, &b) == 2) sum += caught ? a : b;
        }
        return sum;
    };
    struct Arm { int lanes; int bg; const char* cut; const char* env; bool post; };
    for (const Arm a : { Arm{ 1, -1, "1,3", "20", false }, Arm{ 2, -1, "1,3", "20", false }, Arm{ 3, -1, "0,3", "20", false }, Arm{ 4, 2, "1,3", "20", false },
                         Arm{ 2, -1, "1,3", nullptr, true }, Arm{ 2, -1, "1,3", "99999", false }, Arm{ 2, -1, "1,3", nullptr, false } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_BGRATE_LINE_S=1");
        env.push_back("RADIANCE_PP_POST_PHASES=1");
        if (a.env) env.push_back(std::string("RADIANCE_HOST_SPIN=") + a.env);
        if (a.bg >= 0) {
            env.push_back(std::string("RADIANCE_PP_BG_LANE=") + std::to_string(a.bg));
            env.push_back("RADIANCE_PP_READY_FIRST=1");
        }
        Serving pp;
        pp.model = worldds().llama_rad;
        REQUIRE(pp.start(a.cut, cat(spec, lane_shape(a.lanes)), env));
        std::vector<Drafted> got;
        if (a.post) {
            post(pp.port, 20, 200);
            got = drafted_set(pp.port);
            post(pp.port, 0, 200);
            post(pp.port, 8192, 400);   /* tp8 loop D91: 4096 .. 8191 are lever SAI's (+ 4096) */
            const std::vector<Drafted> again = drafted_set(pp.port);
            int d2 = 0;
            for (size_t i = 0; i < ref.size() && i < again.size(); ++i) d2 += ref[i].tok != again[i].tok;
            CHECK_EQ(again.size(), ref.size());
            CHECK_EQ(d2, 0);
        } else {
            got = drafted_set(pp.port);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1200));   /* one window line past the last request */
        (void)drafted_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        long long accepted = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (ref[i].tok != got[i].tok) ++differ;
            accepted += got[i].accepted;
        }
        const long long lb = count(llog, "rank barrier", true), lbb = count(llog, "rank barrier", false);
        const long long ld = count(llog, "drafter end", true), ldb = count(llog, "drafter end", false);
        const long long fb = count(flog, "rank barrier", true), fbb = count(flog, "rank barrier", false), ff = count(flog, "frame receive", true);
        const long long ffb = count(flog, "frame receive", false), naps = count(llog, "poll naps", true) + count(flog, "poll naps", true);
        const long long fs = count(flog, "socket read", true), fsb = count(flog, "socket read", false);
        double m[10] = {};
        const char* rkey = "by phase over the run (tp8 loop D60): ";
        if (const size_t at = llog.rfind(rkey); at != std::string::npos) {
            double p[10], ended = 0;
            long long n = 0, drops = 0;
            (void)std::sscanf(llog.c_str() + at + std::strlen(rkey),
                              "%lld chains (%lld not closed); p50 / mean ms -- commit %lf / %lf, the drafter's end (card) %lf / %lf (%lf %% "
                              "had ended before the wait), drafter finish %lf / %lf, bookkeeping %lf / %lf, the loop until the lane plans %lf "
                              "/ %lf, plan %lf / %lf, release + ship %lf / %lf, the ranks' issue %lf / %lf; the drafter's end -> its next "
                              "head issued %lf / %lf, collect -> head issued %lf / %lf",
                              &n, &drops, &p[0], &m[0], &p[1], &m[1], &ended, &p[2], &m[2], &p[3], &m[3], &p[4], &m[4], &p[5], &m[5],
                              &p[6], &m[6], &p[7], &m[7], &p[8], &m[8], &p[9], &m[9]);
        }
        fprintf(stderr, "    %d lanes%s W(%s) %s: %d of %zu prompts differ (%lld accepted); leader barrier %lld caught / %lld blocked, "
                        "drafter end %lld / %lld; follower barrier %lld caught, frames %lld / %lld, socket reads %lld / %lld; naps %lld; D60 mean ms drafter end "
                        "%.3f, release + ship %.3f, issue %.3f, drafter end -> head %.3f\n",
                a.lanes, a.bg >= 0 ? " BG 2" : "", a.cut, a.post ? "POST 20 -> 0" : a.env ? (std::string("RADIANCE_HOST_SPIN=") + a.env).c_str() : "unset",
                differ, ref.size(), accepted, lb, lbb, ld, ldb, fb, ff, ffb, fs, fsb, naps, m[1], m[6], m[7], m[8]);
        CHECK_EQ(differ, 0);
        CHECK(accepted > 0);
        const bool on = (a.env && !std::strcmp(a.env, "20")) || a.post;
        if (on) {
            CHECK(lb > 0);   /* the leader's rank barrier spun and caught releases / joins */
            CHECK(fb + fbb > 0);                /* the follower's spun too */
            if (a.lanes > 1) CHECK(fb > 0);     /* and caught releases (one lane: one step in flight, its waits outlast 2 ms) */
            CHECK(ff + ffb > 0);   /* the follower's frame receive took the spin */
            CHECK(fs > 0);         /* its receive thread caught frames on the socket without blocking */
            if (a.lanes > 1) CHECK(ld + ldb > 0);   /* the lane loop's drafter-end wait took the spin (the fixture drafts: so.early);
                                                      * one lane runs step_loop, which has no such wait site */
        } else {
            CHECK_EQ(lb + lbb + ld + ldb + fb + fbb + ff + ffb + fs + fsb + naps, 0);   /* host_spin 0: no wait spun */
        }
        if ((a.post || (a.env && !std::strcmp(a.env, "20"))) && (fb == 0 || lb == 0)) {
            for (const std::string* lg : { &llog, &flog })
                for (size_t at = lg->find("host_spin"); at != std::string::npos; at = lg->find("host_spin", at + 1)) {
                    const size_t b0 = lg->rfind('\n', at), e0 = lg->find('\n', at);
                    fprintf(stderr, "      %s: %s\n", lg == &llog ? "leader" : "follower",
                            lg->substr(b0 == std::string::npos ? 0 : b0 + 1, e0 - (b0 == std::string::npos ? 0 : b0 + 1)).c_str());
                    at = e0 == std::string::npos ? lg->size() : e0;
                }
        }
        if (a.post) {
            CHECK(llog.find("fn4: switches host_spin=20 applied at step ") != std::string::npos);
            CHECK(flog.find("fn4: switches host_spin=20 applied at step ") != std::string::npos);
            CHECK(llog.find("fn4: switches host_spin=0 applied at step ") != std::string::npos);
            CHECK(flog.find("fn4: switches host_spin=0 applied at step ") != std::string::npos);
            CHECK(llog.find("before that change, host_spin 20's waits: ") != std::string::npos);
        }
        if (a.env && !std::strcmp(a.env, "99999"))
            CHECK(llog.find("RADIANCE_HOST_SPIN=99999 is not 0 .. 8191") != std::string::npos);
    }
}
/* tp8 loop D63 (fn4 host_slack, both nodes; timing only): the DSpark-drafted pipeline with every covered poll sleep under a 1-us
 * timer slack -- the lane loops' naps, the link's send proxy, the ring waits (the verbs receive-completion thread needs an RDMA device:
 * cards only) -- serves one process's tokens at 1 lane and 2 lanes at the wrap-around cut W(1,3), 3 lanes W(0,3) and BEST's shape
 * (4 lanes, BG 2, READY_FIRST) from the start env, and in process at 2 lanes (POST 1 -> 0 -> 20, both nodes apply it, 1001 refused);
 * the sleep counts name the sites on both nodes; unset / a bad env value = no prctl, no count, no line. */
TEST(d63_host_slack_on_the_drafted_pipeline_keeps_one_process_tokens) {
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    std::vector<Drafted> ref;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", cat(spec, { "--max-num-seqs", "6" })));
        ref = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    auto post = [](int port, int v, int want) {
        std::string out;
        Call c;
        const int st = c.send(port, "/admin/fn4", json{ { "host_slack", v } }.dump()) ? c.read(&out) : -1;
        CHECK_EQ(st, want);
        if (want == 400) CHECK(out.find("host_slack takes 0") != std::string::npos);
        if (st != want) fprintf(stderr, "    POST host_slack %d: %d %s\n", v, st, out.c_str());
    };
    /* a site's sleeps over the run: the lines that partition it -- each change's 'before that change' line and the engine's end line
     * ('since the last change of host_slack'); the periodic lines are running totals since the last change, not summed */
    auto count = [](const std::string& log, const char* site) {
        long long sum = 0;
        const std::string key = std::string(site) + " ";
        for (size_t at = log.find("'s sleeps: "); at != std::string::npos; at = log.find("'s sleeps: ", at + 1)) {
            const size_t b0 = log.rfind('\n', at), e0 = log.find('\n', at);
            const std::string line = log.substr(b0 == std::string::npos ? 0 : b0 + 1,
                                                e0 == std::string::npos ? std::string::npos : e0 - (b0 == std::string::npos ? 0 : b0 + 1));
            if (line.find("since the last change of host_slack") == std::string::npos && line.find("before that change") == std::string::npos)
                continue;
            const size_t k = line.find(key);
            if (k == std::string::npos) continue;
            long long n = 0;
            if (std::sscanf(line.c_str() + k + key.size(), "%lld (asked", &n) == 1) sum += n;
        }
        return sum;
    };
    struct Arm { int lanes; int bg; const char* cut; const char* env; bool post; };
    for (const Arm a : { Arm{ 1, -1, "1,3", "1", false }, Arm{ 2, -1, "1,3", "1", false }, Arm{ 3, -1, "0,3", "1", false }, Arm{ 4, 2, "1,3", "1", false },
                         Arm{ 2, -1, "1,3", nullptr, true }, Arm{ 2, -1, "1,3", "abc", false }, Arm{ 2, -1, "1,3", nullptr, false } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back("RADIANCE_PP_BGRATE_LINE_S=1");
        if (a.env) env.push_back(std::string("RADIANCE_HOST_SLACK=") + a.env);
        if (a.bg >= 0) {
            env.push_back(std::string("RADIANCE_PP_BG_LANE=") + std::to_string(a.bg));
            env.push_back("RADIANCE_PP_READY_FIRST=1");
        }
        Serving pp;
        pp.model = worldds().llama_rad;
        REQUIRE(pp.start(a.cut, cat(spec, lane_shape(a.lanes)), env));
        std::vector<Drafted> got;
        int d2 = 0;
        if (a.post) {
            post(pp.port, 1, 200);
            got = drafted_set(pp.port);
            post(pp.port, 0, 200);
            const std::vector<Drafted> again = drafted_set(pp.port);
            post(pp.port, 20, 200);
            post(pp.port, 1001, 400);
            const std::vector<Drafted> third = drafted_set(pp.port);
            CHECK_EQ(again.size(), ref.size());
            CHECK_EQ(third.size(), ref.size());
            for (size_t i = 0; i < ref.size() && i < again.size() && i < third.size(); ++i)
                d2 += (ref[i].tok != again[i].tok) + (ref[i].tok != third[i].tok);
            CHECK_EQ(d2, 0);
        } else {
            got = drafted_set(pp.port);
        }
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        long long accepted = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (ref[i].tok != got[i].tok) ++differ;
            accepted += got[i].accepted;
        }
        const long long lsend = count(llog, "link send proxy"), fsend = count(flog, "link send proxy");
        const long long lring = count(llog, "ring waits"), fring = count(flog, "ring waits");
        const long long lnap = count(llog, "lane naps"), fnap = count(flog, "lane naps");
        const bool any_line = llog.find("host_slack") != std::string::npos && llog.find("'s sleeps: ") != std::string::npos;
        fprintf(stderr, "    %d lanes%s W(%s) %s: %d of %zu prompts differ (%lld accepted)%s; sleeps counted -- leader send proxy %lld, ring "
                        "waits %lld, naps %lld; follower send proxy %lld, ring waits %lld, naps %lld\n",
                a.lanes, a.bg >= 0 ? " BG 2" : "", a.cut, a.post ? "POST 1 -> 0 -> 20" : a.env ? (std::string("RADIANCE_HOST_SLACK=") + a.env).c_str() : "unset",
                differ, ref.size(), accepted, a.post ? (d2 ? ", repeats DIFFER" : ", repeats at 0 / 20 the same") : "", lsend, lring, lnap,
                fsend, fring, fnap);
        CHECK_EQ(differ, 0);
        CHECK(accepted > 0);
        const bool on = (a.env && !std::strcmp(a.env, "1")) || a.post;
        for (const std::string* lg : { &llog, &flog }) {   /* the end lines: what a covered sleep asked and slept (M, host backend) */
            const size_t at = lg->rfind("since the last change of host_slack");
            if (at == std::string::npos) continue;
            const size_t b0 = lg->rfind('\n', at);
            fprintf(stderr, "      %s: %s\n", lg == &llog ? "leader" : "follower", lg->substr(b0 == std::string::npos ? 0 : b0 + 1, at - (b0 == std::string::npos ? 0 : b0 + 1)).c_str());
        }
        if (on) {
            CHECK(lsend > 0);   /* the leader's send proxy slept between its frames' payloads, counted */
            CHECK(fsend > 0);   /* the follower's too (its X2) */
        } else {
            CHECK_EQ(lsend + fsend + lring + fring + lnap + fnap, 0);   /* never above 0: no count */
            CHECK(!any_line);
        }
        if (a.post) {
            for (const std::string* lg : { &llog, &flog }) {
                CHECK(lg->find("fn4: switches host_slack=1 applied at step ") != std::string::npos);
                CHECK(lg->find("fn4: switches host_slack=0 applied at step ") != std::string::npos);
                CHECK(lg->find("fn4: switches host_slack=20 applied at step ") != std::string::npos);
            }
            CHECK(llog.find("before that change, host_slack 1's sleeps: ") != std::string::npos);
            CHECK(flog.find("before that change, host_slack 1's sleeps: ") != std::string::npos);
        }
        if (a.env && !std::strcmp(a.env, "abc"))
            CHECK(llog.find("RADIANCE_HOST_SLACK=abc is not 0 .. 1000") != std::string::npos);
    }
}
/* ------------------------------------------------------------------ tp8 MERGE */
/* Four long decoders, then newcomers in two waves with a pause between: each wave's BG steps merge the decode lanes into lane 0
 * while they are in flight, the pause splits them back, and the newcomers decode on in whichever lane form comes next. */
std::vector<std::vector<int32_t>> merge_set(int port) {
    std::vector<std::future<std::vector<int32_t>>> f;
    for (uint64_t s : { 41, 42, 43, 44 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 12), 260); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    for (uint64_t s : { 71, 72 }) {
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 600 + 40 * (s - 71)), 40); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(700));
    for (uint64_t s : { 81, 82 }) {
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 640 + 40 * (s - 81)), 40); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
    }
    std::vector<std::vector<int32_t>> out;
    for (auto& x : f) out.push_back(x.get());
    return out;
}

/* fn4 pp_merge (tp8 MERGE; core/sched/lanes.h merge_into / split_from): bit 1 runs the decode lanes as ONE lane (lane 0) while a BG
 * lane has a step in flight and splits them back when none; bit 2 keeps them merged. Every request's tokens are one process's --
 * decoders moved into lane 0 and back in mid-generation, newcomers admitted while merged and split later -- at 4 lanes BG 2 W(1,3) /
 * W(0,2), 3 lanes BG 1, 4 lanes BG 1 (three decode lanes into one), always merged, and with the switch set by POST /admin/fn4 on a
 * pair started without it; the leader's merge line counts the merges, splits, merged steps and moved requests. */
TEST(merged_decode_lanes_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "1040", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = merge_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    /* lead_seg: RADIANCE_PP_LEAD_SEG=1 declared (W(2,3): a head boundary at 1, tail whole) -- pp_merge 5 = the merge with the BG steps'
     * leader parts in segments, 9 = the merge with them whole (bit 8), 4 = no merge and whole (BEST's form beside the declared ring) */
    /* form >= 0 (ds41-pp-merge-dev, D32 merged in): RADIANCE_PP_LEAD_SEG_FORM = pp_lead_seg's start -- 2 = decode first (the merged lane's
     * parts go between the BG step's segments); rings 2 = RADIANCE_PP_LEAD_SEG_RINGS=2 (a ring a BG lane); pp_merge 0 = D32 alone */
    struct Arm { int lanes; const char* cut; int k; int merge; bool post = false; bool lead_seg = false; int form = -1; int rings = 1; };
    for (const Arm a : { Arm{ 4, "1,3", 2, 1 }, Arm{ 4, "0,2", 2, 1 }, Arm{ 3, "1,3", 1, 1 }, Arm{ 4, "1,3", 1, 1 },
                         Arm{ 4, "1,3", 2, 2 }, Arm{ 4, "1,3", 2, 1, true }, Arm{ 4, "2,3", 2, 5, false, true },
                         Arm{ 4, "2,3", 2, 9, false, true }, Arm{ 4, "2,3", 2, 4, false, true }, Arm{ 4, "1,3", 2, 65 },
                         Arm{ 4, "1,3", 2, 64 }, Arm{ 3, "0,2", 1, 65 }, Arm{ 4, "2,3", 2, 65, false, true, 2, 2 },
                         Arm{ 4, "2,3", 2, 69, false, true, 2, 1 }, Arm{ 4, "2,3", 2, 0, false, true, 2, 2 } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        if (!a.post) env.push_back("RADIANCE_PP_MERGE=" + std::to_string(a.merge));
        if (a.lead_seg) {
            env.push_back("RADIANCE_PP_LEAD_SEG=1");
            env.push_back("RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15");
            if (a.form >= 0) env.push_back("RADIANCE_PP_LEAD_SEG_FORM=" + std::to_string(a.form));
            if (a.rings == 2) env.push_back("RADIANCE_PP_LEAD_SEG_RINGS=2");
        }
        for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        if (a.post) {
            Call c;
            std::string out;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_merge", a.merge } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, 200);
            if (st != 200) fprintf(stderr, "    POST pp_merge: %d %s\n", st, out.c_str());
        }
        const std::vector<std::vector<int32_t>> got = merge_set(pp.port);
        if (a.post) {
            Call g;
            std::string out;
            if (g.send(pp.port, "/admin/fn4", "") && g.read(&out) == 200) {
                const json j = json::parse(out, nullptr, false);
                CHECK(j.is_object() && j.contains("switches") && j["switches"].value("pp_merge", -9) == a.merge);
            }
        }
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long merges = -1, drains = -1, splits = -1, steps_m = -1, tok_m = -1, rows_m = -1, steps_s = -1, moved_in = -1,
                  moved_out = -1, bg = -1;
        double drain_ms = 0, merged_s = 0, wall_s = 0;
        int pm = -1;
        if (const size_t at = llog.rfind("two-node pipeline: merge over the run (fn4 pp_merge="); at != std::string::npos) {
            (void)std::sscanf(llog.c_str() + at, "two-node pipeline: merge over the run (fn4 pp_merge=%d, tp8 MERGE): %lld merges (%lld "
                                                 "drains, %lf ms), %lld splits, merged %lf s of %lf s; decode lane steps merged %lld (%lld "
                                                 "tokens, %lld rows) / split %lld", &pm, &merges, &drains, &drain_ms, &splits, &merged_s,
                              &wall_s, &steps_m, &tok_m, &rows_m, &steps_s);
            if (const size_t mi = llog.find("requests moved in ", at); mi != std::string::npos)
                (void)std::sscanf(llog.c_str() + mi, "requests moved in %lld / out %lld", &moved_in, &moved_out);
        }
        if (const size_t at = llog.rfind("(RADIANCE_PP_BG_LANE, tp8 dev M8): "); at != std::string::npos)
            bg = std::atoll(llog.c_str() + at + std::strlen("(RADIANCE_PP_BG_LANE, tp8 dev M8): "));
        long long lsteps = -1, lparts = -1;
        if (const size_t at = llog.rfind(" BG steps ran their leader parts in "); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "two-node pipeline: %lld BG steps ran their leader parts in %lld segments", &lsteps, &lparts);
        long long tfirst = -1;
        if (const size_t at = llog.rfind(" tails taken first while a BG "); at != std::string::npos)
            if (const size_t b = llog.rfind("pp_lead_seg ", at); b != std::string::npos) {
                int v = -1;
                (void)std::sscanf(llog.c_str() + b, "pp_lead_seg %d now (tp8 loop D32): %lld", &v, &tfirst);
            }
        if (a.lead_seg) fprintf(stderr, "    + LEAD_SEG=1%s%s: %lld BG steps' leader parts in %lld segments, %lld tails taken first\n",
                                a.form == 2 ? " form 2" : "", a.rings == 2 ? " RINGS=2" : "", lsteps, lparts, tfirst);
        fprintf(stderr, "    pp_merge %d%s, BG lanes %d, %d lanes W(%s): %d of %zu requests differ; %lld newcomers to BG lanes; %lld merges "
                        "(%lld drains, %.1f ms), %lld splits, merged %.2f of %.2f s; lane steps merged %lld (%lld tokens, %lld rows) / split "
                        "%lld; moved in %lld / out %lld\n", a.merge, a.post ? " by POST" : "", a.k, a.lanes, a.cut, differ, ref.size(), bg,
                merges, drains, drain_ms, splits, merged_s, wall_s, steps_m, tok_m, rows_m, steps_s, moved_in, moved_out);
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 30).c_str());
        if (a.merge != 0) CHECK_EQ(pm, a.merge);
        CHECK(bg > 0);
        if (a.lead_seg) {   /* 5: every BG step in segments (the merge is on); 9 / 4: none */
            CHECK(llog.find("RADIANCE_PP_LEAD_SEG=1 -- ") != std::string::npos);
            if (a.form >= 0) { CHECK(lsteps > 0); CHECK(lparts > lsteps); }   /* form 2: segments while a decode lane is busy */
            else if (a.merge == 5) { CHECK(lsteps > 0); CHECK(lparts > lsteps); }
            else CHECK(lsteps <= 0);
        }
        if (!(a.merge & 3)) {   /* 0: D32's form 2 alone (the control); no merge bit (4: segments with the merge on only; 64: decode tails first alone): the lanes never merge */
            CHECK(merges <= 0);
            continue;
        }
        CHECK(merges > 0);
        CHECK(steps_m > 0);
        if (a.merge & 1) {
            CHECK(moved_in > 0);   /* merged always (2): merged before the first request, every request is lane 0's by pick() */
            CHECK(splits > 0);
            CHECK(moved_out > 0);
            CHECK(steps_s > 0);
        } else {
            CHECK_EQ(merges, 1LL);
            CHECK_EQ(splits, 0LL);
        }
    }
}

/* fn4 pp_merge bit 16 + pp_merge_ms (tp8 MERGE form 2): while merged, a newcomer the BG lanes have no room for is HELD out of the
 * merged lane's steps (D11's hold, RADIANCE_PP_MERGE_HOLD_MS) instead of turning the one decode lane into a MIXED step, and the lanes
 * stay merged pp_merge_ms after the last BG work. burst_set's four newcomers arrive together beside four decoders (700 rows a step: a
 * BG inbox holds one): at 3 lanes BG 1 the BG lane takes one at a time, the rest are held; every request's tokens are one process's. */
/* four decoders, then six ~600-row newcomers at once: a BG inbox holds one (700 rows a step), so beside a busy BG lane the rest have
 * no room -- held under bit 16, MIXED steps of the merged lane without it */
size_t hold_burst_set_size() { return 10; }   /* hold_burst_set's requests: four decoders + six newcomers */
std::vector<std::vector<int32_t>> hold_burst_set(int port) {
    std::vector<std::future<std::vector<int32_t>>> f;
    for (uint64_t s : { 41, 42, 43, 44 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 12), 160); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    for (uint64_t s : { 91, 92, 93, 94, 95, 96 }) {
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 560 + 20 * (s - 91)), 10); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    std::vector<std::vector<int32_t>> out;
    for (auto& x : f) out.push_back(x.get());
    return out;
}

TEST(merge_holds_and_lingers_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        for (auto& v : hold_burst_set(one.port)) ref.push_back(v);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int k; int merge; int ms; };
    long long held_all = 0;
    for (const Arm a : { Arm{ 3, "1,3", 1, 17, 0 }, Arm{ 3, "1,3", 1, 1, 300 }, Arm{ 4, "1,3", 2, 17, 300 }, Arm{ 3, "0,2", 1, 17, 0 } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        env.push_back("RADIANCE_PP_MERGE=" + std::to_string(a.merge));
        if (a.ms) env.push_back("RADIANCE_PP_MERGE_MS=" + std::to_string(a.ms));
        for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=40", "RADIANCE_PP_READY_FIRST=1",
                               "RADIANCE_PP_MERGE_LINE_S=1" })   /* tp8 loop R56f: the merge line each second (the retry below reads it) */
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        std::vector<std::vector<int32_t>> got = split_set(pp.port);
        for (auto& v : hold_burst_set(pp.port)) got.push_back(v);
        /* tp8 loop R56f (PREFILL NOTE 19:06): whether a burst finds the lanes merged with no BG room depends on when its requests
         * arrive -- under load ~20-30 + swap every bit-16 arm held 0 (tokens 0 of 17 differ; alone 1 + 1). A bit-16 arm whose
         * merge line still says 0 held sends the same burst again (the prefix cache dropped first: cold newcomers as the first
         * time), up to twice; each retry's tokens are held to the reference burst's too. tp8 loop R60f (DECODE round 60): up to FIVE
         * times -- at 3e1d62d5 under load ~23 (two plugin builds beside two tracks' suites) both bit-16 arms still held 0 after two
         * retries (tokens 0 of 17 differ); a retry costs only where the first burst held nothing. */
        int retries = 0, retry_differ = 0;
        const size_t nb = hold_burst_set_size();
        for (int r = 0; (a.merge & 16) && r < 5; ++r) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1300));
            long long h = -1;
            {
                const std::string lg = pp.lead.output();
                if (const size_t at = lg.rfind("held for the BG lanes "); at != std::string::npos)
                    (void)std::sscanf(lg.c_str() + at, "held for the BG lanes %lld", &h);
            }
            if (h > 0) break;
            {
                std::string rb;
                Call rs;
                CHECK(rs.send(pp.port, "/reset_prefix_cache", "") && rs.read(&rb) == 200);
            }
            const std::vector<std::vector<int32_t>> again = hold_burst_set(pp.port);
            ++retries;
            REQUIRE_EQ(again.size(), nb);
            for (size_t i = 0; i < nb; ++i)
                if (again[i] != ref[ref.size() - nb + i]) ++retry_differ;
        }
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long merges = -1, splits = -1, held = -1, hsteps = -1, hlent = -1, hhome = -1, hold_rounds = -1, hyst_rounds = -1;
        int pm = -1, ms = -1;
        if (const size_t at = llog.rfind("two-node pipeline: merge over the run (fn4 pp_merge="); at != std::string::npos) {
            double d0 = 0, d1 = 0, d2 = 0;
            long long drains = 0;
            (void)std::sscanf(llog.c_str() + at, "two-node pipeline: merge over the run (fn4 pp_merge=%d, tp8 MERGE): %lld merges (%lld "
                                                 "drains, %lf ms), %lld splits, merged %lf s of %lf s", &pm, &merges, &drains, &d0, &splits,
                              &d1, &d2);
            if (const size_t h = llog.find("held for the BG lanes ", at); h != std::string::npos)
                (void)std::sscanf(llog.c_str() + h, "held for the BG lanes %lld newcomers over %lld steps (%lld lent later, %lld home after "
                                                    "the hold), rounds merged by a hold %lld / by pp_merge_ms=%d %lld", &held, &hsteps,
                                  &hlent, &hhome, &hold_rounds, &ms, &hyst_rounds);
        }
        if (const size_t at = llog.rfind("(RADIANCE_PP_BG_LANE, tp8 dev M8): "); at != std::string::npos)
            fprintf(stderr, "    %s\n", llog.substr(at, std::min<size_t>(300, llog.find('\n', at) - at)).c_str());
        fprintf(stderr, "    pp_merge %d, pp_merge_ms %d, BG lanes %d, %d lanes W(%s): %d of %zu requests differ; %lld merges, %lld splits; "
                        "held %lld newcomers over %lld steps (%lld lent, %lld home), rounds merged by a hold %lld / by pp_merge_ms %lld; "
                        "burst retries %d (%d of %d requests differ)\n",
                a.merge, a.ms, a.k, a.lanes, a.cut, differ, ref.size(), merges, splits, held, hsteps, hlent, hhome, hold_rounds,
                hyst_rounds, retries, retry_differ, retries * (int)nb);
        CHECK_EQ(differ, 0);
        CHECK_EQ(retry_differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 30).c_str());
        CHECK_EQ(pm, a.merge);
        CHECK_EQ(ms, a.ms);
        CHECK(merges > 0);
        if (a.merge & 16) {
            held_all += std::max(0LL, held);
            CHECK_EQ(std::max(0LL, held), std::max(0LL, hlent) + std::max(0LL, hhome));
        } else {
            CHECK(held <= 0);
        }
        if (a.ms) CHECK(hyst_rounds > 0);
    }
    fprintf(stderr, "    newcomers held for the BG lanes while merged, all bit-16 arms: %lld\n", held_all);
    CHECK(held_all > 0);
}

/* fn4 pp_merge bit 32 (tp8 MERGE form 3, the relay lane): while merged, a parked decode lane with nothing of its own takes whole
 * newcomers as a BG lane does (after the idle BG lanes in the planning order), its frames flagged so the follower runs them in
 * segments. split_set + burst_set (newcomers in a burst beside decoders): every request's tokens are one process's at 3 lanes BG 1
 * and 4 lanes BG 2, with and without the hold (bit 16); the relay lane ran BG steps in at least one arm. */
TEST(relay_lane_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "700", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = split_set(one.port);
        for (auto& v : burst_set(one.port)) ref.push_back(v);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int k; int merge; bool lead_seg = false; };
    long long relay_all = 0;
    for (const Arm a : { Arm{ 3, "1,3", 1, 33 }, Arm{ 4, "1,3", 2, 33 }, Arm{ 3, "0,2", 1, 49 }, Arm{ 4, "1,3", 1, 33 },
                         Arm{ 4, "2,3", 2, 37, true }, Arm{ 3, "2,3", 1, 101, true } }) {
        std::vector<std::string> env = kSplitEnv;
        env.push_back(a.k == 1 ? "RADIANCE_PP_BG_LANE=1" : "RADIANCE_PP_BG_LANE=2");
        env.push_back("RADIANCE_PP_MERGE=" + std::to_string(a.merge));
        if (a.lead_seg) {   /* + the BG (and relay) steps' leader parts in segments with the merge on (bit 4) */
            env.push_back("RADIANCE_PP_LEAD_SEG=1");
            env.push_back("RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15");
        }
        for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                               "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        std::vector<std::vector<int32_t>> got = split_set(pp.port);
        for (auto& v : burst_set(pp.port)) got.push_back(v);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long merges = -1, relay = -1, passes = -1, parts = -1;
        if (const size_t at = llog.rfind("two-node pipeline: merge over the run (fn4 pp_merge="); at != std::string::npos) {
            if (const size_t m = llog.find("): ", at); m != std::string::npos) merges = std::atoll(llog.c_str() + m + 3);
            if (const size_t r = llog.find("relay lane BG steps ", at); r != std::string::npos)
                relay = std::atoll(llog.c_str() + r + std::strlen("relay lane BG steps "));
        }
        if (const size_t at = flog.rfind(" passes ran in "); at != std::string::npos)
            if (const size_t b = flog.rfind("follower: ", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "follower: %lld passes ran in %lld segments", &passes, &parts);
        relay_all += std::max(0LL, relay);
        fprintf(stderr, "    pp_merge %d, BG lanes %d, %d lanes W(%s): %d of %zu requests differ; %lld merges; relay lane BG steps %lld; follower "
                        "%lld passes in %lld segments\n", a.merge, a.k, a.lanes, a.cut, differ, ref.size(), merges, relay, passes, parts);
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 30).c_str());
        CHECK(merges > 0);
        CHECK(relay >= 0);
    }
    fprintf(stderr, "    relay lane BG steps, all arms: %lld\n", relay_all);
    CHECK(relay_all > 0);
}

/* tp8 loop P41 step 4 (fn4 pp_rband / RADIANCE_PP_RBAND_EVERY on the leader, RADIANCE_LLAMA_PP_RBAND=1 on both): a lone cold prompt's
 * chunks run as REVERSE passes -- the leader's head over [0, h - 1) + layer h - 1's k / v only, the follower from h - 1 (X1 of
 * W(h - 1, t)) -- every p-th (from phase), and every other pass with prompt rows carries layer h - 1's q|k|v rows to the follower's
 * own cache of that layer: cold multi-chunk prompts at 2 and 3 lanes (whole, + follower segments) on W(2,3) / W(3,4) of the four-layer
 * llama are one process's tokens AND chunk plan; a prefix hit's sequence (its first chunk at ctx > 0) is never reversed (counted);
 * the split / burst sets (BG lane, decode beside prompts) are one process's; fn4 pp_rband 0 in process = no reverse pass; negative
 * control: the follower leaves the keys' store out (RADIANCE_PP_TEST_RBAND_SKIP=1) at p = 2 -> a reversed chunk reads keys it never
 * got -> tokens differ. */
TEST(reverse_band_passes_serve_one_process_tokens_and_plan) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "256", "--max-model-len", "4096" };
    const std::vector<int32_t> p1 = prompt_ids(4101, 1300), p2 = prompt_ids(4102, 900);
    std::vector<int32_t> p3 = p1;   /* a prefix hit: p1's rows, then its own */
    for (int32_t t : prompt_ids(4103, 300)) p3.push_back(t);
    std::vector<std::vector<int32_t>> ref, ref_s;
    std::vector<std::pair<int, int>> ref_plan;
    {
        Serving one;
        REQUIRE(one.start("", ext, { "RADIANCE_LOG_STEPS=1" }));
        ref.push_back(complete(one.port, p1, 24));
        ref_plan = chunks_of(one.lead.output());
        ref.push_back(complete(one.port, p2, 24));
        ref.push_back(complete(one.port, p3, 24));
        ref_s = split_set(one.port);
        for (auto& v : burst_set(one.port)) ref_s.push_back(v);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    /* every: fn4 pp_rband's start value; post0: POST pp_rband 0 before the cold prompts (the in-process control); sets: + split / burst */
    struct Arm { int lanes; const char* cut; int every; bool fseg = false; bool skip = false; bool post0 = false; bool sets = false; int bg = 0; };
    long long rev_all = 0, unclean_all = 0;
    int skip_differ = 0;
    for (const Arm a : { Arm{ 2, "2,3", 1 }, Arm{ 3, "2,3", 2, true }, Arm{ 2, "3,4", 2 + 16 }, Arm{ 3, "2,3", 2 + 256 },
                         Arm{ 3, "2,3", 1, true, false, false, true, 1 }, Arm{ 2, "2,3", 1, false, false, true },
                         Arm{ 2, "2,3", 2, false, true } }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_LOG_STEPS=1", "RADIANCE_LLAMA_PP_RBAND=1" });
        env.push_back("RADIANCE_PP_RBAND_EVERY=" + std::to_string(a.every));
        if (a.bg) env.push_back("RADIANCE_PP_BG_LANE=" + std::to_string(a.bg));
        if (a.fseg)
            for (const char* v : { "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15" })
                env.push_back(v);
        if (a.skip) env.push_back("RADIANCE_PP_TEST_RBAND_SKIP=1");
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        if (a.post0) {
            std::string out;
            Call c;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_rband", 0 } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, 200);
        }
        std::vector<std::vector<int32_t>> got;
        got.push_back(complete(pp.port, p1, 24));
        const std::vector<std::pair<int, int>> plan = chunks_of(pp.lead.output());
        got.push_back(complete(pp.port, p2, 24));
        got.push_back(complete(pp.port, p3, 24));
        std::vector<std::vector<int32_t>> got_s;
        if (a.sets) {
            got_s = split_set(pp.port);
            for (auto& v : burst_set(pp.port)) got_s.push_back(v);
        }
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        int differ = 0;
        REQUIRE_EQ(ref.size(), got.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        if (a.sets) {
            REQUIRE_EQ(ref_s.size(), got_s.size());
            for (size_t i = 0; i < ref_s.size(); ++i)
                if (ref_s[i] != got_s[i]) ++differ;
        }
        long long rev = -1, rows = -1, unclean = -1, keyed = -1;
        if (const size_t kk = llog.rfind(" lane steps crossed X1 in the keys form"); kk != std::string::npos)   /* step 5 */
            if (const size_t b = llog.rfind("; ", kk); b != std::string::npos) keyed = std::atoll(llog.c_str() + b + 2);
        const char* key = " lane steps ran as reverse (head band) passes, ";
        if (const size_t at = llog.rfind(key); at != std::string::npos) {
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                rev = std::atoll(llog.c_str() + b + std::strlen("two-node pipeline: "));
            rows = std::atoll(llog.c_str() + at + std::strlen(key));
            if (const size_t u = llog.find("(tp8 loop P41); ", at); u != std::string::npos)
                unclean = std::atoll(llog.c_str() + u + std::strlen("(tp8 loop P41); "));
        }
        fprintf(stderr, "    REVERSE BAND (llama stand-in), %d lanes W(%s), pp_rband %d%s%s%s%s: %d of %zu requests differ; plan %s (%zu chunks); "
                        "%lld reverse passes, %lld rows; %lld lone chunks kept W(h, t)'s (unclean sequence); %lld steps crossed the keys\n", a.lanes, a.cut, a.every,
                a.fseg ? " + follower segments" : "", a.post0 ? " + fn4 pp_rband 0 in process" : "", a.sets ? " + split / burst sets" : "",
                a.skip ? " + the keys' store LEFT OUT (negative control)" : "", differ, ref.size() + (a.sets ? ref_s.size() : 0),
                plan == ref_plan ? "= one process's" : "DIFFERENT", plan.size(), rev, rows, unclean, keyed);
        CHECK(llog.find("the plugin declared the reverse (head) band layer") != std::string::npos);
        CHECK(plan == ref_plan);
        if (a.skip) {
            skip_differ = differ;
            CHECK(rev > 0);
            continue;
        }
        if (differ) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK_EQ(differ, 0);
        if (a.post0) {
            CHECK_EQ(rev, 0LL);
            CHECK_EQ(keyed, 0LL);   /* step 5: pp_rband 0 crosses no keys */
            continue;
        }
        if ((a.every & 15) >= 2) CHECK(keyed > 0);   /* the chunks between reversed ones carried the keys */
        CHECK(rev > 0);
        CHECK(unclean > 0);   /* p3's chunks after its prefix hit */
        CHECK(flog.find("reverse passes ran this follower from layer") == std::string::npos);   /* (llama: no plugin line; the engine's) */
        rev_all += std::max(0LL, rev);
        unclean_all += std::max(0LL, unclean);
    }
    fprintf(stderr, "    reverse passes, all arms: %lld; lone chunks kept W(h, t)'s for an unclean sequence: %lld; the negative control: %d "
                    "requests differ\n", rev_all, unclean_all, skip_differ);
    CHECK(rev_all > 0);
    CHECK(skip_differ > 0);
}

/* tp8 loop P44 (fn4 sched_srf, upstream 67cf57b8): cold prompts sent together (nothing decoding) at 2 lanes W(0,2) / W(1,3) and 3
 * lanes W(0,3), sched_srf 2 (prompts one at a time over the lanes, the fewest rows left first; a longer waiting one held), 1 (per
 * lane) and 2 POSTed in process (the test side's A/B form), serve one process's greedy tokens for every prompt -- one process run
 * with the same requests at sched_srf 0 -- and the leader's end line counts the rule's plans (and, at 2, held admissions); at 0 the
 * line names nothing done. The chunk plans (each prompt its lone plan, no plan with two prompts) are sched_test's
 * srf_2_prompts_over_the_lanes_* (DeepSeek's grid, window keys checked). */
namespace {
std::vector<std::vector<int32_t>> srf_set(int port, int n_predict) {
    std::vector<std::future<std::vector<int32_t>>> f;
    for (const auto& [seed, n] : std::vector<std::pair<uint64_t, size_t>>{ { 501, 3300 }, { 502, 1900 }, { 503, 2600 }, { 504, 1900 } }) {
        f.push_back(std::async(std::launch::async, [port, seed, n, n_predict] { return complete(port, prompt_ids(seed, n), n_predict); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    std::vector<std::vector<int32_t>> out;
    for (auto& x : f) out.push_back(x.get());
    return out;
}
long long srf_field(const std::string& log, const char* tag) {
    const size_t l = log.rfind("two-node pipeline: fn4 sched_srf ");
    if (l == std::string::npos) return -1;
    const std::string ln = log.substr(l, log.find('\n', l) - l);
    const size_t at = ln.find(tag);
    if (at == std::string::npos) return -1;
    size_t b = at;
    while (b > 0 && ln[b - 1] == ' ') --b;
    while (b > 0 && std::isdigit((unsigned char)ln[b - 1])) --b;
    return std::atoll(ln.c_str() + b);
}
}  /* namespace */

TEST(srf_concurrent_cold_prompts_one_at_a_time_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "6", "--max-num-batched-tokens", "2112", "--max-model-len", "4096",
                                           "--prefill-span", "2", "--checkpoint-interval", "1024" };
    std::vector<std::vector<int32_t>> ref, ref_mix;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = srf_set(one.port, 12);
        ref_mix = split_set(one.port);   /* decoders beside newcomers: the rule turns off and on as decode rows come and go */
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    REQUIRE(ref.size() == 4);
    for (const auto& t : ref) CHECK_EQ(t.size(), (size_t)12);
    /* bg: BEST's shape -- 4 lanes, the last two BG lanes (RADIANCE_PP_BG_LANE=2) with the follower's one-layer segments and the leader's
     * decode tails first; mix: the split set (decoders + newcomers) after the cold set, in the same start */
    struct Arm { int lanes; const char* cut; int srf; bool post; bool bg = false; bool mix = false; };
    long long srf2_held = 0;   /* admissions held over the srf 2 arms (tp8 loop R50) */
    for (const Arm a : { Arm{ 2, "0,2", 0, false }, Arm{ 2, "0,2", 2, false }, Arm{ 2, "1,3", 2, false }, Arm{ 3, "0,3", 2, false },
                         Arm{ 2, "0,2", 1, false }, Arm{ 2, "0,2", 2, true }, Arm{ 4, "1,3", 2, false, true, true },
                         Arm{ 4, "0,2", 2, false, true, true }, Arm{ 3, "1,3", 1, false, false, true } }) {
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back(std::to_string(a.lanes));
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_PP_SPAN_SHORT=24576" });
        if (a.bg)
            for (const char* v : { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                                   "RADIANCE_PP_READY_FIRST=1" })
                env.push_back(v);
        if (a.srf && !a.post) env.push_back("RADIANCE_SCHED_SRF=" + std::to_string(a.srf));
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        if (a.post) {
            Call c;
            std::string out;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "sched_srf", a.srf } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, 200);
            (void)complete(pp.port, prompt_ids(9, 8), 2);   /* a step release applies it */
        }
        std::vector<std::vector<int32_t>> got = srf_set(pp.port, 12), got_mix;
        if (a.post) got = srf_set(pp.port, 12);   /* the in-process arm: a second set, the switch long applied */
        if (a.mix) got_mix = split_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output();
        int differ = 0;
        for (size_t i = 0; i < ref.size() && i < got.size(); ++i) differ += got[i] != ref[i];
        if (a.mix) {
            CHECK_EQ(got_mix.size(), ref_mix.size());
            for (size_t i = 0; i < ref_mix.size() && i < got_mix.size(); ++i) differ += got_mix[i] != ref_mix[i];
        }
        const long long plans = srf_field(llog, "lane plans under the rule"), held = srf_field(llog, "admissions held"),
                        out = srf_field(llog, "times a running prompt sat a plan out");
        fprintf(stderr, "    %d lanes%s W(%s), sched_srf %d%s%s: %d of %zu requests differ from one process; rule plans %lld, sat out %lld, "
                        "held %lld\n", a.lanes, a.bg ? " (BG 2)" : "", a.cut, a.srf, a.post ? " (POSTed)" : "", a.mix ? " + the split set" : "",
                differ, ref.size() + (a.mix ? ref_mix.size() : 0), plans, out, held);
        CHECK_EQ(got.size(), ref.size());
        CHECK_EQ(differ, 0);
        if (differ) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
        if (a.srf == 0) {
            CHECK(plans <= 0);
            continue;
        }
        CHECK(plans > 0);
        /* tp8 loop R50: whether an admission is held in ONE arm depends on when the four requests arrive (21.11. 16:4x, load
         * ~20-30 + swap: 3 lanes W(0,3) planned 5, sat out 1, held 0, tokens 0 of 4 differ; alone held 1) -- each srf 2 arm
         * must show the rule acting (a hold or a plan sat out), and the start as a whole must hold one */
        if (a.srf == 2) {
            CHECK(held > 0 || out > 0);
            srf2_held += held > 0 ? held : 0;
        }
    }
    CHECK(srf2_held > 0);
}

/* tp8 loop D53: PREEMPTION BY RECOMPUTE THROUGH THE PIPELINE. Eight requests at once whose prompts + outputs (3,600 tokens)
 * overrun a KV pool of 600-2,600 tokens, then two alone: the leader's lane schedulers preempt by recompute (the blocks go
 * back, the recompute re-prefills prompt ++ output, adopting the published prefix), and the follower's layers read and
 * write the same block ids. Every request's greedy tokens are one process's (the default 512 MiB device: a pool that
 * never preempts), at 1 / 2 / 3 lanes, a wrap-around cut with the llama KV copy checked (RADIANCE_PP_KV_CHECK=1), and
 * BEST's shape (4 lanes BG 2, FOL_ORDER 2, the follower's segments). The pool is found, not fixed: the pair's own
 * startup report at a device size (the leader caps at the follower's): the smallest size that starts with a pool >= kPreLo
 * (on the host backend a MiB is ~2,000 tokens of this llama's pool at two layers a node, so the window is wide). */
std::vector<std::vector<int32_t>> preempt_set(int port) {
    std::vector<std::vector<int32_t>> out;
    std::vector<std::future<std::vector<int32_t>>> f;
    for (uint64_t k = 0; k < 8; ++k)
        f.push_back(std::async(std::launch::async, [port, k] {
            return complete(port, prompt_ids(31 + k, 80 + 15 * k), 300 + 5 * (int)k);
        }));
    for (auto& x : f) out.push_back(x.get());
    for (uint64_t s : { 41, 42 }) out.push_back(complete(port, prompt_ids(s, 90), 40));
    return out;
}
/* The shape: eight sequences (prompts 80-185 tokens, outputs 300-335: 3,600 tokens at once, the longest 520), 64-token steps */
std::vector<std::string> preempt_shape(int lanes) {
    std::vector<std::string> a = { "--max-num-seqs", "8" };
    if (lanes > 0) a = cat(a, { "--pp-lanes", std::to_string(lanes) });
    return a;
}
/* The pool a startup report states (" a card: N tokens" -- the leader's, after the pair's cap), -1 when absent. */
long long pool_in(const std::string& log) {
    static const std::string kTag = " a card: ";
    const size_t at = log.rfind(kTag);
    return at == std::string::npos ? -1 : std::atoll(log.c_str() + at + kTag.size());
}
constexpr long long kPreLo = 600, kPreHi = 2600;

TEST(preemption_by_recompute_on_the_pipeline_serves_one_process_tokens) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", preempt_shape(0)));
        ref = preempt_set(one.port);
        const double pre = metric(get(one.port, "/metrics"), "vllm:num_preemptions_total");
        fprintf(stderr, "    one process, pool %lld tokens: %.0f preemption(s)\n", pool_in(one.lead.output()), pre);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { const char* name; const char* cut; int lanes; bool best; bool prd = false; };
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    long long pre_all = 0;
    const char* only = std::getenv("PP_E2E_PREEMPT_ARM");   /* a debugging aid: the arms whose name holds this text */
    for (const Arm a : { Arm{ "1 lane", "0,2", 1, false }, Arm{ "2 lanes", "0,2", 2, false }, Arm{ "3 lanes, wrap-around", "1,3", 3, false },
                         Arm{ "2 lanes, wrap-around", "1,3", 2, false }, Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true },
                         /* tp8 loop P57: lever PRD -- a preempted request's output replays in decode form (the leader's env) */
                         Arm{ "2 lanes, wrap-around, PRD", "1,3", 2, false, true },
                         Arm{ "BEST's shape 4 lanes BG 2, PRD", "1,3", 4, true, true } }) {
        if (only && !std::strstr(a.name, only)) continue;
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        /* tp8 loop R67: lever PRD is ON BY DEFAULT -- the recompute arms say =0 (their form before), the PRD arms =1 */
        env.push_back(a.prd ? "RADIANCE_SCHED_PREEMPT_REPLAY=1" : "RADIANCE_SCHED_PREEMPT_REPLAY=0");
        /* tp8 loop F84: BEST's shape names every preemption and its recompute's resume (RADIANCE_SCHED_PREEMPT_LOG=1, a log line only);
         * the other arms run without it (no such line) */
        if (a.best) env.push_back("RADIANCE_SCHED_PREEMPT_LOG=1");
        const std::vector<std::string> ex = preempt_shape(a.lanes);
        /* the device size: bisect [64, 512) MiB on the pair's own pool (each probe a start and a stop) */
        auto pool_at = [&](int mib) -> long long {
            Serving pr;
            if (!pr.start(a.cut, ex, cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib) }))) return -1;
            const long long p = pool_in(pr.lead.output());
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            pr.fol.finish(30);
            return p;
        };
        int lo = 64, hi = 512;
        long long plo = pool_at(lo), phi = pool_at(hi);
        if (!(plo < kPreLo && phi >= kPreLo))
            fprintf(stderr, "    %s W(%s): pools %lld / %lld tokens at %d / %d MiB do not bracket %lld\n", a.name, a.cut, plo, phi, lo,
                    hi, kPreLo);
        REQUIRE(plo < kPreLo && phi >= kPreLo);
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            const long long p = pool_at(m);
            if (p >= kPreLo) { hi = m; phi = p; } else { lo = m; plo = p; }
        }
        if (phi >= kPreHi) fprintf(stderr, "    %s W(%s): the smallest pool >= %lld is %lld tokens (%d MiB)\n", a.name, a.cut, kPreLo, phi, hi);
        REQUIRE(phi < kPreHi);
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(hi) })));
        const std::vector<std::vector<int32_t>> got = preempt_set(pp.port);
        const double pre = metric(get(pp.port, "/metrics"), "vllm:num_preemptions_total");
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0, empty = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (got[i].empty()) { ++empty; ++differ; continue; }
            if (ref[i] == got[i]) continue;
            ++differ;
            size_t j = 0;
            while (j < ref[i].size() && j < got[i].size() && ref[i][j] == got[i][j]) ++j;
            fprintf(stderr, "    request %zu: %zu tokens vs one process's %zu, the first difference at token %zu\n", i, got[i].size(),
                    ref[i].size(), j);
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const bool notowner = flog.find("NOT the owner's bytes") != std::string::npos;
        const long long failed = (long long)[&] { size_t n = 0, at = 0; while ((at = llog.find("could not be admitted", at)) != std::string::npos) { ++n; ++at; } return n; }();
        if (const char* dd = std::getenv("PP_E2E_PREEMPT_LOGS")) {
            tiny::write_text(std::string(dd) + "/" + std::to_string(a.lanes) + "-" + a.cut + "-leader.log", llog);
            tiny::write_text(std::string(dd) + "/" + std::to_string(a.lanes) + "-" + a.cut + "-follower.log", flog);
        }
        fprintf(stderr, "    PREEMPTION %-26s W(%s): pool %lld tokens (%d MiB), %.0f preemption(s); %d of %zu requests differ from one "
                        "process (%d empty = failed: %lld 'could not be admitted' lines); KV-copy checks %lld, %lld differ%s\n",
                a.name, a.cut, pool_in(llog), hi, pre, differ, ref.size(), empty, failed, checks, kdiff, notowner ? " (NOT the owner's bytes)" : "");
        /* tp8 loop F84: one line a preemption (lanes' metrics sum the same events) and the recomputes' resume lines */
        auto count_of = [&](const char* key) {
            long long n = 0;
            for (size_t at = llog.find(key); at != std::string::npos; at = llog.find(key, at + 1)) ++n;
            return n;
        };
        const long long f84p = count_of("preempted by recompute (tp8 loop F84)"), f84r = count_of("re-admitted after preemption (tp8 loop F84)");
        fprintf(stderr, "    F84 lines: %lld preempted, %lld re-admitted (log %s)\n", f84p, f84r, a.best ? "on" : "off");
        if (a.best) {
            CHECK_EQ(f84p, (long long)pre);
            CHECK(f84r >= 1);
            CHECK(llog.find("[") != std::string::npos);
        } else {
            CHECK_EQ(f84p + f84r, 0);
        }
        CHECK(pre > 0);
        CHECK_EQ(differ, 0);
        CHECK(!notowner);
        if (std::strcmp(a.cut, "0,2") != 0) CHECK(checks > 0);
        /* tp8 loop P57: with PRD every preemption that had output replays it (a kept line, then its replayed line); none without */
        {
            auto count = [&](const char* t) { size_t n = 0, at = 0; while ((at = llog.find(t, at)) != std::string::npos) { ++n; ++at; } return (long long)n; };
            const long long kept = count("its output replays in decode form"), done = count(" output tokens in decode form: "),
                            refused = count("recomputes in prefill form");
            fprintf(stderr, "      lever PRD lines: %lld kept, %lld replayed, %lld refused\n", kept, done, refused);
            if (a.prd) {
                CHECK(kept > 0);
                CHECK(done > 0 && done <= kept);
                CHECK(llog.find("RADIANCE_SCHED_PREEMPT_REPLAY=1 (tp8 loop P57") != std::string::npos);
            } else {
                CHECK_EQ(kept + done + refused, 0);
            }
            CHECK_EQ(refused, 0);
        }
        if (differ || notowner || !(pre > 0))
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        pre_all += pre > 0 ? (long long)pre : 0;
    }
    fprintf(stderr, "    preemptions, all arms: %lld\n", pre_all);
}

/* tp8 loop F84 (lq250-d53pr: 1 of 32 requests differs after preemption by recompute on the cards): the HOST REPRO. On the host backend
 * a decode row and a prefill row of one token are the same arithmetic, so the case above passes whatever the recompute re-prefills.
 * RADIANCE_LLAMA_FORM_SPLIT=1 makes a row's value depend on its KIND (a batch's prefill rows [n_tok_decode, n_tok) take their embedding
 * through an fp8 round trip, decode rows not; batch-invariant), as the cards' prefill and decode forms round one token's row apart. With
 * it: one process at a pool that never preempts = the reference; ONE PROCESS at a pool that preempts and the pair at BEST's shape at one
 * must DIFFER (the recompute re-prefills reply rows its reference wrote in decode form = F84's mechanism, pre-existing: the one-process
 * program has it); without it the same small pool is identical (the control). The preempted pair also names its preemptions
 * (RADIANCE_SCHED_PREEMPT_LOG=1). Each arm prints which requests differ and at which token. */
TEST(f84_form_split_preemption_by_recompute_rereads_prefill_rows_host_repro) {
    REQUIRE(world().ok);
    const std::vector<std::string> kFs = { "RADIANCE_LLAMA_FORM_SPLIT=1" };
    auto one_run = [&](const std::vector<std::string>& env, int mib, double* pre, long long* pool) {
        Serving one;
        std::vector<std::string> e = env;
        if (mib > 0) e.push_back("RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib));
        std::vector<std::vector<int32_t>> got;
        if (!one.start("", preempt_shape(0), e)) return got;
        got = preempt_set(one.port);
        *pre = metric(get(one.port, "/metrics"), "vllm:num_preemptions_total");
        *pool = pool_in(one.lead.output());
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
        return got;
    };
    auto cmp = [](const char* what, const std::vector<std::vector<int32_t>>& a, const std::vector<std::vector<int32_t>>& b) {
        int differ = 0;
        std::string at;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
            if (a[i] == b[i]) continue;
            ++differ;
            size_t j = 0;
            while (j < a[i].size() && j < b[i].size() && a[i][j] == b[i][j]) ++j;
            at += " r" + std::to_string(i) + "@" + std::to_string(j);
        }
        fprintf(stderr, "    %s: %d of %zu requests differ%s\n", what, differ, a.size(), at.c_str());
        return differ;
    };
    double pre = 0;
    long long pool = 0;
    const std::vector<std::vector<int32_t>> ref_f = one_run(kFs, 0, &pre, &pool);
    REQUIRE_EQ(ref_f.size(), (size_t)10);
    fprintf(stderr, "    form split, one process, pool %lld tokens: %.0f preemption(s) (the reference)\n", pool, pre);
    CHECK_EQ(pre, 0.0);
    /* the one-process device size whose pool is the smallest >= kPreLo (as the case above finds the pair's) */
    auto pool_at = [&](int mib) -> long long {
        Serving pr;
        if (!pr.start("", preempt_shape(0), cat(kFs, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib) }))) return -1;
        const long long p = pool_in(pr.lead.output());
        kill(pr.lead.child.pid, SIGTERM);
        pr.lead.finish(60);
        return p;
    };
    int lo = 16, hi = 512;
    while (hi - lo > 1) {
        const int m = (lo + hi) / 2;
        if (pool_at(m) >= kPreLo) hi = m; else lo = m;
    }
    double pre_f = 0, pre_0 = 0;
    long long pool_f = 0, pool_0 = 0;
    /* tp8 loop R67: lever PRD is ON BY DEFAULT -- F84's own form is the recompute's (=0) */
    const std::vector<std::string> kOff = { "RADIANCE_SCHED_PREEMPT_REPLAY=0" };
    const std::vector<std::vector<int32_t>> got_f = one_run(cat(kFs, kOff), hi, &pre_f, &pool_f);
    fprintf(stderr, "    form split, one process, pool %lld tokens (%d MiB): %.0f preemption(s)\n", pool_f, hi, pre_f);
    REQUIRE_EQ(got_f.size(), ref_f.size());
    const int d_f = cmp("form split, one process preempted vs its unpreempted reference", ref_f, got_f);
    /* the control: the same small pool without the split */
    std::vector<std::vector<int32_t>> ref_0;
    {
        double p0 = 0;
        long long q0 = 0;
        ref_0 = one_run({}, 0, &p0, &q0);
    }
    const std::vector<std::vector<int32_t>> got_0 = one_run(kOff, hi, &pre_0, &pool_0);
    fprintf(stderr, "    no split, one process, pool %lld tokens (%d MiB): %.0f preemption(s)\n", pool_0, hi, pre_0);
    const int d_0 = cmp("no split (control), one process preempted vs unpreempted", ref_0, got_0);
    CHECK(pre_f > 0);
    CHECK(pre_0 > 0);
    CHECK_EQ(d_0, 0);
    CHECK(d_f > 0);   /* F84 on the host: the recompute re-prefills decode-written rows */
    /* tp8 loop P57: lever PRD (RADIANCE_SCHED_PREEMPT_REPLAY=1) at the same preempting pool -- the prompt re-prefilled as its cold run,
     * the reply replayed as decode rows: every request = the unpreempted reference */
    {
        double pre_r = 0;
        long long pool_r = 0;
        const std::vector<std::vector<int32_t>> got_r = one_run(cat(kFs, { "RADIANCE_SCHED_PREEMPT_REPLAY=1" }), hi, &pre_r, &pool_r);
        fprintf(stderr, "    form split + lever PRD, one process, pool %lld tokens (%d MiB): %.0f preemption(s)\n", pool_r, hi, pre_r);
        REQUIRE_EQ(got_r.size(), ref_f.size());
        CHECK(pre_r > 0);
        CHECK_EQ(cmp("form split + lever PRD, one process preempted vs its unpreempted reference", ref_f, got_r), 0);
    }
    /* the pair at BEST's shape (W(1,3), 4 lanes BG 2) with the split, at its own preempting pool (the case above's bisect), named */
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    /* (=0: the recompute's form; the PRD arm below appends =1, applied in order) */
    const std::vector<std::string> penv = cat(cat(kSplitEnv, kBest), cat(kFs, { "RADIANCE_SCHED_PREEMPT_LOG=1", "RADIANCE_SCHED_PREEMPT_REPLAY=0" }));
    const std::vector<std::string> ex = preempt_shape(4);
    auto ppool_at = [&](int mib) -> long long {
        Serving pr;
        if (!pr.start("1,3", ex, cat(penv, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib) }))) return -1;
        const long long p = pool_in(pr.lead.output());
        kill(pr.lead.child.pid, SIGTERM);
        pr.lead.finish(60);
        pr.fol.finish(30);
        return p;
    };
    /* the split is batch-invariant: the pair at a pool that never preempts serves the one-process reference's tokens */
    {
        Serving pq;
        REQUIRE(pq.start("1,3", ex, penv));
        const std::vector<std::vector<int32_t>> got_q = preempt_set(pq.port);
        const double pre_q = metric(get(pq.port, "/metrics"), "vllm:num_preemptions_total");
        kill(pq.lead.child.pid, SIGTERM);
        CHECK_EQ(pq.lead.finish(60), 0);
        CHECK_EQ(pq.fol.finish(30), 0);
        fprintf(stderr, "    form split, the pair at BEST's shape, pool %lld tokens: %.0f preemption(s)\n", pool_in(pq.lead.output()), pre_q);
        REQUIRE_EQ(got_q.size(), ref_f.size());
        CHECK_EQ(pre_q, 0.0);
        CHECK_EQ(cmp("form split, the pair unpreempted vs one process (the split's batch invariance)", ref_f, got_q), 0);
    }
    lo = 64; hi = 512;
    while (hi - lo > 1) {
        const int m = (lo + hi) / 2;
        if (ppool_at(m) >= kPreLo) hi = m; else lo = m;
    }
    Serving pp;
    REQUIRE(pp.start("1,3", ex, cat(penv, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(hi) })));
    const std::vector<std::vector<int32_t>> got_p = preempt_set(pp.port);
    const double pre_p = metric(get(pp.port, "/metrics"), "vllm:num_preemptions_total");
    kill(pp.lead.child.pid, SIGTERM);
    CHECK_EQ(pp.lead.finish(60), 0);
    CHECK_EQ(pp.fol.finish(30), 0);
    const std::string llog = pp.lead.output();
    long long named = 0;
    for (size_t at = llog.find("preempted by recompute (tp8 loop F84)"); at != std::string::npos;
         at = llog.find("preempted by recompute (tp8 loop F84)", at + 1))
        ++named;
    fprintf(stderr, "    form split, the pair at BEST's shape, pool %lld tokens (%d MiB): %.0f preemption(s), %lld named\n", pool_in(llog), hi,
            pre_p, named);
    REQUIRE_EQ(got_p.size(), ref_f.size());
    const int d_p = cmp("form split, the pair preempted vs one process unpreempted", ref_f, got_p);
    CHECK(pre_p > 0);
    CHECK_EQ(named, (long long)pre_p);
    CHECK(d_p > 0);
    /* tp8 loop P57: lever PRD on the pair at the same pool (the leader's env; node-own) -- = the one-process reference */
    {
        Serving pr;
        REQUIRE(pr.start("1,3", ex, cat(penv, { "RADIANCE_SCHED_PREEMPT_REPLAY=1", "RADIANCE_HOST_VRAM_MIB=" + std::to_string(hi) })));
        const std::vector<std::vector<int32_t>> got_r = preempt_set(pr.port);
        const double pre_r = metric(get(pr.port, "/metrics"), "vllm:num_preemptions_total");
        kill(pr.lead.child.pid, SIGTERM);
        CHECK_EQ(pr.lead.finish(60), 0);
        CHECK_EQ(pr.fol.finish(30), 0);
        const std::string rlog = pr.lead.output();
        auto count = [&](const char* t) { long long n = 0; for (size_t at = rlog.find(t); at != std::string::npos; at = rlog.find(t, at + 1)) ++n; return n; };
        const long long kept = count("its output replays in decode form"), done = count(" output tokens in decode form: ");
        fprintf(stderr, "    form split + lever PRD, the pair at BEST's shape, pool %lld tokens (%d MiB): %.0f preemption(s), PRD lines %lld kept / "
                        "%lld replayed\n", pool_in(rlog), hi, pre_r, kept, done);
        REQUIRE_EQ(got_r.size(), ref_f.size());
        CHECK(pre_r > 0);
        CHECK(kept > 0);
        CHECK(done > 0);
        CHECK_EQ(cmp("form split + lever PRD, the pair preempted vs one process unpreempted", ref_f, got_r), 0);
    }
}

/* tp8 loop W41 (DECODE round 73): PREFILL's lever PRD (QUEUE P57, RADIANCE_SCHED_PREEMPT_REPLAY=1: a request preempted by
 * recompute prefills its prompt again as its cold run and replays its output as decode verify rows) ON F84's FORM-SPLIT BED
 * (RADIANCE_LLAMA_FORM_SPLIT=1: a row's value depends on its kind, prefill or decode, as the cards' forms round one token's row
 * apart; the case above: one process preempted 6 / 10 differ, the pair 6-7 / 10). Two families: the plain llama (no drafter:
 * a replay step verifies one known token) and the DSpark fixture at block 3 (the known tokens ride the drafter's own proposal
 * count, so a replay step verifies up to 3 + 1). Each family: one process with the split at a pool that never preempts = the
 * reference; ONE PROCESS at the smallest pool >= kPreLo WITH PRD and the pair at BEST's shape (W(1,3), 4 lanes BG 2, KV copy
 * checked, the F84 log on) at its own such pool WITH PRD must serve the reference's tokens (0 of 10), every preemption with
 * output kept for a replay, every replay finished, and the cards' verify never disagreeing with the known tokens
 * (/stats preempt_replay.steps_card_differs 0); the drafted family's replay steps verify more than one token on average (the
 * known tokens reach the verify: a card verifying its drafter's own proposals instead would disagree at a rejection). The
 * negative control at the drafted family's one-process pool without PRD must differ (the bed can fail in that form too). */
TEST(w41_prd_on_the_f84_form_split_bed_serves_the_unpreempted_tokens) {
    REQUIRE(world().ok);
    REQUIRE(worldds().ok);
    const std::vector<std::string> kFs = { "RADIANCE_LLAMA_FORM_SPLIT=1" }, kPrd = { "RADIANCE_SCHED_PREEMPT_REPLAY=1" };
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    struct Run {
        std::vector<std::vector<int32_t>> tok;
        double pre = -1;
        long long pool = -1, kept = -1, tokens = -1, steps = -1, cdiff = -1, done = -1, refused = -1, kchecks = -1, kdiff = -1, again = 0, rtok = 0, rsteps = 0;
        bool ok = false;
        std::string llog;
    };
    auto run = [&](const std::string& model, const std::string& cut, const std::vector<std::string>& ex,
                   const std::vector<std::string>& env, int mib) {
        Run r;
        Serving s;
        s.model = model;
        std::vector<std::string> e = env;
        if (mib > 0) e.push_back("RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib));
        if (!s.start(cut, ex, e)) return r;
        r.tok = preempt_set(s.port);
        r.pre = metric(get(s.port, "/metrics"), "vllm:num_preemptions_total");
        const json st = json::parse(get(s.port, "/stats"), nullptr, false);
        if (st.is_object() && st.contains("preempt_replay")) {
            const json& p = st["preempt_replay"];
            r.kept = p.value("kept", -1LL); r.tokens = p.value("tokens", -1LL); r.steps = p.value("steps", -1LL);
            r.cdiff = p.value("steps_card_differs", -1LL); r.done = p.value("done", -1LL); r.refused = p.value("refused", -1LL);
        }
        kill(s.lead.child.pid, SIGTERM);
        CHECK_EQ(s.lead.finish(60), 0);
        r.llog = s.lead.output();
        r.pool = pool_in(r.llog);
        if (!cut.empty()) {
            CHECK_EQ(s.fol.finish(30), 0);
            const std::string flog = s.fol.output();
            if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
                if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                    (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &r.kchecks, &r.kdiff);
        }
        for (size_t at = r.llog.find("again while replaying"); at != std::string::npos; at = r.llog.find("again while replaying", at + 1))
            ++r.again;
        /* each finished replay's own tokens and steps (its last, whole replay) */
        for (size_t at = r.llog.find(" replayed "); at != std::string::npos; at = r.llog.find(" replayed ", at + 1)) {
            long long n = 0, st = 0;
            if (std::sscanf(r.llog.c_str() + at, " replayed %lld output tokens in decode form: %lld steps", &n, &st) == 2) {
                r.rtok += n;
                r.rsteps += st;
            }
        }
        r.ok = r.tok.size() == 10;
        return r;
    };
    /* the smallest device size in [lo, hi) MiB whose pool is >= kPreLo (each probe a start and a stop) */
    auto smallest = [&](const std::string& model, const std::string& cut, const std::vector<std::string>& ex,
                        const std::vector<std::string>& env, int lo, int hi) {
        auto pool_at = [&](int mib) -> long long {
            Serving pr;
            pr.model = model;
            if (!pr.start(cut, ex, cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib) }))) return -1;
            const long long p = pool_in(pr.lead.output());
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            if (!cut.empty()) pr.fol.finish(30);
            return p;
        };
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            if (pool_at(m) >= kPreLo) hi = m; else lo = m;
        }
        return hi;
    };
    auto cmp = [](const char* what, const std::vector<std::vector<int32_t>>& a, const std::vector<std::vector<int32_t>>& b) {
        int differ = 0;
        std::string at;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
            if (a[i] == b[i]) continue;
            ++differ;
            size_t j = 0;
            while (j < a[i].size() && j < b[i].size() && a[i][j] == b[i][j]) ++j;
            at += " r" + std::to_string(i) + "@" + std::to_string(j);
        }
        fprintf(stderr, "      %s: %d of %zu requests differ%s\n", what, differ, a.size(), at.c_str());
        return differ;
    };
    auto prd_line = [](const char* what, const Run& r) {
        fprintf(stderr, "      %s: pool %lld tokens, %.0f preemption(s); PRD kept %lld (%lld again while replaying), tokens %lld, steps %lld, "
                        "card differs %lld, done %lld (%lld tokens in %lld steps = %.2f a replay step), refused %lld; KV-copy checks %lld, %lld differ\n",
                what, r.pool, r.pre, r.kept, r.again, r.tokens, r.steps, r.cdiff, r.done, r.rtok, r.rsteps,
                r.rsteps > 0 ? (double)r.rtok / (double)r.rsteps : 0.0, r.refused, r.kchecks, r.kdiff);
    };
    struct Fam { const char* name; bool ds; };
    for (const Fam f : { Fam{ "plain llama", false }, Fam{ "DSpark block 3", true } }) {
        const std::string model = f.ds ? worldds().llama_rad : std::string();
        const std::vector<std::string> spec = f.ds ? std::vector<std::string>{ "--num-speculative-tokens", "3" }
                                                   : std::vector<std::string>{};
        fprintf(stderr, "    %s:\n", f.name);
        const Run ref = run(model, "", cat(preempt_shape(0), spec), kFs, 0);
        REQUIRE(ref.ok);
        fprintf(stderr, "      one process, the split, pool %lld tokens: %.0f preemption(s) (the reference)\n", ref.pool, ref.pre);
        CHECK_EQ(ref.pre, 0.0);
        /* one process, preempting pool, PRD */
        const int m1 = smallest(model, "", cat(preempt_shape(0), spec), cat(kFs, kPrd), 16, 512);
        const Run one = run(model, "", cat(preempt_shape(0), spec), cat(kFs, kPrd), m1);
        REQUIRE(one.ok);
        prd_line("one process + PRD", one);
        CHECK(one.pre > 0);
        CHECK_EQ(cmp("one process preempted + PRD vs its unpreempted reference", ref.tok, one.tok), 0);
        CHECK(one.kept > 0);
        CHECK_EQ(one.done, one.kept - one.again);   /* a stash kept again while it replays finishes once */
        CHECK_EQ(one.cdiff, 0LL);
        CHECK_EQ(one.refused, 0LL);
        if (f.ds) {
            CHECK(one.rsteps > 0 && one.rtok > 2 * one.rsteps);   /* the known tokens ride the drafter's count */
            /* the negative control: the same pool without PRD (=0: on by default since tp8 loop R67) */
            const Run neg = run(model, "", cat(preempt_shape(0), spec), cat(kFs, { "RADIANCE_SCHED_PREEMPT_REPLAY=0" }), m1);
            REQUIRE(neg.ok);
            prd_line("one process, no PRD (control)", neg);
            CHECK(neg.pre > 0);
            CHECK_EQ(neg.kept, 0LL);
            CHECK(cmp("one process preempted, no PRD vs its unpreempted reference", ref.tok, neg.tok) > 0);
        }
        /* the pair at BEST's shape, its own preempting pool, PRD, KV copy checked, F84's log */
        const std::vector<std::string> penv = cat(cat(cat(kSplitEnv, kBest), cat(kFs, kPrd)),
                                                  { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1", "RADIANCE_SCHED_PREEMPT_LOG=1" });
        const std::vector<std::string> pex = cat(preempt_shape(4), spec);
        const int m2 = smallest(model, "1,3", pex, penv, 64, 512);
        const Run pair = run(model, "1,3", pex, penv, m2);
        REQUIRE(pair.ok);
        prd_line("the pair at BEST's shape + PRD", pair);
        long long named = 0;
        for (size_t at = pair.llog.find("preempted by recompute (tp8 loop F84)"); at != std::string::npos;
             at = pair.llog.find("preempted by recompute (tp8 loop F84)", at + 1))
            ++named;
        CHECK(pair.pre > 0);
        CHECK_EQ(named, (long long)pair.pre);
        CHECK_EQ(cmp("the pair preempted + PRD vs one process unpreempted", ref.tok, pair.tok), 0);
        CHECK(pair.kept > 0);
        CHECK_EQ(pair.done, pair.kept - pair.again);
        CHECK_EQ(pair.cdiff, 0LL);
        CHECK_EQ(pair.refused, 0LL);
        CHECK(pair.kchecks > 0);
        CHECK_EQ(pair.kdiff, 0LL);
        if (f.ds) CHECK(pair.rsteps > 0 && pair.rtok > 2 * pair.rsteps);
        if (f.ds) {
            /* tp8 loop D80 (DECODE round 74): the same pair, pool and load with RADIANCE_PP_POST_AHEAD=1 + ISSUE_AHEAD=1 (the KV-copy check
             * every 4 trunk steps: a check due every step leaves D80 nothing to take) -- a drafted lane's next step issued after its
             * commit must refuse a replaying row (its tokens are the stash's) and a lane whose request was preempted (it no longer
             * runs), and serve the reference's tokens with heads issued in the drafter wait */
            const std::vector<std::string> denv = cat(cat(cat(kSplitEnv, kBest), cat(kFs, kPrd)),
                                                      { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=4", "RADIANCE_SCHED_PREEMPT_LOG=1",
                                                        "RADIANCE_PP_ISSUE_AHEAD=1", "RADIANCE_PP_POST_AHEAD=1" });
            const Run d80 = run(model, "1,3", pex, denv, m2);
            REQUIRE(d80.ok);
            prd_line("the pair at BEST's shape + PRD + D80", d80);
            long long n_post = -1;
            const char* key = " lane steps' heads issued in their lane's drafter wait after the commit";
            if (const size_t at = d80.llog.rfind(key); at != std::string::npos)
                if (const size_t b = d80.llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                    n_post = std::atoll(d80.llog.c_str() + b + 19);
            fprintf(stderr, "      D80: %lld heads issued in the drafter wait\n", n_post);
            CHECK(d80.pre > 0);
            CHECK_EQ(cmp("the pair preempted + PRD + D80 vs one process unpreempted", ref.tok, d80.tok), 0);
            CHECK(d80.kept > 0);
            CHECK_EQ(d80.done, d80.kept - d80.again);
            CHECK_EQ(d80.cdiff, 0LL);
            CHECK(d80.kchecks > 0);
            CHECK_EQ(d80.kdiff, 0LL);
            CHECK(n_post > 0);
        }
    }
}

/* tp8 loop W42 (DECODE round 73): the DRAFTER's lever VLV form 2 (dspark_conf 300..399: a fixed budget of floor(rows x (v-300)/10)
 * verified drafts a cycle over its drafting rows, to the (row, position) pairs of highest cumulative confidence) + its instrument
 * (draft_conf.conf.joint) ON THE PIPELINE -- the DSpark fixture at block 3 with the test source of confidence logits
 * (RADIANCE_DEBUG_DRAFT_CONF=1: a hashed logit a proposal), at one process, 2 lanes W(1,3) and BEST's shape (4 lanes BG 2): every
 * request's greedy tokens are the plain one-process run's at 310 / 305 / 320; the gate acts in every arm (cuts > 0) and its verify
 * counts keep the budget -- a cut row verifies on average no more than (v-300)/10 drafts (cut_drafts / cuts; the rows' cycles are
 * each lane's own); the joint counts are present (verified + not verified > 0). On a lane pipeline the gate runs per lane
 * (conf_gate reads the lane's block rows), so this also reads that the budget is a lane's, not the leader's whole step. */
TEST(w42_vlv_form2_budget_gate_on_the_pipeline_keeps_one_process_tokens) {
    REQUIRE(worldds().ok);
    std::vector<Drafted> plain;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", { "--num-speculative-tokens", "0", "--max-num-seqs", "6" }));
        plain = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    /* d80 (DECODE review W45): BEST's shape with D80 (ISSUE_AHEAD=1 both, POST_AHEAD=1 the leader) and BEST's dspark_conf_rows 1, at
     * the split only -- a cycle that cuts (the gate side at one sequence, the budget side from two) sends no head ahead, D80 counts it
     * 'a confidence gate cut'; the tokens stay the plain run's */
    struct Arm { const char* name; const char* cut; int lanes; bool best; bool d80 = false; };
    for (const Arm a : { Arm{ "one process", "", 0, false }, Arm{ "2 lanes, wrap-around", "1,3", 2, false },
                         Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true }, Arm{ "BEST's shape + D80, rows 1", "1,3", 4, true, true } }) {
        for (const int v : { 310, 305, 320, 2320 }) {   /* 2320: lever VLH's load split (DRAFTER round 126), 2.0 from 2 sequences */
            if (a.d80 && v != 2320) continue;
            const bool split = v >= 1000;
            const int bv = split ? v % 1000 : v;
            std::vector<std::string> env = { "RADIANCE_DEBUG_DRAFT_CONF=1", "RADIANCE_FN4_DSPARK_CONF=" + std::to_string(v) };
            if (a.lanes > 0) env = cat(env, kSplitEnv);
            if (a.best) env = cat(env, kBest);
            if (a.d80) env.push_back("RADIANCE_PP_ISSUE_AHEAD=1");
            std::vector<std::string> ex = { "--num-speculative-tokens", "3" };
            ex = cat(ex, a.lanes > 0 ? lane_shape(a.lanes) : std::vector<std::string>{ "--max-num-seqs", "6" });
            Serving s;
            s.model = worldds().llama_rad;
            if (a.d80) s.lenv_more.push_back("RADIANCE_PP_POST_AHEAD=1");
            REQUIRE(s.start(a.cut, ex, env));
            if (a.d80) {   /* BEST's dspark_conf_rows 1 */
                Call c;
                std::string out;
                const int rs = c.send(s.port, "/admin/fn4", json{ { "dspark_conf_rows", 1 } }.dump()) ? c.read(&out) : -1;
                CHECK_EQ(rs, 200);
            }
            const std::vector<Drafted> got = drafted_set(s.port);
            const json st = json::parse(get(s.port, "/stats"), nullptr, false);
            kill(s.lead.child.pid, SIGTERM);
            CHECK_EQ(s.lead.finish(60), 0);
            if (a.lanes > 0) CHECK_EQ(s.fol.finish(30), 0);
            const std::string llog = s.lead.output();
            REQUIRE_EQ(got.size(), plain.size());
            int differ = 0;
            long long drafted = 0, accepted = 0;
            for (size_t i = 0; i < plain.size(); ++i) {
                differ += got[i].tok != plain[i].tok;
                drafted += got[i].drafted;
                accepted += got[i].accepted;
            }
            long long cuts = -1, cut_drafts = -1, jv = 0, js = 0, s_cyc = -1, s_hi = -1;
            if (st.is_object() && st.contains("draft_conf") && st["draft_conf"].contains("conf")) {
                const json& c = st["draft_conf"]["conf"];
                cuts = c.value("cuts", -1LL);
                cut_drafts = c.value("cut_drafts", -1LL);
                s_cyc = c.value("split_cycles", -1LL);
                s_hi = c.value("split_hi", -1LL);
                if (c.contains("joint"))
                    for (const auto& pos : c["joint"])
                        for (const auto& b : pos) { jv += b[0].get<long long>(); js += b[2].get<long long>(); }
            }
            const double mean = cuts > 0 ? (double)cut_drafts / (double)cuts : -1.0;
            fprintf(stderr, "    %-26s dspark_conf %d: %d of %zu requests differ from the plain run; %lld drafted, %lld accepted; gate cuts "
                            "%lld (%lld drafts verified), %.3f a cut row (budget %.1f); joint verified %lld, not verified %lld; "
                            "split cycles %lld, budget side %lld\n",
                    a.name, v, differ, plain.size(), drafted, accepted, cuts, cut_drafts, mean, (bv - 300) / 10.0, jv, js,
                    s_cyc, s_hi);
            CHECK_EQ(differ, 0);
            CHECK(drafted > 0);
            CHECK(cuts > 0);
            if (split) {   /* the gate side (one sequence) may verify up to the depth: the mean is not bounded by the budget */
                CHECK(s_cyc > 0);
                CHECK(s_hi > 0);
                CHECK(s_hi <= s_cyc);
            } else {
                CHECK(mean >= 0.0 && mean <= (bv - 300) / 10.0 + 1e-9);
                CHECK_EQ(s_cyc, 0LL);
            }
            CHECK(jv + js > 0);
            CHECK(llog.find("dspark_conf") != std::string::npos);
            if (a.d80) {   /* D80's run line: heads issued, and the cutting cycles counted as such */
                long long n_post = -1, n_conf = -1;
                const char* key = " lane steps' heads issued in their lane's drafter wait after the commit";
                if (const size_t at = llog.rfind(key); at != std::string::npos) {
                    if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos) n_post = std::atoll(llog.c_str() + b + 19);
                    if (const size_t c = llog.find("a confidence gate cut ", at); c != std::string::npos)
                        n_conf = std::atoll(llog.c_str() + c + std::strlen("a confidence gate cut "));
                }
                fprintf(stderr, "      D80 beside the split: heads issued in the drafter wait %lld, cycles a confidence cut sent none %lld\n",
                        n_post, n_conf);
                CHECK(n_post >= 0);
                CHECK(n_conf > 0);
            }
            if (differ) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
        }
    }
}

/* tp8 loop W47 (DECODE round 76): the DRAFTER's lever VLH2 (dspark_conf 10^7 x N2 + 10^5 x (V2 - 300) + 1000 x N1 + V1: VLV form 2's
 * budget V2 from N2 decoded sequences, V1 from N1, the reference gate below N1) ON THE PIPELINE -- the DSpark fixture at block 3 with the
 * test source of confidence logits, at one process, 2 lanes W(1,3) and BEST's shape (4 lanes BG 2), for the gate (1), a one-tier VLH
 * value (2320) and two two-tier values scaled to the fixture's lanes of <= 3 sequences (32002330 = 2.0 from 3 decoded sequences, 3.0
 * from 2; 32102310 = 2.1 from 3, 1.0 from 2): every request's greedy tokens are the plain one-process run's, the gate acts (cuts > 0),
 * and at a split value the budget side acts on the lane's own cycles (split_hi > 0). Lever VLH3 (a budget cycle keeps the whole block
 * under lever DHD's head cut) is NOT exercised here: this fixture's plugin (the llama arch's DSpark) serves no cut query pass -- with
 * RADIANCE_DRAFT_HEAD_CUT=1 the engine takes the env at bring-up (block = depth) and stops at the first cut pass ('ref_dflash_select
 * refused op dflash_select at M=1 ...', DECODE round 76, read with this case's first form), and engine_e2e's DFlash2 is not DHD-capable;
 * only deepseek41 cuts, so VLH3's own read is the card's DHD line ('N budget cycles ran the whole block'). */
TEST(w47_vlh2_two_tier_values_on_the_pipeline_keep_one_process_tokens) {
    REQUIRE(worldds().ok);
    std::vector<Drafted> plain;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", { "--num-speculative-tokens", "0", "--max-num-seqs", "6" }));
        plain = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    struct Arm { const char* name; const char* cut; int lanes; bool best; };
    for (const Arm a : { Arm{ "one process", "", 0, false }, Arm{ "2 lanes, wrap-around", "1,3", 2, false },
                         Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true } }) {
        for (const int v : { 1, 2320, 32002330, 32102310 }) {
            const bool split = v >= 1000;
            std::vector<std::string> env = { "RADIANCE_DEBUG_DRAFT_CONF=1", "RADIANCE_FN4_DSPARK_CONF=" + std::to_string(v) };
            if (a.lanes > 0) env = cat(env, kSplitEnv);
            if (a.best) env = cat(env, kBest);
            std::vector<std::string> ex = { "--num-speculative-tokens", "3" };
            ex = cat(ex, a.lanes > 0 ? lane_shape(a.lanes) : std::vector<std::string>{ "--max-num-seqs", "6" });
            Serving s;
            s.model = worldds().llama_rad;
            REQUIRE(s.start(a.cut, ex, env));
            const std::vector<Drafted> got = drafted_set(s.port);
            const json st = json::parse(get(s.port, "/stats"), nullptr, false);
            kill(s.lead.child.pid, SIGTERM);
            CHECK_EQ(s.lead.finish(60), 0);
            if (a.lanes > 0) CHECK_EQ(s.fol.finish(30), 0);
            const std::string llog = s.lead.output();
            REQUIRE_EQ(got.size(), plain.size());
            int differ = 0;
            long long drafted = 0, accepted = 0;
            for (size_t i = 0; i < plain.size(); ++i) {
                differ += got[i].tok != plain[i].tok;
                drafted += got[i].drafted;
                accepted += got[i].accepted;
            }
            long long cuts = -1, s_cyc = -1, s_hi = -1;
            if (st.is_object() && st.contains("draft_conf") && st["draft_conf"].contains("conf")) {
                const json& c = st["draft_conf"]["conf"];
                cuts = c.value("cuts", -1LL);
                s_cyc = c.value("split_cycles", -1LL);
                s_hi = c.value("split_hi", -1LL);
            }
            fprintf(stderr, "    %-26s dspark_conf %d: %d of %zu requests differ from the plain run; %lld drafted, %lld accepted; gate "
                            "cuts %lld; split cycles %lld, budget side %lld\n",
                    a.name, v, differ, plain.size(), drafted, accepted, cuts, s_cyc, s_hi);
            CHECK_EQ(differ, 0);
            CHECK(drafted > 0);
            CHECK(cuts > 0);
            if (split) {
                CHECK(s_cyc > 0);
                CHECK(s_hi > 0);
                CHECK(s_hi <= s_cyc);
            } else
                CHECK_EQ(s_cyc, 0LL);
            if (differ) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
        }
    }
}

/* tp8 loop D82 (DECODE round 77): lever DHD's env asked of the ARCHITECTURE plugin, and the cut query pass SERVED on the host.
 * RADIANCE_DRAFT_HEAD_CUT=1 is taken at bring-up only where the arch plugin exports rad_draft_head_cut_ok() > 0 (D82 (a)); the
 * llama arch's DSpark now serves the cut (D82 (b): rad_block_dspark.h op_sel_cut = dflash_select at steps H over the head's first H
 * rows of each block, writing the first H columns of the proposal) and exports 1, unless RADIANCE_LLAMA_DSPARK_CUT=0 (not asked:
 * it exports 0). Before D82 the engine took the env here (block = depth 3) and STOPPED at the first cut query pass
 * ('ref_dflash_select refused op dflash_select at M=...', DECODE round 76's W47 read). The cut is forced wherever it can run:
 * --draft-window adaptive + fn4 draft_head_cut 1 + draft_dcap 2 from 1 decode row (the head depth in force <= 2 < block 3).
 * Every arm's greedy tokens = the plain one-process run's, at one process, 2 lanes W(1,3) and BEST's shape (4 lanes BG 2):
 *   ref   no env (the same dcap): the drafted / accepted reference a cell;
 *   no    RADIANCE_LLAMA_DSPARK_CUT=0: the leader names the refusal ('declared no cut query pass'), the drafter runs whole blocks;
 *   cut   the env taken (DHD's bring-up line), cut passes counted on the lanes' DHD line (> 0), and the cut drafts verify like the
 *         whole block's first H (accepted within 25 % of ref's: a wrong proposal pitch would leave the 2nd draft of every
 *         sequence past the first misplaced);
 *   vlh3  + the DRAFTER's lever VLH3 (a budget cycle keeps the whole block under the cut): dspark_conf 32002330 (VLV form 2's
 *         budget from 2 decoded sequences, the gate below) with the test confidence source: on the lanes, budget cycles kept > 0
 *         and gate cycles cut > 0 -- VLH3's first host proof (W47 had none). */
namespace d82 {
struct Run { std::vector<Drafted> got; std::string llog; int lrc = -1, frc = 0; };
long long after(const std::string& s, const char* key) {
    const size_t at = s.rfind(key);
    return at == std::string::npos ? -1 : std::atoll(s.c_str() + at + std::strlen(key));
}
}  // namespace d82

TEST(d82_head_cut_asked_of_the_plugin_refused_or_served_keeps_one_process_tokens) {
    REQUIRE(worldds().ok);
    std::vector<Drafted> plain;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", { "--num-speculative-tokens", "0", "--max-num-seqs", "6" }));
        plain = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    struct Arm { const char* name; const char* cut; int lanes; bool best; };
    const Arm arms[] = { Arm{ "one process", "", 0, false }, Arm{ "2 lanes, wrap-around", "1,3", 2, false },
                         Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true } };
    const auto run = [&](const Arm& a, const std::vector<std::string>& extra) {
        d82::Run r;
        std::vector<std::string> env = extra;
        if (a.lanes > 0) env = cat(env, kSplitEnv);
        if (a.best) env = cat(env, kBest);
        std::vector<std::string> ex = { "--num-speculative-tokens", "3", "--draft-window", "adaptive" };
        ex = cat(ex, a.lanes > 0 ? lane_shape(a.lanes) : std::vector<std::string>{ "--max-num-seqs", "6" });
        Serving s;
        s.model = worldds().llama_rad;
        if (!s.start(a.cut, ex, env)) return r;
        std::string out;
        Call c;
        const int st = c.send(s.port, "/admin/fn4", json{ { "draft_head_cut", 1 }, { "draft_dcap", 2 }, { "draft_dcap_n", 1 } }.dump())
                           ? c.read(&out) : -1;
        if (st != 200) fprintf(stderr, "    POST draft_head_cut 1 / draft_dcap 2 / draft_dcap_n 1: %d %s\n", st, out.substr(0, 400).c_str());
        CHECK_EQ(st, 200);
        r.got = drafted_set(s.port);
        kill(s.lead.child.pid, SIGTERM);
        r.lrc = s.lead.finish(60);
        if (a.lanes > 0) r.frc = s.fol.finish(30);
        r.llog = s.lead.output();
        return r;
    };
    const char* kTaken = "lever DHD (RADIANCE_DRAFT_HEAD_CUT): while fn4 draft_head_cut is 1";
    const char* kRefused = "runs whole blocks (lever DHD, tp8 loop D82)";
    for (const Arm& a : arms) {
        long long ref_acc = -1;
        for (const char* form : { "ref", "no", "cut", "vlh3" }) {
            const std::string f = form;
            if (f == "vlh3" && a.lanes == 2) continue;   /* one process and BEST's shape carry it */
            std::vector<std::string> env;
            if (f != "ref") env.push_back("RADIANCE_DRAFT_HEAD_CUT=1");
            if (f == "no") env.push_back("RADIANCE_LLAMA_DSPARK_CUT=0");
            if (f == "vlh3") env = cat(env, { "RADIANCE_DEBUG_DRAFT_CONF=1", "RADIANCE_FN4_DSPARK_CONF=32002330" });
            const d82::Run r = run(a, env);
            REQUIRE_EQ(r.got.size(), plain.size());
            int differ = 0;
            long long drafted = 0, accepted = 0;
            for (size_t i = 0; i < plain.size(); ++i) {
                differ += r.got[i].tok != plain[i].tok;
                drafted += r.got[i].drafted;
                accepted += r.got[i].accepted;
            }
            const bool taken = r.llog.find(kTaken) != std::string::npos, refused = r.llog.find(kRefused) != std::string::npos;
            const long long cuts = d82::after(r.llog, "lever DHD: "),
                            kept = d82::after(r.llog, "head rows left out in all), ");
            fprintf(stderr, "    %-26s %-4s: %d of %zu requests differ from the plain run; %lld drafted, %lld accepted; exit %d / %d; "
                            "DHD taken %s, D82 refused %s; cut passes %lld, budget cycles whole %lld\n",
                    a.name, form, differ, plain.size(), drafted, accepted, r.lrc, r.frc, taken ? "yes" : "no", refused ? "yes" : "no",
                    cuts, kept);
            CHECK_EQ(differ, 0);
            CHECK_EQ(r.lrc, 0);
            CHECK_EQ(r.frc, 0);
            CHECK(drafted > 0);
            if (f == "ref") {
                ref_acc = accepted;
                CHECK(!taken && !refused);
            } else if (f == "no") {
                CHECK(refused && !taken);
                CHECK(r.llog.find("declared no cut query pass (rad_draft_head_cut_ok 0)") != std::string::npos);
            } else {
                CHECK(taken && !refused);
                if (a.lanes > 0) CHECK(cuts > 0);
                if (f == "cut") {
                    CHECK(ref_acc > 0 && accepted * 4 >= ref_acc * 3 && accepted * 4 <= ref_acc * 5);
                } else if (a.lanes > 0) {
                    CHECK(kept > 0);
                }
            }
            if (differ || r.lrc != 0) fprintf(stderr, "    leader:\n%s\n", tail(r.llog, 30).c_str());
        }
    }
}

/* tp8 loop D89 (lever DLH, fn4 draft_dcap_n + 200): the adaptive window's head depth HELD at the deepest stop under N decode
 * rows a lane, through the pipeline. The DSpark llama world (block 3, --draft-window adaptive), drafted_set's six prompts (two
 * alone, four at once), the switches POSTed after the start; every form's greedy tokens = the plain one-process run's, at one
 * process, 2 lanes W(1,3) (the wrap-around cut), 3 lanes W(0,2) and BEST's shape (4 lanes BG 2):
 *   cap1  draft_dcap 1 from 1 row: every cycle at head depth 1 (the shallow choice D7 can make, forced);
 *   dlh   draft_dcap 1, draft_dcap_n 264: under 64 rows the head depth is the deepest stop (<= 3) -- the cap never acts; the lanes'
 *         run line 'draft depth under 64 decode rows a lane (tp8 loop D89; lever DLH on' with cycles held > 0 and none cut,
 *         and more drafts verified than cap1 (a held depth 3 proposes up to 3 a sequence-step where cap1 proposes 1);
 *   both  draft_dcap 1, draft_dcap_n 303: the requests alone (1 row a lane) run the deepest stop, the four at once the cap's hold at
 *         1 where they share one scheduler (one process: drafted strictly between cap1's and dlh's); on the lanes they are 1-2
 *         a lane, under 3 rows, so both = dlh's form there (drafted above cap1's; the count moves a few with which sequences
 *         share a step, 285 / 288);
 *   max   draft_dcap 1, draft_dcap_n 464: the max form (+ 400) -- the head depth the drafter's maximum (3) under 64 rows, held > 0;
 *   dlhg / maxg  dlh / max in BEST's drafting form: lever DHD (RADIANCE_DRAFT_HEAD_CUT=1 + fn4 draft_head_cut 1: the head runs D
 *         rows) and the reference confidence gate replacing each sequence's stop (dspark_conf 1 with the test confidence source,
 *         as d82's vlh3) -- D is then every window's ceiling, as on cards; 2 lanes W(1,3) and BEST's shape only;
 * and fn4 refuses draft_dcap_n 200 / 265 / 365 / 465 / 565 (the reason names lever DLH). */
TEST(d89_low_hold_runs_the_maximum_head_depth_under_its_rows_and_keeps_one_process_tokens) {
    REQUIRE(worldds().ok);
    std::vector<Drafted> plain;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", { "--num-speculative-tokens", "0", "--max-num-seqs", "6" }));
        plain = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    struct Arm { const char* name; const char* cut; int lanes; bool best; };
    const Arm arms[] = { Arm{ "one process", "", 0, false }, Arm{ "2 lanes, wrap-around W(1,3)", "1,3", 2, false },
                         Arm{ "3 lanes W(0,2)", "0,2", 3, false }, Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true } };
    struct Form { const char* name; int dcap_n; bool gate; };
    const Form forms[] = { Form{ "cap1", 1, false }, Form{ "dlh", 264, false }, Form{ "both", 303, false }, Form{ "max", 464, false },
                           Form{ "dlhg", 264, true }, Form{ "maxg", 464, true } };
    const char* kLine = "draft depth under ";
    for (const Arm& a : arms) {
        long long cap1_drafted = -1, dlh_drafted = -1;
        for (const Form& f : forms) {
            if (f.gate && !(a.lanes == 2 || a.best)) continue;
            std::vector<std::string> env;
            if (f.gate) env = cat(env, { "RADIANCE_DRAFT_HEAD_CUT=1", "RADIANCE_DEBUG_DRAFT_CONF=1", "RADIANCE_FN4_DSPARK_CONF=1" });
            if (a.lanes > 0) env = cat(env, kSplitEnv);
            if (a.best) env = cat(env, kBest);
            std::vector<std::string> ex = { "--num-speculative-tokens", "3", "--draft-window", "adaptive" };
            ex = cat(ex, a.lanes > 0 ? lane_shape(a.lanes) : std::vector<std::string>{ "--max-num-seqs", "6" });
            Serving s;
            s.model = worldds().llama_rad;
            REQUIRE(s.start(a.cut, ex, env));
            std::string out;
            int st;
            if (std::string(f.name) == "dlh") {   /* the refusals first: the values around the new range */
                for (int bad : { 200, 265, 365, 465, 565 }) {
                    Call c;
                    st = c.send(s.port, "/admin/fn4", json{ { "draft_dcap_n", bad } }.dump()) ? c.read(&out) : -1;
                    CHECK(st == 400);
                    CHECK(out.find("lever DLH") != std::string::npos);
                }
            }
            {
                Call c;
                json sw = { { "draft_dcap", 1 }, { "draft_dcap_n", f.dcap_n } };
                if (f.gate) sw["draft_head_cut"] = 1;
                st = c.send(s.port, "/admin/fn4", sw.dump()) ? c.read(&out) : -1;
            }
            if (st != 200) fprintf(stderr, "    POST draft_dcap 1 / draft_dcap_n %d: %d %s\n", f.dcap_n, st, out.substr(0, 400).c_str());
            CHECK_EQ(st, 200);
            const std::vector<Drafted> got = drafted_set(s.port);
            kill(s.lead.child.pid, SIGTERM);
            const int lrc = s.lead.finish(60);
            const int frc = a.lanes > 0 ? s.fol.finish(30) : 0;
            const std::string llog = s.lead.output();
            REQUIRE_EQ(got.size(), plain.size());
            int differ = 0;
            long long drafted = 0, accepted = 0;
            for (size_t i = 0; i < plain.size(); ++i) {
                differ += got[i].tok != plain[i].tok;
                drafted += got[i].drafted;
                accepted += got[i].accepted;
            }
            const size_t at = llog.rfind(kLine);
            const std::string line = at == std::string::npos ? "" : llog.substr(at, llog.find('\n', at) - at);
            long long held = 0, cut = 0, cyc = 0;
            for (size_t p = line.find("lane "); p != std::string::npos; p = line.find("; lane ", p + 1)) {
                long long l, c1, c2, c3;
                const size_t q = line.find("lane ", p);
                if (std::sscanf(line.c_str() + q, "lane %lld: %lld cycles, %lld with the head depth under the deepest stop, %lld held",
                                &l, &c1, &c2, &c3) == 4) { cyc += c1; cut += c2; held += c3; }
            }
            fprintf(stderr, "    %-28s %-4s: %d of %zu requests differ from the plain run; %lld drafted, %lld accepted; exit %d / %d; "
                            "D89 line: %lld cycles, %lld cut, %lld held\n",
                    a.name, f.name, differ, plain.size(), drafted, accepted, lrc, frc, cyc, cut, held);
            CHECK_EQ(differ, 0);
            CHECK_EQ(lrc, 0);
            CHECK_EQ(frc, 0);
            CHECK(drafted > 0);
            const std::string fn = f.name;
            if (fn == "cap1") {
                cap1_drafted = drafted;
                CHECK(line.empty());   /* under 1 row: no cycle */
            } else if (a.lanes > 0) {   /* the run line is the pipeline's (lanes_note) */
                CHECK(line.find(fn == "max" || fn == "maxg" ? "lever DLH on (+ 400)" : "lever DLH on:") != std::string::npos);
                if (f.gate) CHECK(llog.find("lever DHD (RADIANCE_DRAFT_HEAD_CUT): while fn4 draft_head_cut is 1") != std::string::npos);
                CHECK(held > 0);
                CHECK_EQ(cut, 0LL);
                CHECK(held <= cyc);
            }
            if (fn == "dlh") {
                CHECK(cap1_drafted > 0 && drafted > cap1_drafted);
                dlh_drafted = drafted;
            }
            if (fn == "both") {   /* lanes: = dlh's form, its count within the arrivals' timing (285 / 288 seen); one process: between */
                CHECK(drafted > cap1_drafted);
                if (a.lanes == 0) CHECK(drafted < dlh_drafted);
            }
            if (differ || lrc != 0) fprintf(stderr, "    leader:\n%s\n", tail(llog, 30).c_str());
        }
    }
}

/* tp8 loop D53b: CLIENTS THAT GO AWAY MID-REQUEST, through the pipeline. Claude Code drops requests (an interrupt closes the
 * connection): the server cancels at the scheduler while the request's step may be in flight on both nodes, a piece of its
 * prompt lent to another lane, or its blocks about to be reused by a newcomer. Six requests that stay and six that are dropped
 * 60-660 ms after they were sent (non-streaming /completion: the transport sees the closed socket), all at once, then two alone:
 * every request that stayed answers one process's tokens, at 2 lanes W(0,2), 3 lanes W(1,3) (KV copy checked) and BEST's shape
 * (4 lanes BG 2, READY_FIRST, FOL_ORDER 2, the follower's segments), at the default pool and at the preemption case's small one
 * (cancels beside preemptions); both nodes exit 0, the KV-copy check 0 differ, no engine E line. */
std::vector<std::vector<int32_t>> cancel_set(int port, int* dropped) {
    std::vector<std::vector<int32_t>> out;
    std::vector<std::future<std::vector<int32_t>>> f;
    std::vector<std::thread> gone;
    std::atomic<int> drops{0};
    for (uint64_t k = 0; k < 6; ++k) {
        gone.emplace_back([port, k, &drops] {
            const json b = { { "prompt", prompt_ids(61 + k, 70 + 23 * k) }, { "n_predict", 400 }, { "temperature", 0.0 },
                             { "ignore_eos", true }, { "return_tokens", true } };
            Call c;
            if (!c.send(port, "/completion", b.dump())) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(60 + 120 * k));
            shutdown(c.fd, SHUT_RDWR);
            ++drops;
        });
        f.push_back(std::async(std::launch::async, [port, k] { return complete(port, prompt_ids(51 + k, 60 + 21 * k), 90 + 7 * (int)k); }));
    }
    for (auto& x : f) out.push_back(x.get());
    for (auto& t : gone) t.join();
    for (uint64_t s : { 71, 72 }) out.push_back(complete(port, prompt_ids(s, 110), 40));
    if (dropped) *dropped = drops.load();
    return out;
}

TEST(clients_that_go_away_mid_request_leave_the_others_one_process_tokens) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", { "--max-num-seqs", "12" }));
        ref = cancel_set(one.port, nullptr);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { const char* name; const char* cut; int lanes; bool best, small; };
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    for (const Arm a : { Arm{ "2 lanes", "0,2", 2, false, false }, Arm{ "3 lanes, wrap-around", "1,3", 3, false, false },
                         Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true, false }, Arm{ "3 lanes, wrap-around, small pool", "1,3", 3, false, true },
                         Arm{ "BEST's shape, small pool", "1,3", 4, true, true } }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        const std::vector<std::string> ex = { "--max-num-seqs", "12", "--pp-lanes", std::to_string(a.lanes) };
        int mib = 0;
        if (a.small) {   /* the smallest device the pair starts on (its pool caps both nodes), as the preemption case finds it */
            auto starts = [&](int m) -> long long {
                Serving pr;
                if (!pr.start(a.cut, ex, cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(m) }))) return -1;
                const long long p = pool_in(pr.lead.output());
                kill(pr.lead.child.pid, SIGTERM);
                pr.lead.finish(60);
                pr.fol.finish(30);
                return p;
            };
            int lo = 64, hi = 512;
            REQUIRE(starts(lo) < 600 && starts(hi) >= 600);
            while (hi - lo > 1) { const int m = (lo + hi) / 2; if (starts(m) >= 600) hi = m; else lo = m; }
            mib = hi;
            env.push_back("RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib));
        }
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        int dropped = 0;
        const std::vector<std::vector<int32_t>> got = cancel_set(pp.port, &dropped);
        const double pre = metric(get(pp.port, "/metrics"), "vllm:num_preemptions_total");
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (ref[i] == got[i]) continue;
            ++differ;
            size_t j = 0;
            while (j < ref[i].size() && j < got[i].size() && ref[i][j] == got[i][j]) ++j;
            fprintf(stderr, "    request %zu: %zu tokens vs one process's %zu, the first difference at token %zu\n", i, got[i].size(),
                    ref[i].size(), j);
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const bool notowner = flog.find("NOT the owner's bytes") != std::string::npos;
        size_t cancelled = 0, elines = 0;
        for (size_t at = 0; (at = llog.find(" done from ", at)) != std::string::npos; ++at) {
            const size_t f = llog.find("finish=", at), nl = llog.find('\n', at);
            if (f != std::string::npos && f < nl && llog.compare(f + 7, 6, "length") != 0) ++cancelled;
        }
        for (const std::string* lg : { &llog, &flog })
            for (size_t at = 0; (at = lg->find("\nE ", at)) != std::string::npos; ++at) ++elines;
        if (const char* dd = std::getenv("PP_E2E_PREEMPT_LOGS")) {
            tiny::write_text(std::string(dd) + "/cancel-" + std::to_string(a.lanes) + "-" + a.cut + (a.small ? "-s" : "") + "-leader.log", llog);
            tiny::write_text(std::string(dd) + "/cancel-" + std::to_string(a.lanes) + "-" + a.cut + (a.small ? "-s" : "") + "-follower.log", flog);
        }
        fprintf(stderr, "    CANCEL %-34s W(%s)%s: %d dropped, %zu ended other than by length, %.0f preemption(s); %d of %zu kept requests differ "
                        "from one process; KV-copy checks %lld, %lld differ%s; %zu E lines\n",
                a.name, a.cut, a.small ? (" (" + std::to_string(mib) + " MiB)").c_str() : "", dropped, cancelled, pre, differ, ref.size(), checks, kdiff,
                notowner ? " (NOT the owner's bytes)" : "", elines);
        CHECK_EQ(dropped, 6);
        CHECK(cancelled > 0);
        CHECK_EQ(differ, 0);
        CHECK(!notowner);
        if (std::strcmp(a.cut, "0,2") != 0) CHECK(checks > 0);
        CHECK_EQ(elines, (size_t)0);
        if (differ || notowner || elines)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
    }
}

/* tp8 loop D67: THE FIRST DECODE CARD START'S LEVERS (START DC8L65) UNDER CLIENT CANCELS AND KV-PRESSURE PREEMPTION. D53 / D53b
 * above run BEST's shape without the levers built since (D61 host_spin, D62 pp_bg_split, D63 host_slack, D64 / D64b: a tail band
 * BG step's head / tail in LSP segments, D65 pp_tband_bound in process), and no speed cell cancels or preempts. Here they ride
 * together at the six-layer llama's W(2,4) (the tail [4, 6) declares boundary 5, so a band step's tail runs [3, 5) + [5, 6) over
 * two leader rounds), 4 lanes BG 2, READY_FIRST, FOL_ORDER 2, the follower's segments, D51's t5 (TAIL_BAND 5 with the copy and the
 * follower's load report) and D65's window POSTed IN PROCESS while the load runs (50 ms with H 0 at once, 3000 ms 400 ms in, -1 at
 * the end): the load below at the default pool and at a pool that preempts (it holds the longest request, not the set at once).
 * Every kept request answers one process's tokens, the llama KV copy is checked at every trunk step (0 differ, the owner's bytes),
 * both nodes exit 0, no engine E line, and the levers acted (tail band passes, tail band BG steps' heads AND tails in segments).
 * The negative control (the tail band's key stores left out, RADIANCE_PP_TEST_TBAND_SKIP) must differ under the same load.
 *
 * D67's load: D64's shape (decoders first, a burst of whole newcomers 200 ms later, two long prompts in 3 / 4 chunks of 700, newcomers
 * beside them -- the tail band BG steps whose heads / tails LSP segments) with clients that go away at each stage: two newcomers of
 * the burst 15 / 45 ms after they were sent (their BG step in flight), a long prompt between its chunks (250 ms), two late newcomers
 * 10 / 30 ms in, a decoder mid-decode (700 ms); then two alone. The kept requests' tokens are the set's answer. */
std::vector<std::vector<int32_t>> d67_set(int port, int* dropped) {
    std::vector<std::future<std::vector<int32_t>>> f;
    std::vector<std::thread> gone;
    std::atomic<int> drops{0};
    auto drop = [&](std::vector<int32_t> prompt, int n, int after_ms) {
        gone.emplace_back([port, prompt, n, after_ms, &drops] {
            const json b = { { "prompt", prompt }, { "n_predict", n }, { "temperature", 0.0 }, { "ignore_eos", true },
                             { "return_tokens", true } };
            Call c;
            if (!c.send(port, "/completion", b.dump())) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(after_ms));
            shutdown(c.fd, SHUT_RDWR);
            ++drops;
        });
    };
    for (uint64_t s : { 71, 72, 73, 74 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 12), 160); }));
    drop(prompt_ids(75, 14), 400, 700);   /* a decoder that goes away mid-decode */
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    for (uint64_t s : { 81, 82, 83 }) {   /* a burst of whole newcomers, two of them dropped while their BG step runs */
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 220 + 60 * (s - 81)), 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    drop(prompt_ids(87, 260), 40, 15);
    drop(prompt_ids(88, 310), 40, 45);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    for (uint64_t s : { 91, 92 }) {       /* long prompts: 3 / 4 chunks */
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 1500 + 700 * (s - 91)), 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    drop(prompt_ids(93, 1800), 12, 250);   /* a long prompt that goes away between its chunks */
    for (uint64_t s : { 84, 85, 86 }) {   /* newcomers beside the long ones */
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 300 + 50 * (s - 84)), 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    drop(prompt_ids(89, 280), 30, 10);
    drop(prompt_ids(90, 330), 30, 30);
    std::vector<std::vector<int32_t>> out;
    for (auto& x : f) out.push_back(x.get());
    for (auto& t : gone) t.join();
    gone.clear();
    f.clear();
    /* D62's form: whole newcomers of 650-690 rows (>= 128 rows each side of the 512-grid cut) lent beside decode rows while both BG
     * lanes are idle -> two pieces in two BG lanes at once; three of them go away 25 / 70 / 120 ms in (a piece may be in flight on
     * each BG lane when the home lane closes the request) */
    for (uint64_t s : { 78, 79 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 12), 120); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    f.push_back(std::async(std::launch::async, [port] { return complete(port, prompt_ids(101, 680), 8); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    drop(prompt_ids(102, 660), 20, 25);
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    f.push_back(std::async(std::launch::async, [port] { return complete(port, prompt_ids(103, 690), 8); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    drop(prompt_ids(104, 670), 20, 70);
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    drop(prompt_ids(105, 650), 20, 120);
    for (auto& x : f) out.push_back(x.get());
    for (auto& t : gone) t.join();
    for (uint64_t s : { 76, 77 }) out.push_back(complete(port, prompt_ids(s, 110), 40));
    if (dropped) *dropped = drops.load();
    return out;
}

/* D67's preemption load for the small pool: twelve requests at once (prompts 80-245 tokens, outputs 300-355: ~5,900 tokens against a
 * pool of ~2,900), so running sequences outgrow the pool and are preempted by recompute beside the lanes' BG steps */
std::vector<std::vector<int32_t>> d67_pre(int port) {
    std::vector<std::future<std::vector<int32_t>>> f;
    for (uint64_t k = 0; k < 12; ++k)
        f.push_back(std::async(std::launch::async, [port, k] { return complete(port, prompt_ids(131 + k, 80 + 15 * k), 300 + 5 * (int)k); }));
    std::vector<std::vector<int32_t>> out;
    for (auto& x : f) out.push_back(x.get());
    return out;
}

TEST(d67_the_dc8l65_levers_under_cancels_and_preemption_serve_one_process_tokens) {
    REQUIRE(world().ok);
    REQUIRE(world6().ok);
    /* D64's shape (chunks of 700) with room for the set's 19 requests at once */
    const std::vector<std::string> ext = { "--max-num-seqs", "16", "--max-num-batched-tokens", "700", "--max-model-len", "4096" };
    std::vector<std::vector<int32_t>> ref, ref_pre;
    {
        Serving one;
        one.model = world6().llama_rad;
        REQUIRE(one.start("", ext));
        ref = d67_set(one.port, nullptr);
        ref_pre = d67_pre(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    const char* cut = "2,4";
    const std::vector<std::string> ex = cat(ext, { "--pp-lanes", "4" });
    std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
    for (const char* v : { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_SEG_AHEAD=0",
                           "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15",
                           "RADIANCE_LLAMA_PP_TBAND=1", "RADIANCE_PP_TAIL_BAND=5", "RADIANCE_LLAMA_PP_TBAND_COPY=1", "RADIANCE_PP_NODE_IDLE=1",
                           "RADIANCE_PP_LOAD_REPORT_MS=5", "RADIANCE_PP_TBAND_BOUND_MS=100", "RADIANCE_PP_LEAD_SEG=1",
                           "RADIANCE_PP_LEAD_SEG_FORM=393217", "RADIANCE_PP_LEAD_SEG_RINGS=2", "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15",
                           "RADIANCE_PP_BG_SPLIT=2", "RADIANCE_HOST_SPIN=1812", "RADIANCE_HOST_SLACK=1", "RADIANCE_PP_POST_PHASES=1" })
        env.push_back(v);
    /* the small pool: the smallest device size the pair starts on with a pool that holds the set's longest request (2,212
     * tokens) with room -- kLo -- while the set at once (~7,000 tokens) overruns it (D53's bisection on the pair's own report) */
    constexpr long long kLo = 2600, kHi = 5200;
    int mib = 0;
    {
        auto pool_at = [&](int m) -> long long {
            Serving pr;
            pr.model = world6().llama_rad;
            if (!pr.start(cut, ex, cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(m) }))) return -1;
            const long long p = pool_in(pr.lead.output());
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            pr.fol.finish(30);
            return p;
        };
        int lo = 64, hi = 512;
        const long long plo = pool_at(lo), phi0 = pool_at(hi);
        if (!(plo < kLo && phi0 >= kLo))
            fprintf(stderr, "    D67 W(%s): pools %lld / %lld tokens at %d / %d MiB do not bracket %lld\n", cut, plo, phi0, lo, hi, kLo);
        REQUIRE(plo < kLo && phi0 >= kLo);
        long long phi = phi0;
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            const long long p = pool_at(m);
            if (p >= kLo) { hi = m; phi = p; } else lo = m;
        }
        fprintf(stderr, "    D67 W(%s): the small pool %lld tokens at %d MiB\n", cut, phi, hi);
        REQUIRE(phi < kHi);
        mib = hi;
    }
    struct Arm { const char* name; bool small, skip; };
    long long d64_all = 0, d64b_all = 0, tb_all = 0, pre_all = 0, split_all = 0;
    size_t cancelled_all = 0;
    int ctl_differ = -1;
    for (const Arm a : { Arm{ "cancels, default pool", false, false }, Arm{ "cancels + preemption, small pool", true, false },
                         Arm{ "cancels, key stores LEFT OUT (ctl)", false, true } }) {
        std::vector<std::string> e = env;
        if (a.small) e.push_back("RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib));
        if (a.skip) e.push_back("RADIANCE_PP_TEST_TBAND_SKIP=1");
        Serving pp;
        pp.model = world6().llama_rad;
        REQUIRE(pp.start(cut, ex, e));
        auto postb = [&](int v) {   /* D65: both nodes take the window in process */
            std::string out;
            Call c;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_tband_bound", v } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, 200);
            if (st != 200) fprintf(stderr, "    POST pp_tband_bound %d: %d %s\n", v, st, out.c_str());
        };
        postb(50);
        int dropped = 0;
        std::thread mid([&] { std::this_thread::sleep_for(std::chrono::milliseconds(400)); postb(3000); });
        const std::vector<std::vector<int32_t>> got = d67_set(pp.port, &dropped);
        mid.join();
        /* the small pool: the preemption load after the cancels (its tokens compared too) */
        const std::vector<std::vector<int32_t>> got_pre = a.small ? d67_pre(pp.port) : std::vector<std::vector<int32_t>>{};
        postb(-1);
        const double pre = metric(get(pp.port, "/metrics"), "vllm:num_preemptions_total");
        /* nothing held after the set: the prefix cache dropped, one short request through (the gauges move at a step), then the
         * pool's use and the running count as /metrics states them (a cancelled piece whose blocks never came back stays here) */
        {
            std::string rb;
            Call rs;
            CHECK(rs.send(pp.port, "/reset_prefix_cache", "") && rs.read(&rb) == 200);
        }
        CHECK(!complete(pp.port, prompt_ids(111, 20), 4).empty());
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const std::string mt = get(pp.port, "/metrics");
        const double kv_use = metric(mt, "vllm:kv_cache_usage_perc"), running = metric(mt, "vllm:num_requests_running");
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        std::vector<std::vector<int32_t>> want = ref, have = got;
        if (a.small) {
            REQUIRE_EQ(ref_pre.size(), got_pre.size());
            want.insert(want.end(), ref_pre.begin(), ref_pre.end());
            have.insert(have.end(), got_pre.begin(), got_pre.end());
        }
        const long long pool = pool_in(llog);
        const double held = kv_use * (double)pool;   /* tokens the pool still holds after the set (one short prompt's block expected) */
        int differ = 0, empty = 0;
        for (size_t i = 0; i < want.size(); ++i) {
            const std::vector<int32_t>& r = want[i];
            const std::vector<int32_t>& g = have[i];
            if (g.empty()) ++empty;
            if (r == g) continue;
            ++differ;
            if (a.skip) continue;
            size_t j = 0;
            while (j < r.size() && j < g.size() && r[j] == g[j]) ++j;
            fprintf(stderr, "    request %zu: %zu tokens vs one process's %zu, the first difference at token %zu\n", i, g.size(), r.size(), j);
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const bool notowner = flog.find("NOT the owner's bytes") != std::string::npos;
        size_t cancelled = 0, elines = 0;
        for (size_t at = 0; (at = llog.find(" done from ", at)) != std::string::npos; ++at) {
            const size_t f = llog.find("finish=", at), nl = llog.find('\n', at);
            if (f != std::string::npos && f < nl && llog.compare(f + 7, 6, "length") != 0) ++cancelled;
        }
        for (const std::string* lg : { &llog, &flog })
            for (size_t at = 0; (at = lg->find("\nE ", at)) != std::string::npos; ++at) ++elines;
        long long tb = -1, d64 = -1, d64b = -1, steps = -1, parts = -1;
        const char* key = " lane steps ran as tail band passes (RADIANCE_PP_TAIL_BAND=1, tp8 loop D39)";
        if (const size_t at = llog.rfind(key); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                tb = std::atoll(llog.c_str() + b + std::strlen("two-node pipeline: "));
        const char* dkey = " tail band BG steps ran their head in segments, their tail whole (+ 131072, tp8 loop D64)";
        if (const size_t at = llog.rfind(dkey); at != std::string::npos)
            if (const size_t b = llog.rfind(", ", at); b != std::string::npos) d64 = std::atoll(llog.c_str() + b + 2);
        const char* tkey = " tail band BG steps ran their tail in segments from t - j (+ 262144, tp8 loop D64b)";
        if (const size_t at = llog.rfind(tkey); at != std::string::npos)
            if (const size_t b = llog.rfind(", ", at); b != std::string::npos) d64b = std::atoll(llog.c_str() + b + 2);
        if (const size_t at = llog.rfind(" BG steps ran their leader parts in "); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "two-node pipeline: %lld BG steps ran their leader parts in %lld segments", &steps,
                                  &parts);
        const bool d65 = llog.find("fn4: switches pp_tband_bound=3000 applied") != std::string::npos &&
                         flog.find("fn4: switches pp_tband_bound=3000 applied") != std::string::npos;
        long long lent = -1, split = -1;   /* D62: newcomers lent whole to the BG lanes, those in two pieces */
        if (const size_t at = llog.rfind(" newcomers lent whole beside decode rows ("); at != std::string::npos)
            if (const size_t b = llog.rfind("): ", at); b != std::string::npos) {
                lent = std::atoll(llog.c_str() + b + 3);
                if (const size_t c = llog.find("; ", at); c != std::string::npos) split = std::atoll(llog.c_str() + c + 2);
            }
        if (const char* dd = std::getenv("PP_E2E_PREEMPT_LOGS")) {
            const std::string n = std::string(dd) + "/d67-" + (a.small ? "s" : "d") + (a.skip ? "x" : "");
            tiny::write_text(n + "-leader.log", llog);
            tiny::write_text(n + "-follower.log", flog);
        }
        fprintf(stderr, "    D67 %-34s W(%s)%s: %d dropped, %zu ended other than by length, %.0f preemption(s); %d of %zu kept requests "
                        "differ from one process (%d empty); KV-copy checks %lld, %lld differ%s; %zu E lines; %lld tail band passes; leader: "
                        "%lld BG steps in %lld segments, %lld / %lld tail band BG steps' heads / tails in segments (D64 / D64b); %lld newcomers "
                        "lent whole to the BG lanes, %lld of them in two pieces (D62); D65 window in process on both nodes: %s; after the set the pool "
                        "holds %.0f of %lld tokens, %.0f running\n",
                a.name, cut, a.small ? (" (" + std::to_string(mib) + " MiB)").c_str() : "", dropped, cancelled, pre, differ, want.size(), empty,
                checks, kdiff, notowner ? " (NOT the owner's bytes)" : "", elines, tb, steps, parts, d64, d64b, lent, split, d65 ? "yes" : "NO", held, pool, running);
        if (a.skip) {   /* the negative control: band passes whose keys the decode owner never stored */
            ctl_differ = differ + (notowner ? 1 : 0) + (kdiff > 0 ? 1 : 0);
            continue;
        }
        CHECK_EQ(dropped, 9);
        CHECK(cancelled >= 9);
        if (a.small) CHECK(pre > 0);
        CHECK_EQ(differ, 0);
        CHECK_EQ(empty, 0);
        CHECK(!notowner);
        CHECK(checks > 0);
        CHECK_EQ(kdiff, 0LL);
        CHECK_EQ(elines, (size_t)0);
        CHECK(tb > 0);
        CHECK(d64 > 0);
        CHECK(d64b > 0);
        CHECK(split > 0);
        CHECK(d65);
        CHECK(pool > 0);
        CHECK(held <= 32.5);   /* nothing a cancelled request or piece kept: at most the short prompt's published block */
        CHECK_EQ(running, 0.0);
        if (differ || notowner || elines || kdiff != 0)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        d64_all += std::max(0LL, d64);
        d64b_all += std::max(0LL, d64b);
        tb_all += std::max(0LL, tb);
        pre_all += pre > 0 ? (long long)pre : 0;
        cancelled_all += cancelled;
        split_all += std::max(0LL, split);
    }
    fprintf(stderr, "    D67 all arms: %zu cancelled, %lld preemption(s), %lld tail band passes, %lld / %lld segmented BG heads / tails, %lld "
                    "newcomers in two BG pieces; the negative control: %d\n", cancelled_all, pre_all, tb_all, d64_all, d64b_all, split_all,
            ctl_differ);
    CHECK(ctl_differ > 0);
}

/* tp8 loop D54: PRODUCTION REQUEST FORMS through the pipeline. Every case above is greedy (temperature 0); the production client
 * (Claude Code through LiteLLM) samples, streams and stops on strings. One request set of the forms a client sends -- seeded
 * sampling with and without the cut stages (top-k / top-p / min-p), penalties sampled and greedy, DRY, a GBNF grammar greedy and
 * sampled, a stop string, three of them streamed, n = 2 (two requests over one prompt: the second a prefix hit, perhaps in another
 * lane) -- three alone, then all at once. One process answers each form ALONE first (the reference), then the same set, which must
 * give the same tokens (the draw is (seed, position), not the batch's); the pipeline must give them too at 1 / 2 lanes W(0,2), 3
 * lanes W(1,3) and BEST's shape (4 lanes BG 2, READY_FIRST, FOL_ORDER 2, the follower's one-layer segments), the last two with
 * the llama KV copy checked, and the DSpark-drafted fixture (D38a) at 2 lanes W(0,3) / 3 lanes W(1,3) against its own one
 * process. A streamed reply's chunks must assemble its non-streamed sibling's tokens; both nodes exit 0, no E line. */
namespace {

/* POST `body` to `path`; the status, the headers and the body (de-chunked when the reply came chunked, as a stream does). */
int post_raw(int port, const std::string& path, const std::string& body, std::string* headers, std::string* out) {
    Call c;
    if (!c.send(port, path, body)) return -1;
    std::string raw;
    char buf[16384];
    for (;;) {
        const ssize_t n = ::recv(c.fd, buf, sizeof buf, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        raw.append(buf, (size_t)n);
    }
    const size_t h = raw.find("\r\n\r\n");
    if (raw.compare(0, 9, "HTTP/1.1 ") != 0 || h == std::string::npos) return -1;
    *headers = raw.substr(0, h);
    std::string b = raw.substr(h + 4);
    std::string lower = *headers;
    for (char& ch : lower) ch = (char)std::tolower((unsigned char)ch);
    if (lower.find("transfer-encoding: chunked") != std::string::npos) {
        std::string d;
        size_t at = 0;
        for (;;) {
            const size_t eol = b.find("\r\n", at);
            if (eol == std::string::npos) break;
            const size_t len = std::strtoul(b.c_str() + at, nullptr, 16);
            if (len == 0) break;
            if (eol + 2 + len > b.size()) { d += b.substr(eol + 2); break; }
            d += b.substr(eol + 2, len);
            at = eol + 2 + len + 2;
        }
        b = d;
    }
    *out = b;
    return std::atoi(raw.c_str() + 9);
}

/* One reply: the tokens of each choice, the text of the first, the draft counts, and what was wrong with it (empty: nothing). */
struct Reply {
    int status = -1;
    std::vector<std::vector<int32_t>> tok;
    std::string text, why, stop_type;
    long long drafted = 0, accepted = 0;
};

Reply ask(int port, const json& body) {
    Reply r;
    std::string hd, out;
    r.status = post_raw(port, "/completion", body.dump(), &hd, &out);
    if (r.status != 200) { r.why = "HTTP " + std::to_string(r.status) + ": " + out.substr(0, 240); return r; }
    auto drafts = [&r](const json& j) {
        r.drafted += j.value(json::json_pointer("/timings/draft_n"), (long long)0);
        r.accepted += j.value(json::json_pointer("/timings/draft_n_accepted"), (long long)0);
    };
    if (body.value("stream", false)) {
        /* llama-server's native events: each `stop: false` chunk carries the ids that made its text; the last (`stop: true`) is the
         * whole result, its ids again when return_tokens asked for them */
        std::vector<int32_t> got, last;
        bool ended = false;
        for (size_t at = 0; (at = out.find("data: ", at)) != std::string::npos;) {
            const size_t e = out.find("\n", at);
            const json j = json::parse(out.substr(at + 6, e == std::string::npos ? std::string::npos : e - at - 6), nullptr, false);
            at = e == std::string::npos ? out.size() : e;
            if (!j.is_object()) continue;
            if (j.contains("error")) { r.why = "an error event: " + j["error"].dump().substr(0, 200); continue; }
            if (!j.value("stop", false)) {
                for (int32_t t : j.value("tokens", std::vector<int32_t>{})) got.push_back(t);
                r.text += j.value("content", std::string());
            } else {
                ended = true;
                last = j.value("tokens", std::vector<int32_t>{});
                r.stop_type = j.value("stop_type", std::string());
                drafts(j);
            }
        }
        if (!ended && r.why.empty()) r.why = "the stream ended without its last event";
        if (!last.empty() && last != got && r.why.empty())
            r.why = "the chunks assemble " + std::to_string(got.size()) + " tokens, the last event names " + std::to_string(last.size());
        r.tok.push_back(got);
        return r;
    }
    const json j = json::parse(out, nullptr, false);
    const json arr = j.is_array() ? j : json::array({ j });
    for (const json& c : arr) {
        if (!c.is_object() || !c.contains("tokens")) { r.why = "no tokens in " + c.dump().substr(0, 200); return r; }
        r.tok.push_back(c["tokens"].get<std::vector<int32_t>>());
        drafts(c);
    }
    if (!arr.empty()) {
        r.text = arr[0].value("content", std::string());
        r.stop_type = arr[0].value("stop_type", std::string());
    }
    return r;
}

/* The same form with its sampler stages taken out (temperature 0, no penalties, DRY or grammar): a control that the stages acted. */
json plain_of(json b) {
    for (const char* k : { "top_k", "top_p", "min_p", "seed", "repeat_penalty", "repeat_last_n", "presence_penalty", "frequency_penalty",
                           "dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n", "grammar", "stop", "stream", "n" })
        b.erase(k);
    b["temperature"] = 0.0;
    return b;
}

/* Text made of the grammar's words only. */
bool in_grammar(const std::string& t) {
    static const char* w[] = { "cat ", "dog ", "sat on ", "the ", "mat " };
    size_t at = 0;
    while (at < t.size()) {
        bool hit = false;
        for (const char* x : w) {
            const size_t n = std::strlen(x);
            if (t.compare(at, n, x) == 0) { at += n; hit = true; break; }
            /* the reply may end inside a word (n_predict) */
            if (t.size() - at < n && std::string(x).compare(0, t.size() - at, t, at, std::string::npos) == 0) return true;
        }
        if (!hit) return false;
    }
    return true;
}

const char kProdGrammar[] = "root ::= (\"cat \" | \"dog \" | \"sat on \" | \"the \" | \"mat \")+";

/* The forms, in a fixed order. `stop` is the stop string of form 8 (found by the reference: three letters of its own greedy text). */
struct ProdForm { const char* name; json body; int sibling; };
std::vector<ProdForm> prod_forms(const std::string& stop) {
    auto base = [](uint64_t s, size_t len, int n) {
        return json{ { "prompt", prompt_ids(s, len) }, { "n_predict", n }, { "ignore_eos", true }, { "return_tokens", true } };
    };
    std::vector<ProdForm> f;
    json b;
    b = base(81, 90, 40); b["temperature"] = 0.0; f.push_back({ "greedy", b, -1 });
    b = base(82, 110, 48); b["temperature"] = 0.9; b["top_k"] = 40; b["top_p"] = 0.92; b["min_p"] = 0.03; b["seed"] = 1001;
    f.push_back({ "seeded T0.9 top-k/p min-p", b, -1 });
    b = base(83, 70, 48); b["temperature"] = 1.0; b["seed"] = 1002; f.push_back({ "seeded T1.0", b, -1 });
    b = base(84, 130, 56); b["temperature"] = 0.7; b["seed"] = 1003; b["repeat_penalty"] = 1.2; b["repeat_last_n"] = 48;
    b["presence_penalty"] = 0.5; b["frequency_penalty"] = 0.4; f.push_back({ "seeded T0.7 penalties", b, -1 });
    b = base(85, 60, 48); b["temperature"] = 0.0; b["repeat_penalty"] = 1.3; b["repeat_last_n"] = 32; b["frequency_penalty"] = 0.5;
    f.push_back({ "greedy penalties", b, -1 });
    b = base(86, 100, 48); b["temperature"] = 0.8; b["seed"] = 1005; b["dry_multiplier"] = 0.8; b["dry_base"] = 1.75;
    b["dry_allowed_length"] = 2; b["dry_penalty_last_n"] = 64; f.push_back({ "seeded T0.8 DRY", b, -1 });
    b = base(87, 80, 40); b["temperature"] = 0.0; b["grammar"] = kProdGrammar; f.push_back({ "greedy grammar", b, -1 });
    b = base(88, 75, 40); b["temperature"] = 0.8; b["seed"] = 1007; b["grammar"] = kProdGrammar; f.push_back({ "seeded grammar", b, -1 });
    b = base(89, 95, 60); b["temperature"] = 0.0; if (!stop.empty()) b["stop"] = json::array({ stop }); f.push_back({ "greedy stop string", b, -1 });
    b = f[1].body; b["stream"] = true; f.push_back({ "streamed seeded T0.9", b, 1 });
    b = f[3].body; b["stream"] = true; f.push_back({ "streamed penalties", b, 3 });
    b = f[6].body; b["stream"] = true; f.push_back({ "streamed grammar", b, 6 });
    b = base(90, 85, 44); b["temperature"] = 0.85; b["top_p"] = 0.9; b["seed"] = 1012; b["n"] = 2; f.push_back({ "n = 2 seeded", b, -1 });
    return f;
}

/* Forms 1, 6 and 12 alone, then all at once; the replies in form order (the alone ones after). */
std::vector<Reply> prod_set(int port, const std::vector<ProdForm>& forms) {
    std::vector<Reply> alone;
    for (size_t i : { (size_t)1, (size_t)6, (size_t)12 }) alone.push_back(ask(port, forms[i].body));
    std::vector<std::future<Reply>> f;
    for (const ProdForm& x : forms) f.push_back(std::async(std::launch::async, [port, &x] { return ask(port, x.body); }));
    std::vector<Reply> out;
    for (auto& x : f) out.push_back(x.get());
    for (Reply& r : alone) out.push_back(std::move(r));
    return out;
}
const size_t kProdAloneOf[] = { 1, 6, 12 };

size_t count_of(const std::string& s, const std::string& what) {
    size_t n = 0;
    for (size_t at = 0; (at = s.find(what, at)) != std::string::npos; ++at) ++n;
    return n;
}

}  /* namespace */

TEST(production_request_forms_serve_one_process_tokens) {
    REQUIRE(world().ok);
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    const std::vector<std::string> seqs = { "--max-num-seqs", "16" };
    /* Form 8's stop string: two printable bytes of its own greedy text from its 8th byte on (their first place there; else one byte),
     * found by each fixture's one process. A reply
     * cut by a stop string is compared by its TEXT and finish: the server cuts the text at the string, while the token ids it returns
     * are whatever the step had produced when the stop was read (llama-server's form) -- timing, not the answer. */
    struct Ref { std::vector<Reply> alone, set; std::vector<ProdForm> forms; std::string stop; };
    std::map<int, Ref> refs;   /* 0: the plain fixture, 1: the drafted one */
    auto same = [](const Reply& x, const Reply& y, size_t form) {
        return form == 8 ? x.text == y.text && x.stop_type == y.stop_type : x.tok == y.tok;
    };
    for (int ds = 0; ds < 2; ++ds) {
        Serving one;
        if (ds) one.model = worldds().llama_rad;
        REQUIRE(one.start("", ds ? cat(spec, seqs) : seqs));
        Ref& rf = refs[ds];
        {
            const Reply p = ask(one.port, prod_forms("")[8].body);
            REQUIRE(p.why.empty());
            auto ascii = [](char ch) { return ch > ' ' && ch < 0x7f; };
            for (size_t len : { (size_t)2, (size_t)1 })
                for (size_t i = 8; i + len <= p.text.size() && rf.stop.empty(); ++i)
                    if (ascii(p.text[i]) && ascii(p.text[i + len - 1]) && p.text.find(p.text.substr(i, len)) == i) rf.stop = p.text.substr(i, len);
            fprintf(stderr, "    one process (%s): form 8's stop string '%s' (its greedy text without it: %zu bytes)\n", ds ? "drafted" : "plain",
                    rf.stop.c_str(), p.text.size());
        }
        REQUIRE(!rf.stop.empty());
        rf.forms = prod_forms(rf.stop);
        const std::vector<ProdForm>& forms = rf.forms;
        for (const ProdForm& x : forms) rf.alone.push_back(ask(one.port, x.body));
        rf.set = prod_set(one.port, forms);
        /* the one process's own claims: every form served, a streamed form = its sibling, the set = each form alone */
        int bad = 0;
        for (size_t i = 0; i < forms.size(); ++i) {
            const Reply& a = rf.alone[i];
            if (!a.why.empty() || a.tok.empty() || a.tok[0].empty()) {
                ++bad;
                fprintf(stderr, "    one process (%s) form %zu '%s': %s\n", ds ? "drafted" : "plain", i, forms[i].name,
                        a.why.empty() ? "no tokens" : a.why.c_str());
                continue;
            }
            if (forms[i].sibling >= 0 && a.tok != rf.alone[(size_t)forms[i].sibling].tok) {
                ++bad;
                fprintf(stderr, "    one process (%s) form %zu '%s' streamed differs from its sibling %d\n", ds ? "drafted" : "plain", i,
                        forms[i].name, forms[i].sibling);
            }
            if (!same(rf.set[i], a, i)) {
                ++bad;
                fprintf(stderr, "    one process (%s) form %zu '%s': in the set != alone%s\n", ds ? "drafted" : "plain", i, forms[i].name,
                        rf.set[i].why.empty() ? "" : (" (" + rf.set[i].why + ")").c_str());
            }
        }
        for (size_t k = 0; k < 3; ++k)
            if (!same(rf.set[forms.size() + k], rf.alone[kProdAloneOf[k]], kProdAloneOf[k])) {
                ++bad;
                fprintf(stderr, "    one process (%s) form %zu alone twice differs\n", ds ? "drafted" : "plain", kProdAloneOf[k]);
            }
        /* the controls: every staged form answers other tokens than its plain greedy self (else the stage did nothing here and the
         * form proves nothing), the grammar's replies are its words, the stop form ended on its string */
        int acted = 0, staged = 0;
        for (size_t i : { (size_t)1, (size_t)2, (size_t)3, (size_t)4, (size_t)5, (size_t)6, (size_t)7, (size_t)12 }) {
            ++staged;
            const Reply pl = ask(one.port, plain_of(forms[i].body));
            if (!rf.alone[i].tok.empty() && pl.tok.size() == 1 && rf.alone[i].tok[0] != pl.tok[0]) ++acted;
            else fprintf(stderr, "    one process (%s) form %zu '%s' answers its plain greedy tokens: the stage did not act (%zu / %zu choices%s%s)\n",
                         ds ? "drafted" : "plain", i, forms[i].name, rf.alone[i].tok.size(), pl.tok.size(), pl.why.empty() ? "" : ": ",
                         pl.why.c_str());
        }
        const bool gram = in_grammar(rf.alone[6].text) && in_grammar(rf.alone[7].text);
        const bool stopped = rf.alone[8].stop_type == "word" && rf.alone[8].text.find(rf.stop) == std::string::npos;
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
        fprintf(stderr, "    one process (%s): %d of %d staged forms answer other tokens than plain greedy; grammar replies %s ('%s' / '%s'); "
                        "the stop form %s (stop_type '%s', %zu text bytes, %zu token ids)\n",
                ds ? "drafted" : "plain", acted, staged, gram ? "in the grammar" : "NOT in the grammar", rf.alone[6].text.substr(0, 40).c_str(),
                rf.alone[7].text.substr(0, 40).c_str(), stopped ? "ended on its string" : "did NOT end on its string",
                rf.alone[8].stop_type.c_str(), rf.alone[8].text.size(), rf.alone[8].tok.empty() ? (size_t)0 : rf.alone[8].tok[0].size());
        CHECK_EQ(acted, staged);
        CHECK(gram);
        CHECK(stopped);
        long long dr = 0, ac = 0;
        for (const Reply& r : rf.set) { dr += r.drafted; ac += r.accepted; }
        fprintf(stderr, "    one process (%s): %zu forms, %d not as claimed; the set %lld drafted / %lld accepted; n = 2's choices %s\n",
                ds ? "drafted" : "plain", forms.size(), bad, dr, ac,
                rf.alone[12].tok.size() == 2 && rf.alone[12].tok[0] != rf.alone[12].tok[1] ? "differ (seeds k, k + 1)" : "DO NOT differ");
        CHECK_EQ(bad, 0);
        CHECK_EQ(rf.alone[12].tok.size(), (size_t)2);
    }
    struct Arm { const char* name; const char* cut; int lanes; bool best, ds, kv; };
    for (const Arm a : { Arm{ "1 lane", "0,2", 1, false, false, false }, Arm{ "2 lanes", "0,2", 2, false, false, false },
                         Arm{ "3 lanes, wrap-around", "1,3", 3, false, false, true },
                         Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true, false, true },
                         Arm{ "drafted, 2 lanes", "0,3", 2, false, true, false },
                         Arm{ "drafted, 3 lanes, wrap-around", "1,3", 3, false, true, true },
                         Arm{ "drafted, BEST's shape 4 lanes BG 2", "1,3", 4, true, true, true } }) {
        std::vector<std::string> env = kSplitEnv;
        if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        Serving pp;
        if (a.ds) pp.model = worldds().llama_rad;
        const std::vector<std::string> ex = cat(a.ds ? cat(spec, seqs) : seqs, { "--pp-lanes", std::to_string(a.lanes) });
        REQUIRE(pp.start(a.cut, ex, env));
        const Ref& rf = refs[a.ds ? 1 : 0];
        const std::vector<ProdForm>& forms = rf.forms;
        const std::vector<Reply> got = prod_set(pp.port, forms);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(got.size(), rf.set.size());
        int differ = 0, failed = 0;
        long long dr = 0, ac = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const size_t f = i < forms.size() ? i : kProdAloneOf[i - forms.size()];
            const Reply& want = rf.alone[f];
            dr += got[i].drafted;
            ac += got[i].accepted;
            if (!got[i].why.empty()) {
                ++failed;
                fprintf(stderr, "    %s form %zu '%s'%s: %s\n", a.name, f, forms[f].name, i < forms.size() ? "" : " (alone)", got[i].why.c_str());
            }
            if (same(got[i], want, f)) continue;
            ++differ;
            if (f == 8)
                fprintf(stderr, "    %s form 8 (stop string): text %zu bytes '%s' vs one process's %zu, finish '%s' vs '%s'\n", a.name, got[i].text.size(),
                        got[i].text.substr(0, 60).c_str(), want.text.size(), got[i].stop_type.c_str(), want.stop_type.c_str());
            const size_t nc = std::min(got[i].tok.size(), want.tok.size());
            for (size_t c = 0; c < nc; ++c) {
                if (got[i].tok[c] == want.tok[c]) continue;
                size_t j = 0;
                while (j < got[i].tok[c].size() && j < want.tok[c].size() && got[i].tok[c][j] == want.tok[c][j]) ++j;
                fprintf(stderr, "    %s form %zu '%s'%s choice %zu: %zu tokens vs one process's %zu, the first difference at token %zu\n", a.name, f,
                        forms[f].name, i < forms.size() ? "" : " (alone)", c, got[i].tok[c].size(), want.tok[c].size(), j);
            }
            if (got[i].tok.size() != want.tok.size())
                fprintf(stderr, "    %s form %zu: %zu choices vs %zu\n", a.name, f, got[i].tok.size(), want.tok.size());
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
        if (const char* dd = std::getenv("PP_E2E_PROD_LOGS")) {
            const std::string tag = std::string(dd) + "/prod-" + std::to_string(a.lanes) + "-" + a.cut + (a.ds ? "-ds" : "") + (a.best ? "-best" : "");
            tiny::write_text(tag + "-leader.log", llog);
            tiny::write_text(tag + "-follower.log", flog);
        }
        fprintf(stderr, "    PROD %-34s W(%s): %d of %zu replies differ from one process, %d not served as asked; %lld drafted / %lld accepted; "
                        "KV-copy checks %lld, %lld differ; %zu E lines; the stop form's token ids %zu (one process %zu)\n",
                a.name, a.cut, differ, got.size(), failed, dr, ac, checks, kdiff, elines, got[8].tok.empty() ? (size_t)0 : got[8].tok[0].size(),
                rf.alone[8].tok.empty() ? (size_t)0 : rf.alone[8].tok[0].size());
        CHECK_EQ(differ, 0);
        CHECK_EQ(failed, 0);
        CHECK_EQ(elines, (size_t)0);
        if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
        if (a.ds) CHECK(dr > 0);
        if (differ || failed || elines)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
    }
}

/* tp8 loop D54b: CONVERSATIONS, as Claude Code holds them: each turn's prompt is the previous turn's prompt + its answer + the
 * user's next text, so every turn after the first is a prefix hit over KV that a DECODE wrote (in whichever lane served it) and
 * the next turn may land in another lane. Four sessions at once, three turns each, sampled (seeded, top-p), two of the sessions
 * streamed; one process's tokens per (session, turn) -- the sessions run at once and one after another there, the same -- and the
 * pipeline's at 2 lanes W(0,2), 3 lanes W(1,3) and BEST's shape (KV copy checked), and the DSpark-drafted fixture at BEST's shape;
 * the prefix cache must have served (attention-cached prompt tokens > 0). */
namespace {
std::vector<std::vector<int32_t>> conversations(int port, bool together) {
    auto session = [port](int s) {
        std::vector<std::vector<int32_t>> answers;
        std::vector<int32_t> prompt = prompt_ids(100 + (uint64_t)s, 150 + 20 * (size_t)s);
        for (int turn = 0; turn < 3; ++turn) {
            json b = { { "prompt", prompt }, { "n_predict", 32 }, { "ignore_eos", true }, { "return_tokens", true },
                       { "temperature", 0.8 }, { "top_p", 0.95 }, { "seed", 2000 + 10 * s + turn } };
            if (s % 2) b["stream"] = true;
            const Reply r = ask(port, b);
            answers.push_back(r.why.empty() && r.tok.size() == 1 ? r.tok[0] : std::vector<int32_t>{});
            if (answers.back().empty()) {
                fprintf(stderr, "    session %d turn %d: %s\n", s, turn, r.why.empty() ? "no tokens" : r.why.c_str());
                break;
            }
            prompt.insert(prompt.end(), answers.back().begin(), answers.back().end());
            const std::vector<int32_t> more = prompt_ids(200 + 10 * (uint64_t)s + (uint64_t)turn, 30);
            prompt.insert(prompt.end(), more.begin(), more.end());
        }
        answers.resize(3);
        return answers;
    };
    std::vector<std::vector<std::vector<int32_t>>> per(4);
    if (together) {
        std::vector<std::future<std::vector<std::vector<int32_t>>>> f;
        for (int s = 0; s < 4; ++s) f.push_back(std::async(std::launch::async, session, s));
        for (int s = 0; s < 4; ++s) per[(size_t)s] = f[(size_t)s].get();
    } else {
        for (int s = 0; s < 4; ++s) per[(size_t)s] = session(s);
    }
    std::vector<std::vector<int32_t>> out;
    for (auto& p : per) for (auto& a : p) out.push_back(a);
    return out;
}
}  /* namespace */

TEST(conversations_whose_turns_grow_over_their_answers_serve_one_process_tokens) {
    REQUIRE(world().ok);
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    const std::vector<std::string> seqs = { "--max-num-seqs", "8" };
    std::map<int, std::vector<std::vector<int32_t>>> refs;
    std::map<int, double> hits;   /* a fresh one process's attention-cached prompt tokens over the sessions at once */
    for (int ds = 0; ds < 2; ++ds) {
        {
            Serving fresh;
            if (ds) fresh.model = worldds().llama_rad;
            REQUIRE(fresh.start("", ds ? cat(spec, seqs) : seqs));
            refs[ds] = conversations(fresh.port, true);
            hits[ds] = metric(get(fresh.port, "/metrics"), "radiance:attn_cached_tokens_total");
            kill(fresh.lead.child.pid, SIGTERM);
            CHECK_EQ(fresh.lead.finish(60), 0);
        }
        Serving one;
        if (ds) one.model = worldds().llama_rad;
        REQUIRE(one.start("", ds ? cat(spec, seqs) : seqs));
        const std::vector<std::vector<int32_t>> apart = conversations(one.port, false);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
        int empty = 0;
        for (const auto& a : refs[ds]) empty += a.empty();
        fprintf(stderr, "    one process (%s): 4 sessions x 3 turns, at once %s one after another (another start); %d empty; attention-cached "
                        "prompt tokens %.0f\n",
                ds ? "drafted" : "plain", apart == refs[ds] ? "=" : "!=", empty, hits[ds]);
        CHECK(apart == refs[ds]);
        CHECK_EQ(empty, 0);
        CHECK(hits[ds] > 0);
    }
    struct Arm { const char* name; const char* cut; int lanes; bool best, ds, kv; };
    for (const Arm a : { Arm{ "2 lanes", "0,2", 2, false, false, false }, Arm{ "3 lanes, wrap-around", "1,3", 3, false, false, true },
                         Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true, false, true },
                         Arm{ "drafted, BEST's shape 4 lanes BG 2", "1,3", 4, true, true, true } }) {
        std::vector<std::string> env = kSplitEnv;
        if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        Serving pp;
        if (a.ds) pp.model = worldds().llama_rad;
        REQUIRE(pp.start(a.cut, cat(a.ds ? cat(spec, seqs) : seqs, { "--pp-lanes", std::to_string(a.lanes) }), env));
        const std::vector<std::vector<int32_t>> got = conversations(pp.port, true);
        const double hit = metric(get(pp.port, "/metrics"), "radiance:attn_cached_tokens_total");
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        const auto& ref = refs[a.ds ? 1 : 0];
        REQUIRE_EQ(got.size(), ref.size());
        int differ = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] == ref[i]) continue;
            ++differ;
            size_t j = 0;
            while (j < got[i].size() && j < ref[i].size() && got[i][j] == ref[i][j]) ++j;
            fprintf(stderr, "    %s session %zu turn %zu: %zu tokens vs one process's %zu, the first difference at token %zu\n", a.name, i / 3, i % 3,
                    got[i].size(), ref[i].size(), j);
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
        if (const char* dd = std::getenv("PP_E2E_PROD_LOGS")) {
            const std::string tag = std::string(dd) + "/conv-" + std::to_string(a.lanes) + "-" + a.cut + (a.ds ? "-ds" : "") + (a.best ? "-best" : "");
            tiny::write_text(tag + "-leader.log", llog);
            tiny::write_text(tag + "-follower.log", flog);
        }
        fprintf(stderr, "    CONV %-34s W(%s): %d of %zu turns differ from one process; attention-cached prompt tokens %.0f (one process %.0f); "
                        "KV-copy checks %lld, %lld differ; %zu E lines\n",
                a.name, a.cut, differ, got.size(), hit, hits[a.ds ? 1 : 0], checks, kdiff, elines);
        CHECK_EQ(differ, 0);
        CHECK_EQ(hit, hits[a.ds ? 1 : 0]);
        CHECK_EQ(elines, (size_t)0);
        if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
        if (differ || elines)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
    }
}

/* tp8 loop D54c: SUBAGENTS -- requests that share a long COLD prefix (Claude Code's system prompt + tools) arriving at once, as a
 * session's parallel subagents do: six at once over a 700-byte common prefix nobody computed yet (the lanes may admit them side by
 * side, each prefilling the prefix or waiting on another's blocks), then four more 150 ms later while the first wave decodes (a
 * prefix hit over blocks that may still be in flight in another lane); greedy and seeded, every third streamed. Each request's
 * tokens = one process's for that request ALONE (and one process's at once = alone), at 2 lanes W(0,2), 3 lanes W(1,3), BEST's
 * shape (KV copy checked) and the drafted fixture at BEST's shape. */
namespace {
json subagent_body(int k) {
    std::vector<int32_t> p = prompt_ids(300, 700);
    const std::vector<int32_t> own = prompt_ids(310 + (uint64_t)k, 30 + 7 * (size_t)k);
    p.insert(p.end(), own.begin(), own.end());
    json b = { { "prompt", p }, { "n_predict", 24 }, { "ignore_eos", true }, { "return_tokens", true }, { "temperature", 0.0 } };
    if (k % 2) { b["temperature"] = 0.8; b["seed"] = 3000 + k; }
    if (k % 3 == 0) b["stream"] = true;
    return b;
}
std::vector<std::vector<int32_t>> subagents(int port, bool together) {
    std::vector<Reply> r(10);
    if (together) {
        std::vector<std::future<Reply>> f;
        for (int k = 0; k < 6; ++k) f.push_back(std::async(std::launch::async, [port, k] { return ask(port, subagent_body(k)); }));
        const char* dl = std::getenv("PP_E2E_SUB_DELAY_MS");   /* a debugging aid: the second wave's delay (default 150 ms) */
        std::this_thread::sleep_for(std::chrono::milliseconds(dl && *dl ? std::atoi(dl) : 150));
        for (int k = 6; k < 10; ++k) f.push_back(std::async(std::launch::async, [port, k] { return ask(port, subagent_body(k)); }));
        for (int k = 0; k < 10; ++k) r[(size_t)k] = f[(size_t)k].get();
    } else {
        for (int k = 0; k < 10; ++k) r[(size_t)k] = ask(port, subagent_body(k));
    }
    std::vector<std::vector<int32_t>> out;
    for (int k = 0; k < 10; ++k) {
        if (!r[(size_t)k].why.empty()) fprintf(stderr, "    subagent %d: %s\n", k, r[(size_t)k].why.c_str());
        out.push_back(r[(size_t)k].why.empty() && r[(size_t)k].tok.size() == 1 ? r[(size_t)k].tok[0] : std::vector<int32_t>{});
    }
    return out;
}
}  /* namespace */

TEST(subagents_sharing_a_cold_prefix_at_once_serve_one_process_tokens) {
    REQUIRE(world().ok);
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    const std::vector<std::string> seqs = { "--max-num-seqs", "12" };
    std::map<int, std::vector<std::vector<int32_t>>> refs;
    for (int ds = 0; ds < 2; ++ds) {
        std::vector<std::vector<int32_t>> at_once;
        double hit = -1;
        for (int pass = 0; pass < 2; ++pass) {   /* a fresh start each: alone, then at once */
            Serving one;
            if (ds) one.model = worldds().llama_rad;
            REQUIRE(one.start("", ds ? cat(spec, seqs) : seqs));
            if (pass == 0) refs[ds] = subagents(one.port, false);
            else {
                at_once = subagents(one.port, true);
                std::this_thread::sleep_for(std::chrono::milliseconds(100));   /* the idle publish of the metrics */
                hit = metric(get(one.port, "/metrics"), "radiance:attn_cached_tokens_total");
            }
            kill(one.lead.child.pid, SIGTERM);
            CHECK_EQ(one.lead.finish(60), 0);
        }
        int empty = 0;
        for (const auto& a : refs[ds]) empty += a.empty();
        fprintf(stderr, "    one process (%s): 10 subagents alone %s at once; %d empty; at once: attention-cached prompt tokens %.0f\n",
                ds ? "drafted" : "plain", at_once == refs[ds] ? "=" : "!=", empty, hit);
        CHECK(at_once == refs[ds]);
        CHECK_EQ(empty, 0);
    }
    struct Arm { const char* name; const char* cut; int lanes; bool best, ds, kv; };
    for (const Arm a : { Arm{ "1 lane", "0,2", 1, false, false, false }, Arm{ "2 lanes", "0,2", 2, false, false, false },
                         Arm{ "3 lanes, wrap-around", "1,3", 3, false, false, true }, Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true, false, true },
                         Arm{ "drafted, BEST's shape 4 lanes BG 2", "1,3", 4, true, true, true } }) {
        if (const char* only = std::getenv("PP_E2E_SUB_ARM"); only && !std::strstr(a.name, only)) continue;   /* a debugging aid */
        std::vector<std::string> env = kSplitEnv;
        if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        if (const char* xe = std::getenv("PP_E2E_SUB_ENV"); xe && *xe) {   /* a debugging aid: more env, space-separated */
            std::istringstream is(xe);
            for (std::string w; is >> w;) env.push_back(w);
        }
        Serving pp;
        if (a.ds) pp.model = worldds().llama_rad;
        REQUIRE(pp.start(a.cut, cat(a.ds ? cat(spec, seqs) : seqs, { "--pp-lanes", std::to_string(a.lanes) }), env));
        const std::vector<std::vector<int32_t>> got = subagents(pp.port, true);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));   /* every lane's idle publish of its metrics */
        const double hit = metric(get(pp.port, "/metrics"), "radiance:attn_cached_tokens_total");
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        const auto& ref = refs[a.ds ? 1 : 0];
        REQUIRE_EQ(got.size(), ref.size());
        int differ = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] == ref[i]) continue;
            ++differ;
            size_t j = 0;
            while (j < got[i].size() && j < ref[i].size() && got[i][j] == ref[i][j]) ++j;
            fprintf(stderr, "    %s subagent %zu: %zu tokens vs one process's %zu, the first difference at token %zu\n", a.name, i, got[i].size(),
                    ref[i].size(), j);
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
        if (const char* dd = std::getenv("PP_E2E_PROD_LOGS")) {
            const std::string tag = std::string(dd) + "/sub-" + std::to_string(a.lanes) + "-" + a.cut + (a.ds ? "-ds" : "") + (a.best ? "-best" : "");
            tiny::write_text(tag + "-leader.log", llog);
            tiny::write_text(tag + "-follower.log", flog);
        }
        fprintf(stderr, "    SUB %-34s W(%s): %d of %zu subagents differ from one process alone; attention-cached prompt tokens %.0f; KV-copy "
                        "checks %lld, %lld differ; %zu E lines\n",
                a.name, a.cut, differ, got.size(), hit, checks, kdiff, elines);
        CHECK_EQ(differ, 0);
        CHECK_EQ(elines, (size_t)0);
        if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
        if (differ || elines)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
    }
}

/* tp8 loop D55 (RADIANCE_SCHED_PUB_PROMPT=1): a prompt published into the prefix cache when its last chunk commits, not only
 * at its close. A long streamed request A over a 500-byte head; once its first token is out (its prompt computed, 400 tokens
 * still to decode) three siblings over the same head arrive at once. Off (today): A is running, so its blocks are not in the
 * cache and every sibling computes the head again (0 attention-cached tokens); on: every sibling hits A's head. Each request's
 * tokens = one process's for it alone, on and off, in one process, at 2 lanes W(0,2), 3 lanes W(1,3) and BEST's shape (the
 * llama KV copy checked: a sibling's pass reads blocks A's passes wrote on the follower) and the drafted fixture at BEST's
 * shape; both nodes exit 0, no E line. */
namespace {
json sibling_body(int k) {
    std::vector<int32_t> p = prompt_ids(400, 500);
    const std::vector<int32_t> own = prompt_ids(410 + (uint64_t)k, 30 + 11 * (size_t)k);
    p.insert(p.end(), own.begin(), own.end());
    json b = { { "prompt", p }, { "n_predict", k == 0 ? 400 : 24 }, { "ignore_eos", true }, { "return_tokens", true },
               { "temperature", 0.0 } };
    if (k == 2) { b["temperature"] = 0.8; b["seed"] = 4002; }
    if (k == 0) b["stream"] = true;
    return b;
}
/* A streamed and read up to its first event, B / C / D at once, then the rest of A; the tokens in request order. */
std::vector<std::vector<int32_t>> siblings(int port, bool alone) {
    std::vector<std::vector<int32_t>> out(4);
    if (alone) {
        for (int k = 0; k < 4; ++k) {
            const Reply r = ask(port, sibling_body(k));
            if (!r.why.empty()) fprintf(stderr, "    sibling %d alone: %s\n", k, r.why.c_str());
            if (r.tok.size() == 1) out[(size_t)k] = r.tok[0];
        }
        return out;
    }
    Call a;
    if (!a.send(port, "/completion", sibling_body(0).dump())) return out;
    std::string raw;
    char buf[16384];
    for (;;) {   /* the first event: the prompt is computed (its first token is out) */
        const ssize_t n = ::recv(a.fd, buf, sizeof buf, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        raw.append(buf, (size_t)n);
        const size_t h = raw.find("\r\n\r\n");
        if (h != std::string::npos && raw.find("data: ", h) != std::string::npos) break;
    }
    std::vector<std::future<Reply>> f;
    for (int k = 1; k < 4; ++k) f.push_back(std::async(std::launch::async, [port, k] { return ask(port, sibling_body(k)); }));
    for (int k = 1; k < 4; ++k) {
        const Reply r = f[(size_t)k - 1].get();
        if (!r.why.empty()) fprintf(stderr, "    sibling %d: %s\n", k, r.why.c_str());
        if (r.tok.size() == 1) out[(size_t)k] = r.tok[0];
    }
    for (;;) {
        const ssize_t n = ::recv(a.fd, buf, sizeof buf, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        raw.append(buf, (size_t)n);
    }
    /* de-chunk and assemble A's events as ask() does */
    const size_t h = raw.find("\r\n\r\n");
    if (h == std::string::npos) return out;
    std::string b = raw.substr(h + 4), d;
    for (size_t at = 0;;) {
        const size_t eol = b.find("\r\n", at);
        if (eol == std::string::npos) break;
        const size_t len = std::strtoul(b.c_str() + at, nullptr, 16);
        if (len == 0 || eol + 2 + len > b.size()) break;
        d += b.substr(eol + 2, len);
        at = eol + 2 + len + 2;
    }
    for (size_t at = 0; (at = d.find("data: ", at)) != std::string::npos;) {
        const size_t e = d.find("\n", at);
        const json j = json::parse(d.substr(at + 6, e == std::string::npos ? std::string::npos : e - at - 6), nullptr, false);
        at = e == std::string::npos ? d.size() : e;
        if (j.is_object() && !j.value("stop", false))
            for (int32_t t : j.value("tokens", std::vector<int32_t>{})) out[0].push_back(t);
    }
    return out;
}
}  /* namespace */

TEST(d55_a_prompt_published_at_its_last_chunk_serves_its_siblings_one_process_tokens) {
    REQUIRE(world().ok);
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    const std::vector<std::string> seqs = { "--max-num-seqs", "8" };
    std::map<int, std::vector<std::vector<int32_t>>> refs;
    for (int ds = 0; ds < 2; ++ds) {
        Serving one;
        if (ds) one.model = worldds().llama_rad;
        REQUIRE(one.start("", ds ? cat(spec, seqs) : seqs));
        refs[ds] = siblings(one.port, true);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
        for (const auto& t : refs[ds]) CHECK(!t.empty());
    }
    struct Arm { const char* name; const char* cut; int lanes; bool best, ds, kv; };
    int armed = 0;
    for (const Arm a : { Arm{ "one process", "", 0, false, false, false }, Arm{ "2 lanes", "0,2", 2, false, false, false },
                         Arm{ "3 lanes, wrap-around", "1,3", 3, false, false, true }, Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true, false, true },
                         Arm{ "drafted, one process", "", 0, false, true, false },
                         Arm{ "drafted, BEST's shape 4 lanes BG 2", "1,3", 4, true, true, true } }) {
        for (int on = 0; on < 2; ++on) {
            std::vector<std::string> env = a.lanes ? kSplitEnv : std::vector<std::string>{};
            if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
            if (a.best) env = cat(env, kBest);
            if (on) env.push_back("RADIANCE_SCHED_PUB_PROMPT=1");
            Serving pp;
            if (a.ds) pp.model = worldds().llama_rad;
            std::vector<std::string> ex = a.ds ? cat(spec, seqs) : seqs;
            if (a.lanes) ex = cat(ex, { "--pp-lanes", std::to_string(a.lanes) });
            REQUIRE(pp.start(a.cut, ex, env));
            /* twice, the prefix cache reset in between: the second set runs in recycled request slots (SchedReq), which must
             * publish again (a slot's flag from its last tenant once kept them from it) */
            const std::vector<std::vector<int32_t>> got = siblings(pp.port, false);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));   /* every lane's idle publish of its metrics */
            const double hit1 = metric(get(pp.port, "/metrics"), "radiance:attn_cached_tokens_total");
            {
                Call rs;
                std::string rb;
                CHECK(rs.send(pp.port, "/reset_prefix_cache", "") && rs.read(&rb) == 200);
            }
            const std::vector<std::vector<int32_t>> again = siblings(pp.port, false);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const double hit = metric(get(pp.port, "/metrics"), "radiance:attn_cached_tokens_total") - hit1;
            CHECK(again == got);
            kill(pp.lead.child.pid, SIGTERM);
            CHECK_EQ(pp.lead.finish(60), 0);
            if (a.lanes) CHECK_EQ(pp.fol.finish(30), 0);
            const std::string llog = pp.lead.output(), flog = pp.fol.output();
            const auto& ref = refs[a.ds ? 1 : 0];
            int differ = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                if (got[i] == ref[i]) continue;
                ++differ;
                size_t j = 0;
                while (j < got[i].size() && j < ref[i].size() && got[i][j] == ref[i][j]) ++j;
                fprintf(stderr, "    %s D55 %s sibling %zu: %zu tokens vs one process alone %zu, the first difference at token %zu\n", a.name,
                        on ? "on" : "off", i, got[i].size(), ref[i].size(), j);
            }
            long long checks = -1, kdiff = -1;
            if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
                if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                    (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
            const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
            const bool said = llog.find("RADIANCE_SCHED_PUB_PROMPT=1 (tp8 loop D55)") != std::string::npos;
            fprintf(stderr, "    D55 %-34s %s: %d of 4 differ from one process alone (the second set %s); attention-cached prompt tokens %.0f / "
                            "%.0f (first / second set); KV-copy checks %lld, %lld differ; %zu E lines%s\n",
                    a.name, on ? "on " : "off", differ, again == got ? "the same" : "DIFFERENT", hit1, hit, checks, kdiff, elines,
                    on && !said ? "; the start line is MISSING" : "");
            CHECK_EQ(differ, 0);
            CHECK_EQ(elines, (size_t)0);
            CHECK_EQ(said, on == 1);
            if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
            if (on) { CHECK(hit1 >= 3 * 448); CHECK(hit >= 3 * 448); }   /* each sibling at least the head's whole 64-token chunks below 500 */
            else { CHECK_EQ(hit1, 0.0); CHECK_EQ(hit, 0.0); }
            if (on && hit1 > 0 && hit > 0) ++armed;
            if (differ || elines)
                fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        }
    }
    CHECK_EQ(armed, 6);
}

/* tp8 loop D55b: siblings that arrive at the SAME moment. Four prompts over one 500-byte head sent at once (no wait for a first
 * token): every lane admits its own before any prompt completes, so D55 alone cannot help (the head is computed four times);
 * RADIANCE_SCHED_PUB_HOLD_MS holds a fresh prompt whose head a running prompt is computing, and RADIANCE_SCHED_PUB_PROMPT=2
 * publishes that prompt chunk by chunk. Each request's tokens = one process's for it alone in every arm; cached tokens: off and
 * D55 alone ~0 at 2 / 3 / 4 lanes, with the hold 3 x the head's blocks (1,488); a hold never past its bound (a 1 ms bound is
 * printed: no request waits for it). */
namespace {
std::vector<std::vector<int32_t>> four_at_once(int port) {
    std::vector<std::future<Reply>> f;
    for (int k = 0; k < 4; ++k)
        f.push_back(std::async(std::launch::async, [port, k] {
            json b = sibling_body(k);
            b["n_predict"] = 32;
            b.erase("stream");
            return ask(port, b);
        }));
    std::vector<std::vector<int32_t>> out;
    for (int k = 0; k < 4; ++k) {
        const Reply r = f[(size_t)k].get();
        if (!r.why.empty()) fprintf(stderr, "    at once %d: %s\n", k, r.why.c_str());
        out.push_back(r.tok.size() == 1 ? r.tok[0] : std::vector<int32_t>{});
    }
    return out;
}
}  /* namespace */

TEST(d55b_siblings_at_the_same_moment_wait_for_the_head_and_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    const std::vector<std::string> seqs = { "--max-num-seqs", "8" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", seqs));
        for (int k = 0; k < 4; ++k) {
            json b = sibling_body(k);
            b["n_predict"] = 32;
            b.erase("stream");
            const Reply r = ask(one.port, b);
            ref.push_back(r.tok.size() == 1 ? r.tok[0] : std::vector<int32_t>{});
            CHECK(!ref.back().empty());
        }
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Form { const char* name; std::vector<std::string> env; bool hits; };
    const std::vector<Form> forms = { { "off", {}, false }, { "D55 (=1)", { "RADIANCE_SCHED_PUB_PROMPT=1" }, false },
                                      { "=1 + hold 5000 ms", { "RADIANCE_SCHED_PUB_PROMPT=1", "RADIANCE_SCHED_PUB_HOLD_MS=5000" }, true },
                                      { "=2 + hold 5000 ms", { "RADIANCE_SCHED_PUB_PROMPT=2", "RADIANCE_SCHED_PUB_HOLD_MS=5000" }, true },
                                      { "=2 + hold 1 ms (bound)", { "RADIANCE_SCHED_PUB_PROMPT=2", "RADIANCE_SCHED_PUB_HOLD_MS=1" }, false } };
    struct Arm { const char* name; const char* cut; int lanes; bool best, kv; };
    for (const Arm a : { Arm{ "one process", "", 0, false, false }, Arm{ "2 lanes", "0,2", 2, false, false },
                         Arm{ "3 lanes, wrap-around", "1,3", 3, false, true }, Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true, true } }) {
        for (const Form& fm : forms) {
            std::vector<std::string> env = a.lanes ? kSplitEnv : std::vector<std::string>{};
            if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
            if (a.best) env = cat(env, kBest);
            env = cat(env, fm.env);
            Serving pp;
            std::vector<std::string> ex = seqs;
            if (a.lanes) ex = cat(ex, { "--pp-lanes", std::to_string(a.lanes) });
            REQUIRE(pp.start(a.cut, ex, env));
            const auto t0 = std::chrono::steady_clock::now();
            const std::vector<std::vector<int32_t>> got = four_at_once(pp.port);
            const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::this_thread::sleep_for(std::chrono::milliseconds(100));   /* every lane's idle publish of its metrics */
            const double hit = metric(get(pp.port, "/metrics"), "radiance:attn_cached_tokens_total");
            kill(pp.lead.child.pid, SIGTERM);
            CHECK_EQ(pp.lead.finish(60), 0);
            if (a.lanes) CHECK_EQ(pp.fol.finish(30), 0);
            const std::string llog = pp.lead.output(), flog = pp.fol.output();
            int differ = 0;
            for (size_t i = 0; i < got.size(); ++i) differ += got[i] != ref[i];
            long long checks = -1, kdiff = -1;
            if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
                if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                    (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
            const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
            fprintf(stderr, "    D55b %-28s %-24s: %d of 4 differ from one process alone; attention-cached prompt tokens %.0f; wall %.2f s; KV-copy "
                            "checks %lld, %lld differ; %zu E lines\n",
                    a.name, fm.name, differ, hit, wall, checks, kdiff, elines);
            CHECK_EQ(differ, 0);
            CHECK_EQ(elines, (size_t)0);
            if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
            if (fm.hits) CHECK(hit >= 3 * 448);
            if (differ || elines)
                fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        }
    }
}

/* tp8 loop D56: LONG PROMPTS OVER THE POOL'S FREE SHARE BESIDE DECODERS, through the pipeline. Production (Claude Code sessions
 * of 100k+ tokens, 32 of them over the pair's 4.3 M-token pool) brings a long prompt while running sequences hold most of the
 * pool: admission must wait or preempt, and every lane schedules over ONE shared pool while each lane's admission rule
 * (fresh_prefill_can_fit / preempted_can_prefill) counts its own running sequences. Four decoders (prompts 200-290 tokens,
 * 360-390 to decode) at once, then -- while they decode -- three long prompts at once (two siblings over one 900-token head,
 * one alone, 1,160-1,500 tokens), then two short ones alone; a pool found as the preemption case's (the smallest device size
 * whose pool holds >= kLongLo tokens: each request alone fits, all at once ~6,900 do not). Every request's greedy tokens = one
 * process's on the default pool, in one process at the small pool, at 2 lanes W(0,2), 3 lanes W(1,3) and BEST's shape (the
 * llama KV copy checked), each with and without START F's publishing envs (RADIANCE_SCHED_PUB_PROMPT=2 +
 * RADIANCE_SCHED_PUB_HOLD_MS=5000: a held sibling and chunk-by-chunk entries under KV pressure); every request answered (200),
 * within kLongWallS; both nodes exit 0, no E line, the KV-copy check 0 differ. Printed per arm: pool, preemptions, wall,
 * attention-cached tokens -- the lanes' preemption count against one process's at its small pool is the thrash reading. tp8 loop D57:
 * + a form in every arm with the morning candidate's scheduler levers together (room + pub2 + hold + RADIANCE_SCHED_SRF=2), the same checks. */
namespace {
constexpr long long kLongLo = 2000, kLongHi = 4200;
constexpr double kLongWallS = 240;
std::vector<std::string> long_shape(int lanes) {
    std::vector<std::string> a = { "--max-num-seqs", "8", "--max-model-len", "2048" };
    if (lanes > 0) a = cat(a, { "--pp-lanes", std::to_string(lanes) });
    return a;
}
std::vector<int32_t> long_prompt(int k) {
    if (k == 2) return prompt_ids(560, 1500);
    std::vector<int32_t> p = prompt_ids(550, 900);
    const std::vector<int32_t> own = prompt_ids(551 + (uint64_t)k, 260 + 140 * (size_t)k);
    p.insert(p.end(), own.begin(), own.end());
    return p;
}
struct LongRun { std::vector<std::vector<int32_t>> tok; std::vector<int> status; double wall = 0; };
LongRun long_set(int port) {
    LongRun out;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::future<std::pair<int, std::vector<int32_t>>>> f;
    for (uint64_t k = 0; k < 4; ++k)
        f.push_back(std::async(std::launch::async, [port, k] {
            int st = -1;
            std::vector<int32_t> t = complete(port, prompt_ids(501 + k, 200 + 30 * k), 360 + 10 * (int)k, &st);
            return std::make_pair(st, t);
        }));
    std::this_thread::sleep_for(std::chrono::milliseconds(400));   /* the decoders' prompts are in; they decode */
    for (int k = 0; k < 3; ++k)
        f.push_back(std::async(std::launch::async, [port, k] {
            int st = -1;
            std::vector<int32_t> t = complete(port, long_prompt(k), 24 + 4 * k, &st);
            return std::make_pair(st, t);
        }));
    for (auto& x : f) {
        auto r = x.get();
        out.status.push_back(r.first);
        out.tok.push_back(std::move(r.second));
    }
    for (uint64_t s : { 571, 572 }) {
        int st = -1;
        out.tok.push_back(complete(port, prompt_ids(s, 120), 30, &st));
        out.status.push_back(st);
    }
    out.wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}
}  /* namespace */

TEST(d56_long_prompts_over_the_pools_free_share_beside_decoders_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    const std::vector<std::string> kPub = { "RADIANCE_SCHED_PUB_PROMPT=2", "RADIANCE_SCHED_PUB_HOLD_MS=5000" };
    LongRun ref;
    {
        Serving one;
        REQUIRE(one.start("", long_shape(0)));
        ref = long_set(one.port);
        const double pre = metric(get(one.port, "/metrics"), "vllm:num_preemptions_total");
        fprintf(stderr, "    D56 reference: one process, pool %lld tokens, %.0f preemption(s), wall %.2f s\n", pool_in(one.lead.output()), pre,
                ref.wall);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
        for (size_t i = 0; i < ref.tok.size(); ++i) { CHECK_EQ(ref.status[i], 200); CHECK(!ref.tok[i].empty()); }
    }
    struct Arm { const char* name; const char* cut; int lanes; bool best, kv; };
    const char* only = std::getenv("PP_E2E_D56_ARM");   /* a debugging aid: the arms whose name holds this text */
    long long pre_all = 0, pre_form[6] = { 0, 0, 0, 0, 0, 0 };
    for (const Arm a : { Arm{ "one process", "", 0, false, false }, Arm{ "2 lanes", "0,2", 2, false, false },
                         Arm{ "3 lanes, wrap-around", "1,3", 3, false, true }, Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true, true } }) {
        if (only && !std::strstr(a.name, only)) continue;
        std::vector<std::string> env = a.lanes ? kSplitEnv : std::vector<std::string>{};
        if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        const std::vector<std::string> ex = long_shape(a.lanes);
        auto pool_at = [&](int mib) -> long long {
            Serving pr;
            if (!pr.start(a.cut, ex, cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib) }))) return -1;
            const long long p = pool_in(pr.lead.output());
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            if (a.lanes) pr.fol.finish(30);
            return p;
        };
        int lo = 64, hi = 512;
        long long plo = pool_at(lo), phi = pool_at(hi);
        if (!(plo < kLongLo && phi >= kLongLo))
            fprintf(stderr, "    D56 %s: pools %lld / %lld tokens at %d / %d MiB do not bracket %lld\n", a.name, plo, phi, lo, hi, kLongLo);
        REQUIRE(plo < kLongLo && phi >= kLongLo);
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            const long long p = pool_at(m);
            if (p >= kLongLo) { hi = m; phi = p; } else { lo = m; plo = p; }
        }
        if (phi >= kLongHi) fprintf(stderr, "    D56 %s: the smallest pool >= %lld is %lld tokens (%d MiB)\n", a.name, kLongLo, phi, hi);
        REQUIRE(phi < kLongHi);
        /* form 4 (lane arms): fn4 sched_lane_room 1 POSTed in process on a start without the env (the card A/B's form); form 5 (tp8 loop
         * D57, every arm): the morning candidate's scheduler levers together -- room + pub2 + hold + RADIANCE_SCHED_SRF=2 */
        for (int form = 0; form < 6; ++form) {
            if (form == 4 && !a.lanes) continue;
            const bool posted = form == 4, all = form == 5, pub = ((form & 1) && !posted) || all, room = ((form & 2) && !posted) || all;
            std::vector<std::string> fenv = env;
            if (pub) fenv = cat(fenv, kPub);
            if (room) fenv.push_back("RADIANCE_SCHED_LANE_ROOM=1");
            if (all) fenv.push_back("RADIANCE_SCHED_SRF=2");
            const char* fname = form == 0 ? "default  " : form == 1 ? "pub2+hold" : form == 2 ? "lane-room" : form == 3 ? "room+pub " :
                                form == 4 ? "posted 1 " : "all+srf2 ";
            Serving pp;
            REQUIRE(pp.start(a.cut, ex, cat(fenv, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(hi) })));
            if (posted) {
                std::string out;
                Call c;
                const int st = c.send(pp.port, "/admin/fn4", json{ { "sched_lane_room", 1 } }.dump()) ? c.read(&out) : -1;
                CHECK_EQ(st, 200);
                if (st != 200) fprintf(stderr, "    POST sched_lane_room 1: %d %s\n", st, out.c_str());
                CHECK(!complete(pp.port, prompt_ids(7, 12), 4).empty());   /* applied at the next step's release */
                CHECK(get(pp.port, "/admin/fn4").find("\"sched_lane_room\": 1") != std::string::npos);
            }
            const LongRun got = long_set(pp.port);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));   /* every lane's idle publish of its metrics */
            const std::string mt = get(pp.port, "/metrics");
            const double pre = metric(mt, "vllm:num_preemptions_total"), hit = metric(mt, "radiance:attn_cached_tokens_total");
            kill(pp.lead.child.pid, SIGTERM);
            CHECK_EQ(pp.lead.finish(60), 0);
            if (a.lanes) CHECK_EQ(pp.fol.finish(30), 0);
            const std::string llog = pp.lead.output(), flog = pp.fol.output();
            REQUIRE_EQ(got.tok.size(), ref.tok.size());
            int differ = 0, failed = 0;
            for (size_t i = 0; i < ref.tok.size(); ++i) {
                if (got.status[i] != 200 || got.tok[i].empty()) {
                    ++failed;
                    fprintf(stderr, "    D56 %s %s request %zu: HTTP %d, %zu tokens\n", a.name, fname, i, got.status[i],
                            got.tok[i].size());
                    continue;
                }
                if (got.tok[i] == ref.tok[i]) continue;
                ++differ;
                size_t j = 0;
                while (j < ref.tok[i].size() && j < got.tok[i].size() && ref.tok[i][j] == got.tok[i][j]) ++j;
                fprintf(stderr, "    D56 %s %s request %zu: %zu tokens vs one process's %zu, the first difference at token %zu\n", a.name,
                        fname, i, got.tok[i].size(), ref.tok[i].size(), j);
            }
            long long checks = -1, kdiff = -1;
            if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
                if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                    (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
            const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
            if (const char* dd = std::getenv("PP_E2E_D56_LOGS")) {
                const std::string base = std::string(dd) + "/" + std::to_string(a.lanes) + "-f" + std::to_string(form);
                tiny::write_text(base + "-leader.log", llog);
                if (a.lanes) tiny::write_text(base + "-follower.log", flog);
            }
            fprintf(stderr, "    D56 %-26s %s: pool %lld tokens (%d MiB), %.0f preemption(s), wall %.2f s, attention-cached %.0f; %d of %zu "
                            "differ, %d failed; KV-copy checks %lld, %lld differ; %zu E lines\n",
                    a.name, fname, pool_in(llog), hi, pre, got.wall, hit, differ, ref.tok.size(), failed, checks, kdiff, elines);
            const bool said = llog.find("RADIANCE_SCHED_LANE_ROOM=1 (tp8 loop D56)") != std::string::npos;
            CHECK_EQ(said, room);
            /* the POSTed switch names itself once, with the preemptions before it (an in-process A/B's per-arm reading) */
            CHECK_EQ(llog.find("fn4 sched_lane_room 1 from here (was 0; tp8 loop D56)") != std::string::npos, posted);
            pre_form[form] += pre > 0 && a.lanes ? (long long)pre : 0;
            CHECK_EQ(differ, 0);
            CHECK_EQ(failed, 0);
            CHECK_EQ(elines, (size_t)0);
            if (form == 0) CHECK(pre > 0);   /* the set reaches the pool (the other forms may avoid it) */
            CHECK(got.wall < kLongWallS);
            if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
            if (differ || failed || elines)
                fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
            pre_all += pre > 0 ? (long long)pre : 0;
        }
    }
    fprintf(stderr, "    D56 preemptions, all arms: %lld; the lane arms by form: default %lld, pub2+hold %lld, lane-room %lld, room+pub %lld, "
                    "posted 1 %lld, all+srf2 %lld\n", pre_all, pre_form[0], pre_form[1], pre_form[2], pre_form[3], pre_form[4], pre_form[5]);
    /* the lever's own quantity, over the three lane arms: four runs read default + pub 13 / 19 / 27 vs lane-room + room+pub 6 / 8 / 7 */
    if (!only) {
        CHECK(pre_form[2] + pre_form[3] < pre_form[0] + pre_form[1]);
        CHECK(pre_form[4] < pre_form[0]);   /* the switch POSTed in process acts as the start env does */
    }
}

/* tp8 loop D56b: the same long-prompt set under KV pressure on the DSpark-DRAFTED fixture (D38a's WorldDs, 3 speculative tokens):
 * BEST drafts, and a preemption by recompute through the lanes then also drops and rebuilds a drafter's state (its KV group is
 * the same pool's) while other lanes' drafted sequences run. Every request's greedy tokens = the drafted one process's on the
 * default pool (= the plain tokens: drafts are verified), in one process at the small pool, 2 lanes W(0,2), 3 lanes W(1,3) and
 * BEST's shape (the KV copy checked), each with RADIANCE_SCHED_LANE_ROOM unset and =1; drafts proposed and accepted in every arm;
 * all answered, KV-copy 0 differ, 0 E lines. */
TEST(d56b_long_prompts_over_the_pool_with_a_drafter_serve_one_process_tokens) {
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    LongRun ref;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", cat(spec, long_shape(0))));
        ref = long_set(one.port);
        fprintf(stderr, "    D56b reference: drafted one process, pool %lld tokens, wall %.2f s\n", pool_in(one.lead.output()), ref.wall);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
        for (size_t i = 0; i < ref.tok.size(); ++i) { CHECK_EQ(ref.status[i], 200); CHECK(!ref.tok[i].empty()); }
    }
    struct Arm { const char* name; const char* cut; int lanes; bool best, kv; };
    const char* only = std::getenv("PP_E2E_D56_ARM");
    long long pre_form[2] = { 0, 0 };
    for (const Arm a : { Arm{ "one process", "", 0, false, false }, Arm{ "2 lanes", "0,2", 2, false, false },
                         Arm{ "3 lanes, wrap-around", "1,3", 3, false, true }, Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true, true } }) {
        if (only && !std::strstr(a.name, only)) continue;
        std::vector<std::string> env = a.lanes ? kSplitEnv : std::vector<std::string>{};
        if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        const std::vector<std::string> ex = cat(spec, long_shape(a.lanes));
        auto pool_at = [&](int mib) -> long long {
            Serving pr;
            pr.model = worldds().llama_rad;
            if (!pr.start(a.cut, ex, cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib) }))) return -1;
            const long long p = pool_in(pr.lead.output());
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            if (a.lanes) pr.fol.finish(30);
            return p;
        };
        int lo = 64, hi = 512;
        long long plo = pool_at(lo), phi = pool_at(hi);
        if (!(plo < kLongLo && phi >= kLongLo))
            fprintf(stderr, "    D56b %s: pools %lld / %lld tokens at %d / %d MiB do not bracket %lld\n", a.name, plo, phi, lo, hi, kLongLo);
        REQUIRE(plo < kLongLo && phi >= kLongLo);
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            const long long p = pool_at(m);
            if (p >= kLongLo) { hi = m; phi = p; } else { lo = m; plo = p; }
        }
        if (phi >= kLongHi) fprintf(stderr, "    D56b %s: the smallest pool >= %lld is %lld tokens (%d MiB)\n", a.name, kLongLo, phi, hi);
        REQUIRE(phi < kLongHi);
        for (int room = 0; room < 2; ++room) {
            Serving pp;
            pp.model = worldds().llama_rad;
            std::vector<std::string> fenv = env;
            if (room) fenv.push_back("RADIANCE_SCHED_LANE_ROOM=1");
            REQUIRE(pp.start(a.cut, ex, cat(fenv, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(hi) })));
            const LongRun got = long_set(pp.port);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const std::string mt = get(pp.port, "/metrics");
            const double pre = metric(mt, "vllm:num_preemptions_total"), dr = metric(mt, "radiance:draft_tokens_total"),
                         acc = metric(mt, "radiance:draft_accepted_total");
            kill(pp.lead.child.pid, SIGTERM);
            CHECK_EQ(pp.lead.finish(60), 0);
            if (a.lanes) CHECK_EQ(pp.fol.finish(30), 0);
            const std::string llog = pp.lead.output(), flog = pp.fol.output();
            REQUIRE_EQ(got.tok.size(), ref.tok.size());
            int differ = 0, failed = 0;
            for (size_t i = 0; i < ref.tok.size(); ++i) {
                if (got.status[i] != 200 || got.tok[i].empty()) { ++failed; continue; }
                if (got.tok[i] == ref.tok[i]) continue;
                ++differ;
                size_t j = 0;
                while (j < ref.tok[i].size() && j < got.tok[i].size() && ref.tok[i][j] == got.tok[i][j]) ++j;
                fprintf(stderr, "    D56b %s room %d request %zu: %zu tokens vs one process's %zu, the first difference at token %zu\n",
                        a.name, room, i, got.tok[i].size(), ref.tok[i].size(), j);
            }
            long long checks = -1, kdiff = -1;
            if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
                if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                    (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
            const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
            fprintf(stderr, "    D56b %-26s %s: pool %lld tokens (%d MiB), %.0f preemption(s), wall %.2f s, drafted %.0f / accepted %.0f; %d of "
                            "%zu differ, %d failed; KV-copy checks %lld, %lld differ; %zu E lines\n",
                    a.name, room ? "lane-room" : "default  ", pool_in(llog), hi, pre, got.wall, dr, acc, differ, ref.tok.size(), failed,
                    checks, kdiff, elines);
            CHECK_EQ(differ, 0);
            CHECK_EQ(failed, 0);
            CHECK_EQ(elines, (size_t)0);
            CHECK(got.wall < kLongWallS);
            CHECK(dr > 0);
            CHECK(acc > 0);
            if (!room) CHECK(pre > 0);
            if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
            if (differ || failed || elines)
                fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
            if (a.lanes) pre_form[room] += pre > 0 ? (long long)pre : 0;
        }
    }
    fprintf(stderr, "    D56b lane-arm preemptions: default %lld, lane-room %lld\n", pre_form[0], pre_form[1]);
    /* the lever's own quantity, not above the default's (four runs read 10 / 12 / 10 / 6 vs 4 / 4 / 3 / 4: the drafted set's margin
     * is narrower than the plain one's, so this case does not demand a strict drop; sched_test's d56 case is the strict control) */
    if (!only) CHECK(pre_form[1] <= pre_form[0]);
}

/* tp8 loop D57: THE MORNING CANDIDATE'S SCHEDULER LEVERS TOGETHER through the pipeline -- sched_srf 2 (P44), D55b's publishing +
 * hold (RADIANCE_SCHED_PUB_PROMPT=2 + RADIANCE_SCHED_PUB_HOLD_MS=15000) and D56's room gate (RADIANCE_SCHED_LANE_ROOM=1) on at once.
 * The pattern each was never run in together: a long prompt A (a 3,000-token head + 6,000 of its own) runs its prefill from an idle
 * engine, then two siblings B / C over A's head (+ 200 / 260 tokens) arrive at once -- Claude Code's subagent fan-out beside the main
 * agent's long turn. Every reply's greedy tokens = one process's for it alone with the levers off; at 2 lanes W(0,2), 3 lanes W(1,3)
 * and BEST's shape (the llama KV copy checked) the burst ends well inside the hold's bound and B / C hit A's head; the negative
 * control RADIANCE_SCHED_D57=0 (the forms before D57) at 2 lanes: sched_srf 2 chooses the held B, A sits out, the burst waits for
 * the bound or until A's pieces lent to the other lane carry its committed end past the head (printed: + 3.4..6.8 s of wall; the strict
 * negative controls are sched_test d57's). Printed per arm: wall, attention-cached tokens, the rule's plans / holds. */
namespace {
std::vector<int32_t> d57_prompt(int k) {
    std::vector<int32_t> p = prompt_ids(701, 3000);
    const std::vector<int32_t> own = prompt_ids(702 + (uint64_t)k, k == 0 ? 6000 : 200 + 60 * (size_t)(k - 1));
    p.insert(p.end(), own.begin(), own.end());
    return p;
}
struct D57Set { std::vector<std::vector<int32_t>> tok; std::vector<int> status; double wall = 0; };
D57Set d57_set(int port) {
    D57Set out;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::future<std::pair<int, std::vector<int32_t>>>> f;
    for (int k = 0; k < 3; ++k) {
        f.push_back(std::async(std::launch::async, [port, k] {
            int st = -1;
            std::vector<int32_t> t = complete(port, d57_prompt(k), 16, &st);
            return std::make_pair(st, t);
        }));
        if (k == 0) std::this_thread::sleep_for(std::chrono::milliseconds(150));   /* A admitted and computing; B / C arrive */
    }
    for (auto& x : f) {
        auto r = x.get();
        out.status.push_back(r.first);
        out.tok.push_back(std::move(r.second));
    }
    out.wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}
}  /* namespace */

TEST(d57_the_scheduler_levers_together_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "6", "--max-num-batched-tokens", "2112", "--max-model-len", "16384",
                                           "--prefill-span", "2", "--checkpoint-interval", "1024" };
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    const std::vector<std::string> kAll = { "RADIANCE_SCHED_SRF=2", "RADIANCE_SCHED_PUB_PROMPT=2", "RADIANCE_SCHED_PUB_HOLD_MS=15000",
                                            "RADIANCE_SCHED_LANE_ROOM=1" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        for (int k = 0; k < 3; ++k) {
            int st = -1;
            ref.push_back(complete(one.port, d57_prompt(k), 16, &st));
            CHECK_EQ(st, 200);
            CHECK_EQ(ref.back().size(), (size_t)16);
        }
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { const char* name; const char* cut; int lanes; bool best, kv, neg; };
    double wall_d57_2 = -1, wall_neg = -1;
    for (const Arm a : { Arm{ "one process", "", 0, false, false, false }, Arm{ "2 lanes", "0,2", 2, false, false, false },
                         Arm{ "2 lanes, D57=0", "0,2", 2, false, false, true }, Arm{ "3 lanes, wrap-around", "1,3", 3, false, true, false },
                         Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true, true, false } }) {
        std::vector<std::string> env = a.lanes ? cat(kSplitEnv, { "RADIANCE_PP_SPAN_SHORT=24576" }) : std::vector<std::string>{};
        if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        env = cat(env, kAll);
        if (a.neg) env.push_back("RADIANCE_SCHED_D57=0");
        std::vector<std::string> ex = ext;
        if (a.lanes) ex = cat(ex, { "--pp-lanes", std::to_string(a.lanes) });
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        const D57Set got = d57_set(pp.port);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));   /* every lane's idle publish of its metrics */
        const double hit = metric(get(pp.port, "/metrics"), "radiance:attn_cached_tokens_total");
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        if (a.lanes) CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = a.lanes ? pp.fol.output() : std::string();
        int differ = 0, bad = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            differ += i >= got.tok.size() || got.tok[i] != ref[i];
            bad += i >= got.status.size() || got.status[i] != 200;
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
        const long long plans = srf_field(llog, "lane plans under the rule"), held = srf_field(llog, "admissions held");
        fprintf(stderr, "    D57 %-28s: %d of 3 differ from one process alone, %d not answered; wall %.2f s; attention-cached prompt tokens %.0f; "
                        "srf rule plans %lld, held %lld; KV-copy checks %lld, %lld differ; %zu E lines\n",
                a.name, differ, bad, got.wall, hit, plans, held, checks, kdiff, elines);
        CHECK_EQ(differ, 0);
        CHECK_EQ(bad, 0);
        CHECK_EQ(elines, (size_t)0);
        if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
        if (a.lanes && !a.neg) CHECK(hit >= 2 * 2048);   /* B and C resume on A's head (a chunk start below 3,000) */
        if (a.lanes == 2) (a.neg ? wall_neg : wall_d57_2) = got.wall;
        if (differ || bad || elines)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
    }
    /* a reading, not a check: the stall ends when A's pieces lent to the other lane carry its committed end past the head (sched_test d57
     * holds the strict negative controls); three runs read +6.8 s (A 14,000, a 5-s bound), +3.4 s (A 9,000, 5 s), +4.8 s (A 9,000, 15 s) */
    fprintf(stderr, "    D57 2 lanes: wall %.2f s with D57, %.2f s with D57=0 (the hold's bound 15 s)\n", wall_d57_2, wall_neg);
    CHECK(wall_d57_2 >= 0 && wall_neg >= 0);
}

/* tp8 loop D58: CHAT AND ANTHROPIC ENDPOINTS WITH TOOLS through the lanes -- the production client's request form (Claude Code and
 * oh-my-pi send /v1/messages or /v1/chat/completions with the whole tools list every turn; every case above sends /completion). The
 * tiny llama serves the Qwen3.6 chat template (--override-chat-template; its byte tokenizer carries ChatML's specials), so the reply
 * format is the template's analysed one: a thinking block, <tool_call> / <function=..> / <parameter=..> calls, the whole-reply
 * tool-call grammar of a forced call (tool_choice required / any / a named function) and the lazy one of auto. Tools: oh-my-pi
 * 18.6.0's eleven as the client sends them (tests/data/chat) + ping (no arguments: a forced call to it is the grammar's one fully
 * bounded call, so it completes inside its budget -- the control that the grammar acted and the parser read a call) + mode (one enum
 * argument; string-typed and undeclared arguments are free text in the grammar, so its forced calls run to max_tokens). Seventeen forms
 * -- chat (logprobs on, top 2): auto (thinking on) / required / named ping / named mode / required seeded T0.9 / named ping and named
 * mode streamed / a tool result turn (thinking on) and the same streamed with thinking off; messages: auto / any / tool ping / tool
 * mode / tool ping and tool mode streamed / a tool_result turn streamed / the same turn in Claude Code's spelling (system blocks and
 * cache_control, metadata.user_id, adaptive thinking). The set: both endpoints' first form alone (the system + tools head, ~6,100
 * tokens, rendered alike by both, then cached), all seventeen at once, two alone again. Compared with one process serving each
 * form alone: every reply's view (text, thinking, the calls' names and arguments / the tool_use blocks' names and inputs, finish /
 * stop reason, prompt and completion tokens) and, where a form asks logprobs, its token ids with their log-probabilities and top
 * alternatives; at 2 lanes W(0,2), 3 lanes W(1,3) and BEST's shape (the KV copy checked), BEST's shape with the morning candidate's
 * scheduler levers (SRF 2 + PUB_PROMPT 2 + HOLD + LANE_ROOM), the same at BEST's own grid (4,160-token steps, span 2, interval
 * 2048, 32 sequences, SPAN_SHORT / SPAN_TAIL / WIN_STEPS; RAD_TEST_LEVEL >= 2 only), and the DSpark-drafted fixture at BEST's
 * shape: 0 differ, all 200, KV copy 0 differ, 0 E lines, the head
 * attention-cached. In one process: every form answered, a streamed form's tokens = its non-streamed sibling's (and its whole view
 * when the reply ended on its own), the forced ping calls complete. Ids (call_*, toolu_*) are minted at random per reply and are not
 * compared. ~5-6 min alone (the ~6,100-token head is prefilled once a process; the forms alone in one process ~50-60 s a fixture). */
namespace {
using ojson = nlohmann::ordered_json;

/* The tools in the order the Anthropic adapter writes them ({type, function: {name, parameters, description}}), so both endpoints
 * render one head and the second warms from the first. */
ojson d58_tools() {
    const ojson f = ojson::parse(tiny::read_text(std::string(RAD_CHAT_FIXTURES) + "/oh-my-pi-18.6.0-tools.json"), nullptr, false);
    ojson t = ojson::array();
    if (!f.is_array()) return t;
    auto add = [&t](const ojson& name, const ojson& params, const ojson& desc) {
        ojson fn = ojson::object();
        fn["name"] = name;
        fn["parameters"] = params;
        fn["description"] = desc;
        ojson x = ojson::object();
        x["type"] = "function";
        x["function"] = std::move(fn);
        t.push_back(std::move(x));
    };
    for (const ojson& x : f) add(x["function"]["name"], x["function"]["parameters"], x["function"].value("description", std::string()));
    ojson none = ojson::object();
    none["type"] = "object";
    none["properties"] = ojson::object();
    add("ping", none, "Takes no arguments.");
    ojson mode = ojson::object();
    mode["type"] = "object";
    ojson m = ojson::object();
    m["type"] = "string";
    m["enum"] = ojson::array({ "fast", "safe" });
    mode["properties"] = ojson::object();
    mode["properties"]["m"] = std::move(m);
    mode["required"] = ojson::array({ "m" });
    mode["additionalProperties"] = false;
    add("mode", mode, "Set the mode.");
    return t;
}
ojson d58_tools_anthropic(const ojson& oai) {
    ojson a = ojson::array();
    for (const ojson& t : oai) {
        ojson x = ojson::object();
        x["name"] = t["function"]["name"];
        x["description"] = t["function"]["description"];
        x["input_schema"] = t["function"]["parameters"];
        a.push_back(std::move(x));
    }
    return a;
}

struct D58Form { const char* name; const char* path; ojson body; int sibling; };
constexpr const char* kD58Chat = "/v1/chat/completions";
constexpr const char* kD58Msgs = "/v1/messages";
constexpr size_t kD58HeadChat = 0, kD58HeadMsgs = 9;
const size_t kD58Again[] = { 2, 14 };

std::vector<D58Form> d58_forms() {
    const ojson tools = d58_tools(), atools = d58_tools_anthropic(tools);
    const std::string sys = "You are a coding agent in /work. Use the tools.";
    const std::string ask = "Read /work/a.py, then run its tests.";
    auto msg = [](const char* role, const ojson& content) {
        ojson m = ojson::object();
        m["role"] = role;
        m["content"] = content;
        return m;
    };
    auto named = [](const char* name) {
        ojson c = ojson::object();
        c["type"] = "function";
        c["function"] = ojson::object();
        c["function"]["name"] = name;
        return c;
    };
    auto off = [] {
        ojson k = ojson::object();
        k["enable_thinking"] = false;
        return k;
    };
    auto chat = [&](const ojson& messages, const ojson& tc, int n) {
        ojson q = ojson::object();
        q["model"] = "tiny";
        q["messages"] = messages;
        q["tools"] = tools;
        q["tool_choice"] = tc;
        q["max_tokens"] = n;
        q["temperature"] = 0.0;
        q["logprobs"] = true;
        q["top_logprobs"] = 2;
        return q;
    };
    const ojson first = ojson::array({ msg("system", sys), msg("user", ask) });
    std::vector<D58Form> f;
    ojson b;
    b = chat(first, "auto", 40); f.push_back({ "chat auto", kD58Chat, b, -1 });
    b = chat(first, "required", 64); b["chat_template_kwargs"] = off(); f.push_back({ "chat required", kD58Chat, b, -1 });
    b = chat(first, named("ping"), 160); b["chat_template_kwargs"] = off(); b["parallel_tool_calls"] = false;
    f.push_back({ "chat named ping", kD58Chat, b, -1 });
    b = chat(first, named("mode"), 64); b["chat_template_kwargs"] = off(); b["parallel_tool_calls"] = false;
    f.push_back({ "chat named mode", kD58Chat, b, -1 });
    b = chat(first, "required", 64); b["chat_template_kwargs"] = off(); b["temperature"] = 0.9; b["top_p"] = 0.95; b["seed"] = 3001;
    f.push_back({ "chat required seeded T0.9", kD58Chat, b, -1 });
    ojson so = ojson::object();
    so["include_usage"] = true;
    b = f[2].body; b["stream"] = true; b["stream_options"] = so; f.push_back({ "chat named ping streamed", kD58Chat, b, 2 });
    b = f[3].body; b["stream"] = true; b["stream_options"] = so; f.push_back({ "chat named mode streamed", kD58Chat, b, 3 });
    {
        ojson call = ojson::object();
        call["id"] = "call_0";
        call["type"] = "function";
        call["function"] = ojson::object();
        call["function"]["name"] = "read";
        call["function"]["arguments"] = "{\"path\": \"/work/a.py\", \"i\": \"read the file\"}";
        ojson am = msg("assistant", "");
        am["tool_calls"] = ojson::array({ call });
        ojson tm = msg("tool", "print('ok')\n");
        tm["tool_call_id"] = "call_0";
        const ojson turn = ojson::array({ msg("system", sys), msg("user", ask), am, tm });
        b = chat(turn, "auto", 40); f.push_back({ "chat tool result", kD58Chat, b, -1 });
        b["chat_template_kwargs"] = off(); b["stream"] = true; b["stream_options"] = so;
        f.push_back({ "chat tool result streamed, thinking off", kD58Chat, b, -1 });
    }
    auto msgs = [&](const ojson& messages, const ojson& tc, int n, bool think_off) {
        ojson q = ojson::object();
        q["model"] = "tiny";
        q["system"] = sys;
        q["messages"] = messages;
        q["tools"] = atools;
        q["tool_choice"] = tc;
        q["max_tokens"] = n;
        q["temperature"] = 0.0;
        if (think_off) {
            q["thinking"] = ojson::object();
            q["thinking"]["type"] = "disabled";
        }
        return q;
    };
    auto choice = [](const char* type, const char* name) {
        ojson c = ojson::object();
        c["type"] = type;
        if (name) { c["name"] = name; c["disable_parallel_tool_use"] = true; }
        return c;
    };
    const ojson mfirst = ojson::array({ msg("user", ask) });
    b = msgs(mfirst, choice("auto", nullptr), 40, false); f.push_back({ "messages auto", kD58Msgs, b, -1 });
    b = msgs(mfirst, choice("any", nullptr), 64, true); f.push_back({ "messages any", kD58Msgs, b, -1 });
    b = msgs(mfirst, choice("tool", "ping"), 160, true); f.push_back({ "messages tool ping", kD58Msgs, b, -1 });
    b = msgs(mfirst, choice("tool", "mode"), 64, true); f.push_back({ "messages tool mode", kD58Msgs, b, -1 });
    b = f[11].body; b["stream"] = true; f.push_back({ "messages tool ping streamed", kD58Msgs, b, 11 });
    b = f[12].body; b["stream"] = true; f.push_back({ "messages tool mode streamed", kD58Msgs, b, 12 });
    {
        ojson use = ojson::object();
        use["type"] = "tool_use";
        use["id"] = "toolu_01";
        use["name"] = "read";
        use["input"] = ojson::object();
        use["input"]["path"] = "/work/a.py";
        use["input"]["i"] = "read the file";
        ojson res = ojson::object();
        res["type"] = "tool_result";
        res["tool_use_id"] = "toolu_01";
        res["content"] = "print('ok')\n";
        const ojson turn = ojson::array({ msg("user", ask), msg("assistant", ojson::array({ use })), msg("user", ojson::array({ res })) });
        b = msgs(turn, choice("auto", nullptr), 40, true); b["stream"] = true;
        f.push_back({ "messages tool_result streamed", kD58Msgs, b, -1 });
        /* Claude Code's own spelling of a turn: the system as text blocks (its billing stamp first, held to f's by the server) with
         * cache_control, cache_control on the last tool and on the last user block, metadata.user_id (the server's session label),
         * adaptive thinking, streamed */
        ojson cc = ojson::object();
        cc["type"] = "ephemeral";
        ojson sb = ojson::object();
        sb["type"] = "text";
        sb["text"] = sys;
        sb["cache_control"] = cc;
        ojson stamp = ojson::object();
        stamp["type"] = "text";
        stamp["text"] = "x-anthropic-billing-header: cc_version=2.1.0.d58; cc_entrypoint=cli; cch=3a9f1;";
        b = msgs(turn, choice("auto", nullptr), 40, false);
        b["system"] = ojson::array({ stamp, sb });
        b["tools"].back()["cache_control"] = cc;
        b["messages"].back()["content"].back()["cache_control"] = cc;
        b["metadata"] = ojson::object();
        b["metadata"]["user_id"] = "user_d58_account__session_5f1c8a2e-0b7d-4c55-9a43-d58d58d58d58";
        b["thinking"] = ojson::object();
        b["thinking"]["type"] = "adaptive";
        b["stream"] = true;
        f.push_back({ "messages, Claude Code's spelling", kD58Msgs, b, -1 });
    }
    return f;
}

/* One reply as a view that holds everything the client reads except the minted ids; `ids` the token ids its logprobs named. */
struct D58Reply { int status = -1; std::string why; json view; std::vector<int32_t> ids; };

std::vector<json> d58_events(const std::string& out) {
    std::vector<json> ev;
    for (size_t at = 0; (at = out.find("data: ", at)) != std::string::npos;) {
        const size_t e = out.find('\n', at);
        const std::string p = out.substr(at + 6, e == std::string::npos ? std::string::npos : e - at - 6);
        at = e == std::string::npos ? out.size() : e;
        if (p == "[DONE]") { ev.push_back(json("[DONE]")); continue; }
        const json j = json::parse(p, nullptr, false);
        if (!j.is_discarded()) ev.push_back(j);
    }
    return ev;
}

D58Reply d58_ask(int port, const D58Form& f) {
    D58Reply r;
    std::string hd, out;
    r.status = post_raw(port, f.path, f.body.dump(), &hd, &out);
    if (r.status != 200) { r.why = "HTTP " + std::to_string(r.status) + ": " + out.substr(0, 300); return r; }
    const bool stream = f.body.value("stream", false), anth = std::strcmp(f.path, kD58Msgs) == 0;
    json lp = json::array();
    auto lp_add = [&lp](const json& c) {
        if (c.is_array()) for (const json& e : c) lp.push_back(e);
    };
    json v = json::object();
    if (!anth) {
        std::string content, reasoning, finish;
        json calls = json::array();
        long long pt = -1, ct = -1;
        auto usage = [&](const json& u) {
            if (!u.is_object()) return;
            pt = u.value("prompt_tokens", -1LL);
            ct = u.value("completion_tokens", -1LL);
        };
        if (!stream) {
            const json j = json::parse(out, nullptr, false);
            if (!j.is_object() || !j.contains("choices") || !j["choices"].is_array() || j["choices"].empty()) {
                r.why = "no choices in " + out.substr(0, 200);
                return r;
            }
            const json& c = j["choices"][0];
            const json& m = c["message"];
            if (m.contains("content") && m["content"].is_string()) content = m["content"].get<std::string>();
            if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) reasoning = m["reasoning_content"].get<std::string>();
            if (m.contains("tool_calls") && m["tool_calls"].is_array())
                for (const json& tc : m["tool_calls"])
                    calls.push_back({ { "name", tc["function"].value("name", std::string()) },
                                      { "arguments", tc["function"].value("arguments", std::string()) } });
            if (c.contains("finish_reason") && c["finish_reason"].is_string()) finish = c["finish_reason"].get<std::string>();
            if (c.contains("logprobs") && c["logprobs"].is_object() && c["logprobs"].contains("content")) lp_add(c["logprobs"]["content"]);
            if (j.contains("usage")) usage(j["usage"]);
        } else {
            bool done = false;
            for (const json& j : d58_events(out)) {
                if (j.is_string()) { done = true; continue; }
                if (j.contains("error")) { r.why = "an error event: " + j["error"].dump().substr(0, 200); continue; }
                if (j.contains("usage") && j["usage"].is_object()) usage(j["usage"]);
                if (!j.contains("choices") || !j["choices"].is_array() || j["choices"].empty()) continue;
                const json& c = j["choices"][0];
                if (c.contains("delta") && c["delta"].is_object()) {
                    const json& d = c["delta"];
                    if (d.contains("content") && d["content"].is_string()) content += d["content"].get<std::string>();
                    if (d.contains("reasoning_content") && d["reasoning_content"].is_string()) reasoning += d["reasoning_content"].get<std::string>();
                    if (d.contains("tool_calls") && d["tool_calls"].is_array())
                        for (const json& tc : d["tool_calls"]) {
                            const size_t k = tc.value("index", (size_t)0);
                            while (calls.size() <= k) calls.push_back({ { "name", "" }, { "arguments", "" } });
                            if (tc.contains("function") && tc["function"].is_object()) {
                                const json& fn = tc["function"];
                                if (fn.contains("name") && fn["name"].is_string())
                                    calls[k]["name"] = calls[k]["name"].get<std::string>() + fn["name"].get<std::string>();
                                if (fn.contains("arguments") && fn["arguments"].is_string())
                                    calls[k]["arguments"] = calls[k]["arguments"].get<std::string>() + fn["arguments"].get<std::string>();
                            }
                        }
                }
                if (c.contains("finish_reason") && c["finish_reason"].is_string()) finish = c["finish_reason"].get<std::string>();
                if (c.contains("logprobs") && c["logprobs"].is_object() && c["logprobs"].contains("content")) lp_add(c["logprobs"]["content"]);
            }
            if (!done && r.why.empty()) r.why = "the stream ended without [DONE]";
        }
        v = { { "content", content }, { "reasoning", reasoning }, { "calls", calls }, { "finish", finish },
              { "prompt_tokens", pt }, { "completion_tokens", ct } };
    } else {
        json blocks = json::array();
        std::string stop;
        long long in = -1, ot = -1;
        auto block_of = [](const json& b) {
            const std::string t = b.value("type", std::string());
            if (t == "text") return json{ { "type", t }, { "text", b.value("text", std::string()) } };
            if (t == "thinking") return json{ { "type", t }, { "thinking", b.value("thinking", std::string()) } };
            if (t == "tool_use") return json{ { "type", t }, { "name", b.value("name", std::string()) }, { "input", b.value("input", json::object()) } };
            return json{ { "type", t } };
        };
        if (!stream) {
            const json j = json::parse(out, nullptr, false);
            if (!j.is_object() || j.value("type", std::string()) != "message" || !j.contains("content")) {
                r.why = "not a message: " + out.substr(0, 200);
                return r;
            }
            for (const json& b : j["content"]) blocks.push_back(block_of(b));
            if (j.contains("stop_reason") && j["stop_reason"].is_string()) stop = j["stop_reason"].get<std::string>();
            if (j.contains("usage") && j["usage"].is_object()) {
                in = j["usage"].value("input_tokens", 0LL) + j["usage"].value("cache_read_input_tokens", 0LL);
                ot = j["usage"].value("output_tokens", -1LL);
            }
        } else {
            std::vector<std::string> partial;
            bool done = false;
            for (const json& j : d58_events(out)) {
                if (!j.is_object()) continue;
                const std::string t = j.value("type", std::string());
                if (t == "error") { r.why = "an error event: " + j.dump().substr(0, 200); continue; }
                if (t == "message_start" && j.contains("message") && j["message"].contains("usage"))
                    in = j["message"]["usage"].value("input_tokens", -1LL);
                const size_t k = j.value("index", (size_t)0);
                if (t == "content_block_start" && j.contains("content_block")) {
                    while (blocks.size() <= k) { blocks.push_back(json::object()); partial.emplace_back(); }
                    blocks[k] = block_of(j["content_block"]);
                } else if (t == "content_block_delta" && k < blocks.size() && j.contains("delta")) {
                    const json& d = j["delta"];
                    const std::string dt = d.value("type", std::string());
                    if (dt == "text_delta") blocks[k]["text"] = blocks[k].value("text", std::string()) + d.value("text", std::string());
                    else if (dt == "thinking_delta")
                        blocks[k]["thinking"] = blocks[k].value("thinking", std::string()) + d.value("thinking", std::string());
                    else if (dt == "input_json_delta") partial[k] += d.value("partial_json", std::string());
                } else if (t == "content_block_stop" && k < blocks.size() && blocks[k].value("type", std::string()) == "tool_use") {
                    const json in_obj = partial[k].empty() ? json::object() : json::parse(partial[k], nullptr, false);
                    blocks[k]["input"] = in_obj.is_object() ? in_obj : json::object();
                } else if (t == "message_delta") {
                    if (j.contains("delta") && j["delta"].contains("stop_reason") && j["delta"]["stop_reason"].is_string())
                        stop = j["delta"]["stop_reason"].get<std::string>();
                    if (j.contains("usage") && j["usage"].is_object()) ot = j["usage"].value("output_tokens", -1LL);
                } else if (t == "message_stop") {
                    done = true;
                }
            }
            if (!done && r.why.empty()) r.why = "the stream ended without message_stop";
        }
        v = { { "content", blocks }, { "stop_reason", stop }, { "prompt_tokens", in }, { "output_tokens", ot } };
    }
    json lpv = json::array();
    for (const json& e : lp) {
        const int32_t id = e.value("id", (int32_t)-1);
        r.ids.push_back(id);
        json top = json::array();
        if (e.contains("top_logprobs") && e["top_logprobs"].is_array())
            for (const json& a : e["top_logprobs"]) top.push_back({ a.value("id", -1), a.value("logprob", 0.0) });
        lpv.push_back({ id, e.value("logprob", 0.0), top });
    }
    if (!lpv.empty()) v["logprobs"] = lpv;
    r.view = std::move(v);
    return r;
}

/* The calls a reply made: (name, arguments as JSON) -- chat's tool_calls or messages' tool_use blocks. */
std::vector<std::pair<std::string, json>> d58_calls(const D58Reply& r) {
    std::vector<std::pair<std::string, json>> c;
    if (r.view.contains("calls"))
        for (const json& x : r.view["calls"]) {
            const json a = json::parse(x.value("arguments", std::string()), nullptr, false);
            c.emplace_back(x.value("name", std::string()), a.is_discarded() ? json() : a);
        }
    if (r.view.contains("content") && r.view["content"].is_array())
        for (const json& b : r.view["content"])
            if (b.value("type", std::string()) == "tool_use") c.emplace_back(b.value("name", std::string()), b.value("input", json::object()));
    return c;
}
std::string d58_finish(const D58Reply& r) {
    return r.view.value("finish", r.view.value("stop_reason", std::string()));
}

/* Both heads alone, all fifteen at once, two alone again: [0] form 0, [1] form 9, [2 + i] form i, then kD58Again. */
std::vector<D58Reply> d58_set(int port, const std::vector<D58Form>& f) {
    std::vector<D58Reply> out;
    out.push_back(d58_ask(port, f[kD58HeadChat]));
    out.push_back(d58_ask(port, f[kD58HeadMsgs]));
    std::vector<std::future<D58Reply>> fu;
    for (const D58Form& x : f) fu.push_back(std::async(std::launch::async, [port, &x] { return d58_ask(port, x); }));
    for (auto& x : fu) out.push_back(x.get());
    for (size_t i : kD58Again) out.push_back(d58_ask(port, f[i]));
    return out;
}
size_t d58_form_of(size_t slot, size_t n) {
    if (slot == 0) return kD58HeadChat;
    if (slot == 1) return kD58HeadMsgs;
    if (slot < 2 + n) return slot - 2;
    return kD58Again[slot - 2 - n];
}
/* The start every D58 / D59 server takes (after shape()): 16 sequences, 512-token steps, room for the head, the Qwen3.6 template. */
std::vector<std::string> d58_ext() {
    return { "--max-num-seqs", "16", "--max-num-batched-tokens", "512", "--max-model-len", "16384",
             "--override-chat-template", std::string(RAD_CHAT_FIXTURES) + "/qwen3.6/chat_template.jinja" };
}
const std::vector<std::string> kD58Spec = { "--num-speculative-tokens", "3" };
const std::vector<std::string> kD58Best = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                            "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
const std::vector<std::string> kD58Sched = { "RADIANCE_SCHED_SRF=2", "RADIANCE_SCHED_PUB_PROMPT=2", "RADIANCE_SCHED_PUB_HOLD_MS=5000",
                                             "RADIANCE_SCHED_LANE_ROOM=1" };
bool d58_same(const D58Reply& x, const D58Reply& y) { return x.view == y.view && x.ids == y.ids; }
/* BEST S1P14F's own grid and lane envs (loop BEST.md): 4,160-token steps, prefill span 2, checkpoint interval 2048, 32 sequences, a
 * lone prefill of <= 24,576 rows one interval a chunk, its last 8,192 rows too, 3 window steps -- the cache's hits on the 2,048 grid */
const std::vector<std::string> kD58GridArgs = { "--max-num-batched-tokens", "4160", "--prefill-span", "2", "--checkpoint-interval", "2048",
                                                "--max-num-seqs", "32" };
const std::vector<std::string> kD58GridEnv = { "RADIANCE_PP_SPAN_SHORT=24576", "RADIANCE_PP_SPAN_TAIL=8192", "RADIANCE_PP_WIN_STEPS=3" };

/* One process serving each form alone on the default pool (0: the plain fixture, 1: the drafted one), once a test binary: D58's
 * reference and D59's. */
struct D58Ref { bool ok = false; std::vector<D58Reply> alone; double t_alone = 0, hit = -1; };
const D58Ref& d58_reference(int ds, const std::vector<D58Form>& forms) {
    static std::map<int, D58Ref> memo;
    auto it = memo.find(ds);
    if (it != memo.end()) return it->second;
    D58Ref& r = memo[ds];
    Serving one;
    if (ds) one.model = worldds().llama_rad;
    if (!one.start("", ds ? cat(d58_ext(), kD58Spec) : d58_ext())) return r;
    const auto t0 = std::chrono::steady_clock::now();
    for (const D58Form& f : forms) r.alone.push_back(d58_ask(one.port, f));
    r.t_alone = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    r.hit = metric(get(one.port, "/metrics"), "radiance:attn_cached_tokens_total");
    kill(one.lead.child.pid, SIGTERM);
    r.ok = one.lead.finish(60) == 0;
    return r;
}

std::string d58_brief(const D58Reply& r) {
    json v = r.view;
    v.erase("logprobs");   /* the ids, below */
    std::string s = v.dump(-1, ' ', false, json::error_handler_t::replace);
    if (s.size() > 420) s = s.substr(0, 420) + "...";
    std::string ids;
    for (size_t i = 0; i < r.ids.size() && i < 24; ++i) ids += (i ? "," : "") + std::to_string(r.ids[i]);
    return s + (r.ids.empty() ? "" : " ids[" + std::to_string(r.ids.size()) + "] " + ids + (r.ids.size() > 24 ? ",..." : ""));
}
}  /* namespace */

TEST(d58_chat_and_anthropic_endpoints_with_tools_serve_one_process_replies) {
    REQUIRE(world().ok);
    REQUIRE(worldds().ok);
    const std::vector<D58Form> forms = d58_forms();
    REQUIRE_EQ(forms.size(), (size_t)17);
    REQUIRE_EQ(forms[kD58HeadChat].body["tools"].size(), (size_t)13);
    const std::vector<std::string> ext = d58_ext(), &spec = kD58Spec, &kBest = kD58Best, &kSched = kD58Sched;
    const bool dump = std::getenv("PP_E2E_D58_DUMP") != nullptr;
    const char* only = std::getenv("PP_E2E_D58_ARM");   /* a debugging aid: the arms whose name holds this text */
    auto same = [](const D58Reply& x, const D58Reply& y) { return d58_same(x, y); };
    std::map<int, std::vector<D58Reply>> refs;   /* 0: the plain fixture, 1: the drafted one; each form alone in one process */
    for (int ds = 0; ds < 2; ++ds) {
        const char* fx = ds ? "drafted" : "plain";
        const D58Ref& ref = d58_reference(ds, forms);
        REQUIRE(ref.ok);
        const std::vector<D58Reply>& alone = refs[ds] = ref.alone;
        const double t_alone = ref.t_alone, hit = ref.hit;
        int bad = 0, cut_read = 0;
        for (size_t i = 0; i < forms.size(); ++i) {
            const D58Reply& a = alone[i];
            if (dump) fprintf(stderr, "    D58 one process (%s) form %zu '%s': %s\n", fx, i, forms[i].name, d58_brief(a).c_str());
            if (a.status != 200 || !a.why.empty()) {
                ++bad;
                fprintf(stderr, "    D58 one process (%s) form %zu '%s': %s\n", fx, i, forms[i].name, a.why.c_str());
                continue;
            }
            if (forms[i].sibling >= 0) {
                /* streamed = its non-streamed sibling: the tokens, their count and the finish always; the whole view when the reply
                 * ended on its own. A reply cut by max_tokens inside a call is read differently by the two paths by design
                 * (core/server/server.cpp: the buffered reply turns a half-finished call into content so no tool runs on truncated
                 * arguments; the stream has announced the call already) -- printed as a reading */
                const D58Reply& sb = alone[(size_t)forms[i].sibling];
                const std::string fin = d58_finish(a);
                const bool cut = fin == "length" || fin == "max_tokens";
                const bool tok_same = a.ids == sb.ids && fin == d58_finish(sb) &&
                                      a.view.value("completion_tokens", -2LL) == sb.view.value("completion_tokens", -2LL) &&
                                      a.view.value("output_tokens", -2LL) == sb.view.value("output_tokens", -2LL);
                if (!tok_same || (!cut && !same(a, sb))) {
                    ++bad;
                    fprintf(stderr, "    D58 one process (%s) form %zu '%s' streamed differs from its sibling %d:\n      %s\n      %s\n", fx,
                            i, forms[i].name, forms[i].sibling, d58_brief(a).c_str(), d58_brief(sb).c_str());
                } else if (!same(a, sb)) {
                    ++cut_read;
                    fprintf(stderr, "    D58 one process (%s) form %zu '%s' (cut by max_tokens): streamed %s / non-streamed %s\n", fx, i,
                            forms[i].name, d58_brief(a).c_str(), d58_brief(sb).c_str());
                }
            }
        }
        /* the controls: a forced call to ping (no arguments: the grammar's only fully bounded call -- string-typed and undeclared
         * arguments are free text, whitespace runs are bounded) completes inside its budget: the grammar acted, the parser read a
         * call, the finish is the call's; mode's forced calls are printed */
        int forced = 0, forced_ok = 0, calls = 0;
        for (size_t i = 0; i < forms.size(); ++i) {
            const auto c = d58_calls(alone[i]);
            calls += (int)c.size();
            const std::string nm = forms[i].name;
            const bool ping = nm.find("ping") != std::string::npos, mode = nm.find("mode") != std::string::npos;
            if (!ping && !mode) continue;
            forced += ping;
            const std::string fin = d58_finish(alone[i]);
            if (mode) {
                fprintf(stderr, "    D58 one process (%s) form %zu '%s' (a reading): finish '%s', %zu call(s)%s%s\n", fx, i, forms[i].name,
                        fin.c_str(), c.size(), c.empty() ? "" : ", the first ", c.empty() ? "" : c[0].first.c_str());
                continue;
            }
            const bool ok = c.size() == 1 && c[0].first == "ping" && (fin == "tool_calls" || fin == "tool_use") && c[0].second.is_object() &&
                            c[0].second.empty();
            forced_ok += ok;
            if (!ok) fprintf(stderr, "    D58 one process (%s) form %zu '%s': the forced call did not complete: %s\n", fx, i, forms[i].name,
                             d58_brief(alone[i]).c_str());
        }
        long long ptok = -1;
        if (alone[0].view.contains("prompt_tokens")) ptok = alone[0].view["prompt_tokens"].get<long long>();
        fprintf(stderr, "    D58 one process (%s): %zu forms alone in %.1f s, the head form's prompt %lld tokens; %d not as claimed; %d calls read "
                        "over the forms; forced ping calls complete %d of %d; cut streamed / non-streamed views differ %d; attention-cached %.0f\n",
                fx, forms.size(), t_alone, ptok, bad, calls, forced_ok, forced, cut_read, hit);
        CHECK_EQ(bad, 0);
        CHECK_EQ(forced_ok, forced);
        CHECK(forced == 4);
        CHECK(ptok > 4000);
        CHECK(hit > 4000);
    }
    struct Arm { const char* name; const char* cut; int lanes; bool best, sched, ds, kv, grid; };
    /* "one process" (the set in one process against its forms alone) runs only when PP_E2E_D58_ARM names it: a debugging aid for a
     * lane arm that differs. "BEST's grid" = BEST's own steps / span / interval / lane envs (kD58GridArgs / kD58GridEnv) against the
     * same reference (the arithmetic is row-independent: hits on another grid are the same bytes) */
    for (const Arm a : { Arm{ "one process", "", 0, false, false, false, false, false },
                         Arm{ "2 lanes", "0,2", 2, false, false, false, false, false },
                         Arm{ "3 lanes, wrap-around", "1,3", 3, false, false, false, true, false },
                         Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true, false, false, true, false },
                         Arm{ "BEST's shape + the scheduler levers", "1,3", 4, true, true, false, true, false },
                         Arm{ "BEST's shape + levers at BEST's grid", "1,3", 4, true, true, false, true, true },
                         Arm{ "drafted, BEST's shape 4 lanes BG 2", "1,3", 4, true, false, true, true, false } }) {
        if ((only && !std::strstr(a.name, only)) || (!a.lanes && !only)) continue;
        /* BEST's grid hits the head at 4,096 of 6,114 tokens, not 5,632: +~140 s of prefill (134 s of wall) -- RAD_TEST_LEVEL >= 2 */
        if (a.grid && radtest::level() < 2) {
            fprintf(stderr, "    D58 %s: at RAD_TEST_LEVEL >= 2 only (~2.5 min)\n", a.name);
            continue;
        }
        std::vector<std::string> env = a.lanes ? kSplitEnv : std::vector<std::string>{};
        if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        if (a.sched) env = cat(env, kSched);
        if (a.grid) env = cat(env, kD58GridEnv);
        Serving pp;
        if (a.ds) pp.model = worldds().llama_rad;
        std::vector<std::string> ex = a.ds ? cat(ext, spec) : ext;
        if (a.grid) ex = cat(ex, kD58GridArgs);
        if (a.lanes) ex = cat(ex, { "--pp-lanes", std::to_string(a.lanes) });
        REQUIRE(pp.start(a.cut, ex, env));
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<D58Reply> got = d58_set(pp.port, forms);
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));   /* every lane's idle publish of its metrics */
        const double hit = metric(get(pp.port, "/metrics"), "radiance:attn_cached_tokens_total");
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        if (a.lanes) CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = a.lanes ? pp.fol.output() : std::string();
        const std::vector<D58Reply>& want = refs[a.ds ? 1 : 0];
        int differ = 0, failed = 0, calls = 0;
        for (size_t s = 0; s < got.size(); ++s) {
            const size_t i = d58_form_of(s, forms.size());
            calls += (int)d58_calls(got[s]).size();
            if (got[s].status != 200 || !got[s].why.empty()) {
                ++failed;
                fprintf(stderr, "    D58 %s slot %zu form %zu '%s': HTTP %d %s\n", a.name, s, i, forms[i].name, got[s].status, got[s].why.c_str());
                continue;
            }
            if (same(got[s], want[i])) continue;
            ++differ;
            size_t j = 0;
            while (j < got[s].ids.size() && j < want[i].ids.size() && got[s].ids[j] == want[i].ids[j]) ++j;
            fprintf(stderr, "    D58 %s slot %zu form %zu '%s' differs (token ids %zu vs %zu, the first difference at %zu):\n      %s\n      %s\n",
                    a.name, s, i, forms[i].name, got[s].ids.size(), want[i].ids.size(), j, d58_brief(got[s]).c_str(),
                    d58_brief(want[i]).c_str());
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
        if (const char* dd = std::getenv("PP_E2E_D58_LOGS")) {
            const std::string base = std::string(dd) + "/d58-" + std::to_string(a.lanes) + (a.best ? "-best" : "") + (a.sched ? "-sched" : "") +
                                     (a.grid ? "-grid" : "") + (a.ds ? "-ds" : "");
            tiny::write_text(base + "-leader.log", llog);
            tiny::write_text(base + "-follower.log", flog);
        }
        fprintf(stderr, "    D58 %-36s W(%s): %d of %zu replies differ from one process alone, %d not served; %d calls read; wall %.1f s; "
                        "attention-cached %.0f; KV-copy checks %lld, %lld differ; %zu E lines\n",
                a.name, a.cut, differ, got.size(), failed, calls, wall, hit, checks, kdiff, elines);
        CHECK_EQ(differ, 0);
        CHECK_EQ(failed, 0);
        CHECK_EQ(elines, (size_t)0);
        CHECK(hit > 4000);
        if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
        if (differ || failed || elines)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
    }
}

/* tp8 loop P55 (PREFILL round 64, COORD 19:10 S2): lever RPF (RADIANCE_RPF=1 on the leader: qfn-on-ds 0a021e94's server, the
 * reply prefilled ahead) through the lanes. After a chat reply that ends in a tool call the leader's server serves the warm request
 * (the history through the reply + one EMPTY tool message a call, max_tokens 1) in-process, not waited for; the client's follow-up
 * (the same history + the tool's result) then hits what the warm request prefilled. The first turn is a forced call to ping (no
 * arguments: the grammar's one fully bounded call, D58's control) after a ~1.3k-token user message, so every prompt prefills in
 * several 256-token chunks; the client's follow-up repeats the reply's own call ids, as Claude Code does. Arms: 2 lanes W(0,2) and
 * 3 lanes W(1,3) (the KV copy checked) with RPF, 3 lanes W(1,3) without it. Each arm's follow-up reply (text, calls, finish, token
 * counts, token ids with their log-probabilities and top 2) = one process serving that follow-up body ALONE (cold); with RPF the
 * leader names one warm request served (status 200) and the follower none, without it no RPF line; the follow-up's attention-cached
 * tokens are printed (with RPF they include the reply); 0 E lines; KV-copy checks > 0 and 0 differ where copied. P55b: two more arms
 * with lever PPO (RADIANCE_PREFIX_PROMPT_ONLY=1, both nodes: a closing request publishes its prompt's rows only, so no follow-up
 * adopts rows a decode step wrote) -- alone and with RPF=1: the same one-process replies; PPO alone re-prefills the reply (fewer
 * cached tokens than the control), RPF + PPO hits the warm request's prefilled reply. */
namespace {
ojson p55_first_body() {
    ojson none = ojson::object();
    none["type"] = "object";
    none["properties"] = ojson::object();
    ojson fn = ojson::object();
    fn["name"] = "ping";
    fn["parameters"] = none;
    fn["description"] = "Takes no arguments.";
    ojson tool = ojson::object();
    tool["type"] = "function";
    tool["function"] = fn;
    std::string ask = "Check the service, then report. ";
    for (int i = 0; ask.size() < 1300; ++i) ask += "Line " + std::to_string(i) + " of the incident log says the service answered slowly. ";
    ojson q = ojson::object();
    q["model"] = "tiny";
    q["messages"] = ojson::array({ { { "role", "system" }, { "content", "You are an operator. Use the tools." } },
                                   { { "role", "user" }, { "content", ask } } });
    q["tools"] = ojson::array({ tool });
    q["tool_choice"] = { { "type", "function" }, { "function", { { "name", "ping" } } } };
    q["parallel_tool_calls"] = false;
    q["chat_template_kwargs"] = { { "enable_thinking", false } };
    q["max_tokens"] = 160;
    q["temperature"] = 0.0;
    return q;
}
/* The client's next prompt after `reply` (the first turn's response body): cc_sim's append_turn -- the assistant message as the
 * reply gave it (content, reasoning_content when non-empty, the calls with their ids) and one tool result a call. */
bool p55_follow_body(const ojson& first, const std::string& reply, ojson* out) {
    const json j = json::parse(reply, nullptr, false);
    if (!j.is_object() || !j.contains("choices") || !j["choices"].is_array() || j["choices"].empty()) return false;
    const json& m = j["choices"][0]["message"];
    if (!m.contains("tool_calls") || !m["tool_calls"].is_array() || m["tool_calls"].empty()) return false;
    ojson am = ojson::object();
    am["role"] = "assistant";
    am["content"] = m.contains("content") && m["content"].is_string() ? m["content"].get<std::string>() : std::string();
    if (m.contains("reasoning_content") && m["reasoning_content"].is_string() && !m["reasoning_content"].get<std::string>().empty())
        am["reasoning_content"] = m["reasoning_content"].get<std::string>();
    ojson tcs = ojson::array();
    ojson q = first;
    for (const json& tc : m["tool_calls"]) {
        ojson c = ojson::object();
        c["id"] = tc.value("id", std::string());
        c["type"] = "function";
        c["function"] = { { "name", tc["function"].value("name", std::string()) },
                          { "arguments", tc["function"].value("arguments", std::string()) } };
        tcs.push_back(std::move(c));
    }
    am["tool_calls"] = tcs;
    q["messages"].push_back(am);
    for (const ojson& c : tcs) q["messages"].push_back({ { "role", "tool" }, { "tool_call_id", c["id"] }, { "content", "pong: up, 41 ms" } });
    q["tool_choice"] = "auto";
    q.erase("parallel_tool_calls");
    q["max_tokens"] = 24;
    q["logprobs"] = true;
    q["top_logprobs"] = 2;
    *out = std::move(q);
    return true;
}
std::vector<std::string> p55_ext() {
    return { "--max-num-seqs", "4", "--max-num-batched-tokens", "256", "--max-model-len", "8192",
             "--override-chat-template", std::string(RAD_CHAT_FIXTURES) + "/qwen3.6/chat_template.jinja" };
}
}  /* namespace */

TEST(p55_rpf_warm_request_through_the_lanes_keeps_the_follow_up_one_process_cold) {
    REQUIRE(world().ok);
    /* mode 1 = RADIANCE_RPF=1 (every tool-call reply), 2 = RADIANCE_RPF=2 (only a body with "rpf": true: the in-process arm, the
     * second conversation is its control), 0 = unset */
    /* ppo: RADIANCE_PREFIX_PROMPT_ONLY=1 on both nodes (P55b, lever PPO: a closing request publishes its prompt's rows only) */
    struct Arm { const char* name; const char* cut; int lanes; int mode; bool kv; bool ppo; };
    for (const Arm a : { Arm{ "RPF=1, 2 lanes", "0,2", 2, 1, false, false }, Arm{ "RPF=1, 3 lanes, wrap-around", "1,3", 3, 1, true, false },
                         Arm{ "RPF=2 opt-in + control, 3 lanes", "1,3", 3, 2, true, false },
                         Arm{ "no RPF, 3 lanes, wrap-around", "1,3", 3, 0, true, false },
                         Arm{ "PPO, 3 lanes, wrap-around", "1,3", 3, 0, true, true },
                         Arm{ "RPF=1 + PPO, 3 lanes, wrap-around", "1,3", 3, 1, true, true } }) {
        std::vector<std::string> env = kSplitEnv;
        if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.ppo) env = cat(env, { "RADIANCE_PREFIX_PROMPT_ONLY=1" });
        Serving pp;
        if (a.mode) pp.lenv_more = { "RADIANCE_RPF=" + std::to_string(a.mode) };
        REQUIRE(pp.start(a.cut, cat(p55_ext(), { "--pp-lanes", std::to_string(a.lanes) }), env));
        /* conversations: mode 2 runs an opted-in one, then a second one (another system line) without the field */
        struct Conv { bool opt; std::string fin1; bool built = false, warm = false; D58Form ff{ "follow-up", kD58Chat, ojson::object(), -1 };
                      D58Reply got; double cached = 0; };
        std::vector<Conv> cv;
        cv.push_back({ a.mode == 2, "" });
        if (a.mode == 2) cv.push_back({ false, "" });
        for (size_t k = 0; k < cv.size(); ++k) {
            Conv& c = cv[k];
            ojson first = p55_first_body();
            if (k) first["messages"][0]["content"] = "You are the second operator. Use the tools.";
            if (c.opt) first["rpf"] = true;
            std::string hd, out;
            const int st1 = post_raw(pp.port, kD58Chat, first.dump(), &hd, &out);
            CHECK_EQ(st1, 200);
            const json r1 = json::parse(out, nullptr, false);
            c.fin1 = r1.is_object() ? r1.value(json::json_pointer("/choices/0/finish_reason"), std::string()) : std::string();
            CHECK_EQ(c.fin1, std::string("tool_calls"));
            ojson follow;
            c.built = p55_follow_body(first, out, &follow);
            CHECK(c.built);
            if (c.built) c.ff.body = follow;
            /* the client's tool time: where RPF acts, the warm request is served before the follow-up arrives (bounded wait) */
            const bool acts = a.mode == 1 || c.opt;
            c.warm = acts && pp.lead.wait_for("lever RPF: warm request " + std::to_string(k + 1) + " after", 120);
            if (!acts) std::this_thread::sleep_for(std::chrono::milliseconds(300));
            const double c0 = metric(get(pp.port, "/metrics"), "radiance:attn_cached_tokens_total");
            c.got = d58_ask(pp.port, c.ff);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            c.cached = metric(get(pp.port, "/metrics"), "radiance:attn_cached_tokens_total") - c0;
        }
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
        const size_t rpf_lines = count_of(llog, "lever RPF: warm request "), rpf_f = count_of(flog, "lever RPF");
        const size_t w1 = llog.find("lever RPF: warm request 1 after");
        const bool warm200 = w1 != std::string::npos && llog.find("status 200 in", w1) != std::string::npos;
        int differ = 0;
        for (size_t k = 0; k < cv.size(); ++k) {
            Conv& c = cv[k];
            /* one process serving that follow-up body alone, cold */
            Serving one;
            REQUIRE(one.start("", p55_ext()));
            const D58Reply want = d58_ask(one.port, c.ff);
            kill(one.lead.child.pid, SIGTERM);
            CHECK_EQ(one.lead.finish(60), 0);
            const bool same = c.got.status == 200 && c.got.why.empty() && want.status == 200 && want.why.empty() && d58_same(c.got, want);
            differ += !same;
            fprintf(stderr, "    P55 %-32s W(%s) conversation %zu%s: first finish '%s'; follow-up %s one process cold (prompt %lld tokens, "
                            "%zu token ids); attention-cached at the follow-up %.0f\n",
                    a.name, a.cut, k + 1, c.opt ? " (\"rpf\": true)" : "", c.fin1.c_str(), same ? "=" : "DIFFERS from",
                    c.got.view.value("prompt_tokens", -1LL), c.got.ids.size(), c.cached);
            if (!same) fprintf(stderr, "      pair: %s\n      one:  %s\n", d58_brief(c.got).c_str(), d58_brief(want).c_str());
            CHECK(same);
            CHECK(!c.got.ids.empty());
            if (a.mode == 1 || c.opt) CHECK(c.warm);
        }
        fprintf(stderr, "    P55 %-32s W(%s): warm request lines %zu (the first status 200: %s), follower RPF lines %zu; KV-copy checks %lld, "
                        "%lld differ; %zu E lines\n",
                a.name, a.cut, rpf_lines, warm200 ? "yes" : "no", rpf_f, checks, kdiff, elines);
        CHECK_EQ(elines, (size_t)0);
        CHECK_EQ(rpf_f, (size_t)0);
        if (a.mode) {
            CHECK(warm200);
            CHECK_EQ(rpf_lines, (size_t)1);   /* mode 1: one tool-call reply; mode 2: the opted-in one only */
        } else {
            CHECK_EQ(count_of(llog, "lever RPF"), (size_t)0);
        }
        CHECK_EQ(count_of(llog, "RADIANCE_PREFIX_PROMPT_ONLY=1 (tp8 loop P55b"), a.ppo ? (size_t)1 : (size_t)0);
        if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
        if (differ || elines || (a.mode && !warm200))
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
    }
}

/* tp8 loop P55b (PREFILL round 64): lever PPO (RADIANCE_PREFIX_PROMPT_ONLY=1, both nodes) on the mechanism it closes -- a follow-up
 * through a LONG reply. Token ids end to end (/completion), so the follow-up is the first request's prompt + its reply's tokens + 40
 * new ids, no re-render: P1 = 1,300 ids, a greedy 600-token reply (ignore_eos), then the follow-up's 24 greedy tokens. Without PPO the
 * reply's rows (written by DECODE steps) are in the prefix cache and the follow-up's hit runs through them; with PPO the cache holds
 * P1's rows only and the follow-up prefills the reply. At 3 lanes W(1,3) with the KV copy checked, each arm: the follow-up's tokens =
 * one process serving the follow-up alone (cold); its attention-cached tokens printed (PPO: at most P1's 1,300; without: past them --
 * on cards those adopted rows are a decode pass's bytes, not a prefill's: the exactness exposure PPO closes); the PPO arm's leader
 * names the lever once; 0 E lines; KV-copy checks 0 differ. */
TEST(p55b_ppo_a_follow_up_through_a_long_reply_hits_the_prompt_only_and_serves_one_process_tokens) {
    REQUIRE(world().ok);
    std::vector<int32_t> p1;
    for (int i = 0; i < 1300; ++i) p1.push_back(100 + (i * 37) % 200);
    const std::vector<std::string> ext = { "--max-num-seqs", "4", "--max-num-batched-tokens", "256", "--max-model-len", "4096" };
    std::vector<int32_t> want;
    std::vector<int32_t> follow_ref;
    for (int ppo = 0; ppo < 2; ++ppo) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (ppo) env = cat(env, { "RADIANCE_PREFIX_PROMPT_ONLY=1" });
        Serving pp;
        REQUIRE(pp.start("1,3", cat(ext, { "--pp-lanes", "3" }), env));
        const Drafted r1 = complete_drafted(pp.port, p1, 600);
        CHECK_EQ(r1.tok.size(), (size_t)600);
        std::vector<int32_t> follow = p1;
        follow.insert(follow.end(), r1.tok.begin(), r1.tok.end());
        for (int i = 0; i < 40; ++i) follow.push_back(150 + (i * 11) % 90);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        const double c0 = metric(get(pp.port, "/metrics"), "radiance:attn_cached_tokens_total");
        const Drafted r2 = complete_drafted(pp.port, follow, 24);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const double cached = metric(get(pp.port, "/metrics"), "radiance:attn_cached_tokens_total") - c0;
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        if (follow_ref != follow) {   /* the reference: one process serving this follow-up alone (the replies agree: greedy, same model) */
            Serving one;
            REQUIRE(one.start("", ext));
            want = complete_drafted(one.port, follow, 24).tok;
            kill(one.lead.child.pid, SIGTERM);
            CHECK_EQ(one.lead.finish(60), 0);
            follow_ref = follow;
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
        const bool same = !r2.tok.empty() && r2.tok == want;
        fprintf(stderr, "    P55b %-8s W(1,3) 3 lanes: reply %zu tokens; follow-up of %zu tokens %s one process cold (%zu tokens); attention-cached "
                        "at the follow-up %.0f (P1 %zu); KV-copy checks %lld, %lld differ; %zu E lines\n",
                ppo ? "PPO" : "control", r1.tok.size(), follow.size(), same ? "=" : "DIFFERS from", want.size(), cached, p1.size(), checks,
                kdiff, elines);
        CHECK(same);
        CHECK_EQ(elines, (size_t)0);
        CHECK(checks > 0);
        CHECK_EQ(kdiff, 0);
        CHECK_EQ(count_of(llog, "RADIANCE_PREFIX_PROMPT_ONLY=1 (tp8 loop P55b"), ppo ? (size_t)1 : (size_t)0);
        if (ppo) CHECK(cached <= (double)p1.size());
        if (!same || elines) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
    }
}

/* tp8 loop D59: D58's seventeen chat / messages forms with tools UNDER KV PRESSURE through the lanes -- Claude Code's sessions share
 * one system + tools head and each grows its own tail; when the pool is short the scheduler preempts by recompute, and a preempted
 * request here carries what D53 / D56's /completion cases never did: a tool-call grammar (lazy or whole-reply) part-way through its
 * reply, a lazy trigger, logprobs collected so far, a reasoning block open, an Anthropic stream that has announced blocks, a drafter's
 * state. Each arm starts at the largest host device size whose pool holds <= 8,700 tokens and >= 7,000 (one form of <= ~6,600
 * tokens fits, the set -- the ~6,100-token head shared + seventeen tails, ~8,700 -- does not) and serves D58's set (both heads alone, all seventeen at once, two
 * alone again); every reply = one process serving that form alone on the default pool (D58's reference): the view and the logprob
 * ids / values / top-2. Arms: one process, 2 lanes W(0,2), 3 lanes W(1,3) and BEST's shape + the scheduler levers (SRF 2 +
 * PUB_PROMPT 2 + HOLD 5000 + LANE_ROOM; the KV copy checked), the same at BEST's own grid, the DSpark-drafted fixture at BEST's
 * shape + the levers. Checks: 0
 * differ, all 200, KV copy 0 differ, 0 E lines, and the pool was reached (preemptions > 0 in the one-process arm). Runs at
 * RAD_TEST_LEVEL >= 2 only (skipped in the default suite run). */
namespace {
/* the largest pool <= kD59Top (the set's own demand is ~8,700 tokens: the shared head + seventeen tails), and at least kD59Min (one
 * form, <= ~6,600 tokens, fits); one MiB of host device moves the pool ~500 tokens in one process, ~800-900 at two lanes */
constexpr long long kD59Top = 8700, kD59Min = 7000;
}  /* namespace */

TEST(d59_chat_and_anthropic_forms_with_tools_under_kv_pressure_serve_one_process_replies) {
    /* ~15 min (the pool's thrash serialises the set: one process 14 preemptions, 134 s of wall): a pre-publication identity run, not
     * every suite run's */
    if (radtest::level() < 2) SKIP("a pre-publication identity case: RAD_TEST_LEVEL=2 RAD_TEST_FILTER=d59 runs it (~15 min)");
    REQUIRE(world().ok);
    REQUIRE(worldds().ok);
    const std::vector<D58Form> forms = d58_forms();
    REQUIRE_EQ(forms.size(), (size_t)17);
    const char* only = std::getenv("PP_E2E_D59_ARM");   /* a debugging aid: the arms whose name holds this text */
    struct Arm { const char* name; const char* cut; int lanes; bool best, sched, ds, kv, grid; };
    long long pre_all = 0, pre_one = -1;
    for (const Arm a : { Arm{ "one process", "", 0, false, false, false, false, false },
                         Arm{ "2 lanes", "0,2", 2, false, false, false, false, false },
                         Arm{ "3 lanes, wrap-around", "1,3", 3, false, false, false, true, false },
                         Arm{ "BEST's shape + the scheduler levers", "1,3", 4, true, true, false, true, false },
                         Arm{ "BEST's shape + levers at BEST's grid", "1,3", 4, true, true, false, true, true },
                         Arm{ "drafted, BEST's shape + the scheduler levers", "1,3", 4, true, true, true, true, false } }) {
        if (only && !std::strstr(a.name, only)) continue;
        const D58Ref& ref = d58_reference(a.ds ? 1 : 0, forms);
        REQUIRE(ref.ok);
        std::vector<std::string> env = a.lanes ? kSplitEnv : std::vector<std::string>{};
        if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kD58Best);
        if (a.sched) env = cat(env, kD58Sched);
        if (a.grid) env = cat(env, kD58GridEnv);
        std::vector<std::string> ex = a.ds ? cat(d58_ext(), kD58Spec) : d58_ext();
        if (a.grid) ex = cat(ex, kD58GridArgs);
        if (a.lanes) ex = cat(ex, { "--pp-lanes", std::to_string(a.lanes) });
        const std::string model = a.ds ? worldds().llama_rad : std::string();
        auto pool_at = [&](int mib) -> long long {
            Serving pr;
            pr.model = model;
            if (!pr.start(a.cut, ex, cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib) }))) return -1;
            const long long p = pool_in(pr.lead.output());
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            if (a.lanes) pr.fol.finish(30);
            return p;
        };
        int lo = 96, hi = 256;   /* one process: 134 MiB held 8,688 tokens; two lanes: 127 MiB 9,200 */
        long long plo = pool_at(lo), phi = pool_at(hi);
        if (!(plo <= kD59Top && phi > kD59Top))
            fprintf(stderr, "    D59 %s: pools %lld / %lld tokens at %d / %d MiB do not bracket %lld\n", a.name, plo, phi, lo, hi, kD59Top);
        REQUIRE(plo <= kD59Top && phi > kD59Top);
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            const long long p = pool_at(m);
            if (p > kD59Top) { hi = m; phi = p; } else { lo = m; plo = p; }
        }
        if (plo < kD59Min) fprintf(stderr, "    D59 %s: the largest pool <= %lld is %lld tokens (%d MiB)\n", a.name, kD59Top, plo, lo);
        REQUIRE(plo >= kD59Min);
        Serving pp;
        pp.model = model;
        REQUIRE(pp.start(a.cut, ex, cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(lo) })));
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<D58Reply> got = d58_set(pp.port, forms);
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));   /* every lane's idle publish of its metrics */
        const std::string mt = get(pp.port, "/metrics");
        const double pre = metric(mt, "vllm:num_preemptions_total"), hit = metric(mt, "radiance:attn_cached_tokens_total");
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        if (a.lanes) CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = a.lanes ? pp.fol.output() : std::string();
        int differ = 0, failed = 0;
        for (size_t s = 0; s < got.size(); ++s) {
            const size_t i = d58_form_of(s, forms.size());
            if (got[s].status != 200 || !got[s].why.empty()) {
                ++failed;
                fprintf(stderr, "    D59 %s slot %zu form %zu '%s': HTTP %d %s\n", a.name, s, i, forms[i].name, got[s].status, got[s].why.c_str());
                continue;
            }
            if (d58_same(got[s], ref.alone[i])) continue;
            ++differ;
            size_t j = 0;
            while (j < got[s].ids.size() && j < ref.alone[i].ids.size() && got[s].ids[j] == ref.alone[i].ids[j]) ++j;
            fprintf(stderr, "    D59 %s slot %zu form %zu '%s' differs (token ids %zu vs %zu, the first difference at %zu):\n      %s\n      %s\n",
                    a.name, s, i, forms[i].name, got[s].ids.size(), ref.alone[i].ids.size(), j, d58_brief(got[s]).c_str(),
                    d58_brief(ref.alone[i]).c_str());
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
        if (const char* dd = std::getenv("PP_E2E_D59_LOGS")) {
            const std::string base = std::string(dd) + "/d59-" + std::to_string(a.lanes) + (a.best ? "-best" : "") + (a.grid ? "-grid" : "") +
                                     (a.ds ? "-ds" : "");
            tiny::write_text(base + "-leader.log", llog);
            if (a.lanes) tiny::write_text(base + "-follower.log", flog);
        }
        fprintf(stderr, "    D59 %-44s W(%s): pool %lld tokens (%d MiB), %.0f preemption(s), wall %.1f s, attention-cached %.0f; %d of %zu "
                        "replies differ from one process alone, %d not served; KV-copy checks %lld, %lld differ; %zu E lines\n",
                a.name, a.cut, plo, lo, pre, wall, hit, differ, got.size(), failed, checks, kdiff, elines);
        CHECK_EQ(differ, 0);
        CHECK_EQ(failed, 0);
        CHECK_EQ(elines, (size_t)0);
        if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
        if (!a.lanes) pre_one = (long long)pre;
        pre_all += pre > 0 ? (long long)pre : 0;
        if (differ || failed || elines)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
    }
    fprintf(stderr, "    D59 preemptions: one process %lld, all arms %lld\n", pre_one, pre_all);
    if (!only) CHECK(pre_one > 0);   /* the set reaches the pool */
}

/* ================================================================== tp8 loop item 7: the failure bound
 * (a) a frozen or killed node takes the pair down within seconds (the link's heartbeat: RADIANCE_PP_DEAD_MS, 2 s here);
 * (b) RADIANCE_STUCK_EXIT_S: a node whose step / follower loop waits forever (RADIANCE_DEBUG_HANG_STEP stands in for a
 *     card wait that never returns) keeps its heartbeat alive -- without the watchdog the request and both processes hang
 *     for good, with it the stuck node ends with exit 70, the other goes down with it, the request ends;
 * (c) the watchdog set but not firing changes nothing: one process's tokens and KL recordings at 1 / 2 / 3 lanes and at a
 *     wrap-around cut, an idle pair past the limit stays up, a clean stop exits 0. */
namespace {

/* /completion with a bound on the wait: `ended` false when nothing (not even a close) came within `timeout_s` */
struct Timed { int status = -2; size_t n = 0; bool ended = false; std::chrono::steady_clock::time_point at; };
Timed complete_timed(int port, const std::vector<int32_t>& prompt, int n, int timeout_s) {
    const json b = { { "prompt", prompt }, { "n_predict", n }, { "temperature", 0.0 }, { "ignore_eos", true },
                     { "return_tokens", true } };
    Call c;
    Timed t;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
    if (!c.send(port, "/completion", b.dump())) { t.ended = true; t.status = -1; t.at = std::chrono::steady_clock::now(); return t; }
    std::string raw;
    char buf[16384];
    for (;;) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(end - std::chrono::steady_clock::now()).count();
        if (left <= 0) break;
        pollfd pf{ c.fd, POLLIN, 0 };
        const int pr = ::poll(&pf, 1, (int)std::min<long long>(left, 200));
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) continue;
        const ssize_t r = ::recv(c.fd, buf, sizeof buf, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { t.ended = true; break; }
        raw.append(buf, (size_t)r);
    }
    t.at = std::chrono::steady_clock::now();
    if (!t.ended) return t;
    const size_t h = raw.find("\r\n\r\n");
    t.status = raw.compare(0, 9, "HTTP/1.1 ") == 0 && h != std::string::npos ? std::atoi(raw.c_str() + 9) : -1;
    if (h != std::string::npos) {
        const json j = json::parse(raw.substr(h + 4), nullptr, false);
        if (j.is_object() && j.contains("tokens")) t.n = j["tokens"].size();
    }
    return t;
}

double secs(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

/* A Proc's exit with the time it took from `t0`; `timed_out` when it had to be killed (it did not end by itself). */
struct Ended { int status = -1; double s = 0; bool timed_out = false; };
Ended finish_from(Proc& p, std::chrono::steady_clock::time_point t0, int timeout_s) {
    const auto a = std::chrono::steady_clock::now();
    Ended e;
    e.status = p.finish(timeout_s);
    const auto b = std::chrono::steady_clock::now();
    e.timed_out = secs(a, b) >= (double)timeout_s - 0.05;
    e.s = secs(t0, b);
    return e;
}

}  /* namespace */

TEST(a_frozen_or_killed_node_takes_the_pair_down_within_seconds) {
    REQUIRE(world().ok);
    const std::vector<int32_t> p = prompt_ids(21, 50);
    struct Arm { const char* name; bool leader; int sig; };
    for (const Arm a : { Arm{ "follower SIGSTOP", false, SIGSTOP }, Arm{ "leader SIGKILL", true, SIGKILL },
                         Arm{ "leader SIGSTOP", true, SIGSTOP } }) {
        Serving sv;
        REQUIRE(sv.start("0,2"));
        std::future<Timed> req = std::async(std::launch::async, [&] { return complete_timed(sv.port, p, 4000, 30); });
        std::this_thread::sleep_for(std::chrono::milliseconds(800));
        Proc& hit = a.leader ? sv.lead : sv.fol;
        Proc& other = a.leader ? sv.fol : sv.lead;
        const auto t0 = std::chrono::steady_clock::now();
        ::kill(hit.child.pid, a.sig);
        const Ended o = finish_from(other, t0, 20);
        if (a.leader && a.sig == SIGSTOP) ::kill(hit.child.pid, SIGKILL);   /* a frozen leader holds its clients' sockets */
        const Timed r = req.get();
        fprintf(stderr, "    %-17s: the other node exited %d after %.2f s%s; the request %s after %.2f s (status %d, %zu tokens)\n",
                a.name, o.status, o.s, o.timed_out ? " (KILLED by the test: it did not end)" : "",
                r.ended ? "ended" : "DID NOT END", secs(t0, r.at), r.status, r.n);
        CHECK(!o.timed_out);
        CHECK(o.status != 0);
        CHECK(o.s < 10.0);   /* RADIANCE_PP_DEAD_MS 2000 + the loop's notice */
        CHECK(r.ended);
        CHECK(r.status != 200 || r.n < 4000);
        if (!a.leader) CHECK(secs(t0, r.at) < 10.0);   /* the leader answers it (a killed / frozen leader cannot) */
        if (!a.leader && a.sig == SIGSTOP) ::kill(hit.child.pid, SIGKILL);
        (void)hit.finish(10);
    }
}

TEST(stuck_exit_ends_a_pair_whose_loop_hangs_and_without_it_everything_waits) {
    REQUIRE(world().ok);
    const std::vector<int32_t> p = prompt_ids(21, 50);
    /* hang: 0 leader / one process, 1 follower; term: a SIGTERM to the stuck node right after its hang line (docker stop of a
     * wedged node: lq230 / F66 needed SIGKILL) */
    struct Arm { const char* name; const char* cut; const char* lanes; int hang; bool watch; bool term = false; };
    const Arm arms[] = {
        { "one process, watchdog 2 s", "", "", 0, true },
        { "leader W(0,2), watchdog 2 s", "0,2", "1", 0, true },
        { "follower W(0,2), watchdog 2 s", "0,2", "1", 1, true },
        { "leader W(1,3) 2 lanes, watchdog 2 s", "1,3", "2", 0, true },
        { "follower W(1,3) 3 lanes, watchdog 2 s", "1,3", "3", 1, true },
        { "leader W(0,2) + SIGTERM, watchdog 2 s", "0,2", "1", 0, true, true },
        { "follower W(1,3) 2 lanes + SIGTERM, wd 2 s", "1,3", "2", 1, true, true },
        { "leader W(0,2), no watchdog", "0,2", "1", 0, false },
        { "follower W(0,2), no watchdog", "0,2", "1", 1, false },
        { "leader W(0,2) + SIGTERM, no watchdog", "0,2", "1", 0, false, true },
    };
    for (const Arm& a : arms) {
        Serving sv;
        const bool pp = *a.cut != 0;
        const std::string hang = "RADIANCE_DEBUG_HANG_STEP=20";
        std::vector<std::string> env;
        if (a.watch) env.push_back("RADIANCE_STUCK_EXIT_S=2");
        (a.hang == 0 ? sv.lenv_more : sv.fenv_more).push_back(hang);
        /* one lane at the shape's two sequences (the kill case's form); more lanes as the lanes cases run them */
        std::vector<std::string> extra;
        if (!pp) extra = { "--max-num-seqs", "6" };
        else if (std::strcmp(a.lanes, "1") != 0) extra = { "--max-num-seqs", "6", "--pp-lanes", a.lanes };
        REQUIRE(sv.start(a.cut, extra, env));
        std::future<Timed> req = std::async(std::launch::async, [&] { return complete_timed(sv.port, p, 4000, a.watch ? 30 : 8); });
        Proc& stuck = a.hang == 0 ? sv.lead : sv.fol;
        Proc& other = a.hang == 0 ? sv.fol : sv.lead;
        const bool hung = stuck.wait_for("stops here after", 30);
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(hung);
        if (!hung) { fprintf(stderr, "    %s: no hang line\n%s\n", a.name, tail(stuck.output()).c_str()); continue; }
        if (a.term) ::kill(stuck.child.pid, SIGTERM);
        if (a.watch) {
            const Ended s = finish_from(stuck, t0, 20);
            const Ended o = pp ? finish_from(other, t0, 20) : Ended{};
            const Timed r = req.get();
            fprintf(stderr, "    %-40s: the stuck node exited %d after %.2f s%s, the other %d after %.2f s%s; the request %s after "
                            "%.2f s (status %d, %zu tokens)\n", a.name, s.status, s.s, s.timed_out ? " (KILLED)" : "",
                    o.status, o.s, o.timed_out ? " (KILLED)" : "", r.ended ? "ended" : "DID NOT END", secs(t0, r.at), r.status, r.n);
            CHECK(!s.timed_out);
            CHECK_EQ(s.status, 70);
            CHECK(s.s < 6.0);   /* 2 s + a poll of 250 ms + the link fail's bound */
            CHECK(stuck.output().find("no progress for") != std::string::npos);
            if (pp) {
                CHECK(!o.timed_out);
                CHECK(o.status != 0);
                CHECK(o.s < 8.0);
            }
            CHECK(r.ended);
            CHECK(r.status != 200 || r.n < 4000);
            CHECK(secs(t0, r.at) < 8.0);
        } else {
            /* the negative control: the hook really hangs, and nothing else ends it */
            const Timed r = req.get();
            const bool s_up = ::kill(stuck.child.pid, 0) == 0, o_up = !pp || ::kill(other.child.pid, 0) == 0;
            fprintf(stderr, "    %-40s: %.1f s after the hang the request %s, the stuck node %s, the other %s\n", a.name,
                    secs(t0, r.at), r.ended ? "ENDED" : "still waits", s_up ? "up" : "GONE", o_up ? "up" : "GONE");
            if (!a.term) CHECK(!r.ended);   /* a SIGTERM stops the transport (its connections may close): the PROCESS is the point */
            CHECK(s_up);
            if (!a.term) CHECK(o_up);
            CHECK(stuck.output().find("no progress for") == std::string::npos);
        }
    }
}

TEST(stuck_exit_set_but_not_firing_serves_one_process_tokens_and_stops_cleanly) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> ref;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }));
        ref = greedy_set(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
    }
    REQUIRE(!ref.empty());
    for (const auto& r : ref) REQUIRE(!r.empty());
    struct Arm { const char* cut; const char* lanes; };
    for (const Arm a : { Arm{ "", "" }, Arm{ "0,2", "1" }, Arm{ "1,3", "1" }, Arm{ "1,3", "2" }, Arm{ "1,3", "3" } }) {
        Serving sv;
        const bool pp = *a.cut != 0;
        /* one lane at the shape's two sequences (the kill case's form); more lanes as the lanes cases run them */
        std::vector<std::string> extra;
        if (!pp) extra = { "--max-num-seqs", "6" };
        else if (std::strcmp(a.lanes, "1") != 0) extra = { "--max-num-seqs", "6", "--pp-lanes", a.lanes };
        REQUIRE(sv.start(a.cut, extra, { "RADIANCE_STUCK_EXIT_S=2" }));
        std::this_thread::sleep_for(std::chrono::milliseconds(3000));   /* idle past the limit: an idle loop iterates */
        const auto got = greedy_set(sv.port);
        std::this_thread::sleep_for(std::chrono::milliseconds(2500));
        const auto again = greedy_set(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        const int ls = sv.lead.finish(60), fs = pp ? sv.fol.finish(30) : 0;
        const std::string llog = sv.lead.output();
        fprintf(stderr, "    %s%s lanes %s, RADIANCE_STUCK_EXIT_S=2: tokens %s / %s (after 3 s / 2.5 s idle); exits %d / %d\n",
                pp ? "W(" : "one process", pp ? (std::string(a.cut) + ")").c_str() : "", pp ? a.lanes : "-",
                got == ref ? "identical" : "DIFFERENT", again == ref ? "identical" : "DIFFERENT", ls, fs);
        CHECK(got == ref);
        CHECK(again == ref);
        CHECK_EQ(ls, 0);
        CHECK_EQ(fs, 0);
        CHECK(llog.find("RADIANCE_STUCK_EXIT_S=2: the ") != std::string::npos);
        CHECK(llog.find("no progress for") == std::string::npos);
        if (pp) CHECK(sv.fol.output().find("RADIANCE_STUCK_EXIT_S=2: the follower loop's watchdog") != std::string::npos);
    }
    /* KL recordings: the pipeline with the watchdog on both nodes = one process */
    tiny::TempDir d("pp_stuck");
    const std::string one = record_single(d / "single");
    REQUIRE(!one.empty());
    for (const char* cut : { "1,3", "0,2" }) {
        const std::string out = d / (std::string("pp") + cut[0]);
        const PipeRun pr = record_pipeline(out, cut, { "RADIANCE_STUCK_EXIT_S=2" }, {}, {}, { "RADIANCE_STUCK_EXIT_S=2" });
        std::string why;
        const bool same = pr.leader == 0 && pr.follower == 0 && same_recording(one, out, &why);
        fprintf(stderr, "    KL W(%s) with the watchdog on both: %s%s (exits %d / %d)\n", cut, same ? "identical" : "DIFFERENT ",
                same ? "" : why.c_str(), pr.leader, pr.follower);
        CHECK(same);
    }
}

/* tp8 loop H1 (QUEUE H1, part 1): STATE AT A CUT -- window snapshots saved and restored on BOTH nodes (REVIEW-S6 O3: until
 * now no host family reached pp_ck_list / pp_ck_apply; n_ck was 0 in every pp_e2e run). The tiny llama under
 * RADIANCE_LLAMA_TEST_SWA=24 attends a 24-token causal window on its odd layers, their K / V in a RAD_KV_WINDOW group of
 * their own, so the prefix cache takes window snapshots (--checkpoint-interval 64: at every 64-row chunk end, and the
 * exact grid's tail) and a hit resumes the windowed layers from a checkpoint slot. W(1,3) and W(2,4) are wrap-around cuts
 * where each node holds an odd and an even layer: every snapshot's window pages exist on both nodes, the follower takes
 * the leader's restores / saves off the step frame. Claims: (1) the windowed model's KL recordings at W(1,3) / W(2,4) at
 * one and two lanes = one process's (the window group's block tables cross with the step); (2) the greedy tokens of three
 * requests alone (300 tokens, the same + 40, the first again: hits on snapshots), a probe that resumes at the 256 snapshot
 * with a 16-row tail (its tokens + probabilities: even the LAST layer's restored window rows reach its logits) and three at once,
 * with the cache on, at
 * W(1,3) one lane, W(1,3) two lanes, W(2,4) two and three lanes = one process's with the cache OFF (a hit restored exact),
 * and the alone requests' attention-cached tokens = one process's with the cache on (the same hits); (3) the follower's
 * stop line names the restores and saves it mirrored, both > 0, with window blocks in them. */
TEST(h1_window_snapshots_at_a_cut_restore_on_both_nodes_and_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> swa = { "RADIANCE_LLAMA_TEST_SWA=24" };
    const std::vector<std::string> ck = { "--checkpoint-interval", "64" };
    /* (1) KL recordings */
    {
        tiny::TempDir d("pp_h1");
        World& w = world();
        std::string log;
        const std::string one = d / "single";
        const int st = tiny::run(engine_argv(w.llama_rad, cat(cat({ "--kld-record", one, "--kld-corpus", w.corpus }, shape()),
                                                             { "--max-num-seqs", "6" })),
                                 engine_env(swa), &log, 240);
        if (st != 0) fprintf(stderr, "    windowed single run exited %d:\n%s\n", st, tail(log).c_str());
        REQUIRE_EQ(st, 0);
        struct Arm { const char* cut; std::vector<std::string> lanes; };
        for (const Arm& a : { Arm{ "1,3", {} }, Arm{ "2,4", kLanes2 } }) {
            const std::string out = d / (std::string("pp-") + a.cut + "-" + std::to_string(a.lanes.size()));
            const PipeRun pr = record_pipeline(out, a.cut, swa, a.lanes, a.lanes, swa);
            std::string why;
            const bool same = pr.leader == 0 && pr.follower == 0 && same_recording(one, out, &why);
            fprintf(stderr, "    H1 KL W(%s) %s, window 24 on the odd layers: %s%s (exits %d / %d)\n", a.cut,
                    a.lanes.empty() ? "one lane" : "two lanes", same ? "identical" : "DIFFERENT ", same ? "" : why.c_str(),
                    pr.leader, pr.follower);
            if (!same) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(pr.llog).c_str(), tail(pr.flog).c_str());
            CHECK(same);
        }
    }
    /* (2) + (3) prefix hits on window snapshots */
    const std::vector<int32_t> base = prompt_ids(61, 300);
    std::vector<int32_t> longer = base;
    const std::vector<int32_t> more = prompt_ids(62, 40);
    longer.insert(longer.end(), more.begin(), more.end());
    const std::vector<int32_t> other = prompt_ids(63, 200);
    auto run = [&](int port, double* hit_alone) {
        std::vector<std::vector<int32_t>> out;
        out.push_back(complete(port, base, 16));
        out.push_back(complete(port, longer, 16));
        out.push_back(complete(port, base, 8));
        /* a probe: base cut 10 ids past its 256 snapshot + 6 new ids (resumes AT 256 under exact's 16-row margin), so its last
         * prompt rows and replies attend restored window rows on EVERY windowed layer, the last one included; its tokens and a
         * hash of every n_probs 3 probability */
        {
            std::vector<int32_t> pr(base.begin(), base.begin() + 266);
            for (int32_t x : prompt_ids(64, 6)) pr.push_back(x);
            const json b = { { "prompt", pr }, { "n_predict", 6 }, { "temperature", 0.0 }, { "ignore_eos", true },
                             { "return_tokens", true }, { "n_probs", 3 } };
            Call call;
            std::string body;
            const json j = call.send(port, "/completion", b.dump()) && call.read(&body) == 200 ? json::parse(body, nullptr, false)
                                                                                              : json();
            std::vector<int32_t> o = j.is_object() && j.contains("tokens") ? j["tokens"].get<std::vector<int32_t>>()
                                                                            : std::vector<int32_t>{};
            if (!o.empty()) o.push_back((int32_t)std::hash<std::string>{}(j.value("completion_probabilities", json::array()).dump()));
            out.push_back(o);
        }
        *hit_alone = metric(get(port, "/metrics"), "radiance:attn_cached_tokens_total");
        std::vector<std::future<std::vector<int32_t>>> f;
        for (const std::vector<int32_t>* p : std::vector<const std::vector<int32_t>*>{ &longer, &other, &base })
            f.push_back(std::async(std::launch::async, [port, p] { return complete(port, *p, 12); }));
        for (auto& x : f) out.push_back(x.get());
        return out;
    };
    std::vector<std::vector<int32_t>> cold, warm;
    double hit_cold = -1, hit_one = -1;
    for (int cache = 0; cache < 2; ++cache) {
        Serving sv;
        REQUIRE(sv.start("", cat(cat({ "--max-num-seqs", "6" }, ck), cache ? std::vector<std::string>{}
                                                                             : std::vector<std::string>{ "--no-prefix-cache" }),
                         swa));
        (cache ? warm : cold) = run(sv.port, cache ? &hit_one : &hit_cold);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
    }
    int wd = 0;
    for (size_t i = 0; i < cold.size(); ++i) { CHECK(!cold[i].empty()); if (cold[i] != warm[i]) ++wd; }
    fprintf(stderr, "    H1 one process, window 24: attention-cached tokens alone %.0f with the cache (%.0f without); %d of %zu "
                    "requests differ from the cache-off run\n", hit_one, hit_cold, wd, cold.size());
    CHECK_EQ(wd, 0);
    CHECK(hit_one > 0);
    struct Arm { const char* cut; std::vector<std::string> lanes; };
    const std::vector<std::string> kLanes3 = { "--max-num-seqs", "6", "--pp-lanes", "3" };
    for (const Arm& a : { Arm{ "1,3", { "--max-num-seqs", "6" } }, Arm{ "1,3", kLanes2 }, Arm{ "2,4", kLanes2 },
                          Arm{ "2,4", kLanes3 } }) {
        Serving sv;
        REQUIRE(sv.start(a.cut, cat(a.lanes, ck), swa));
        double hit = -1;
        const std::vector<std::vector<int32_t>> got = run(sv.port, &hit);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string flog = sv.fol.output();
        int differ = 0;
        REQUIRE_EQ(cold.size(), got.size());
        for (size_t i = 0; i < cold.size(); ++i) if (cold[i] != got[i]) ++differ;
        long long rs = -1, sa = -1, wb = -1;
        const size_t at = flog.find("checkpoint restore(s) and ");
        if (at != std::string::npos) {
            const size_t ls = flog.rfind("follower: ", at);
            if (ls != std::string::npos)
                std::sscanf(flog.c_str() + ls, "follower: %lld checkpoint restore(s) and %lld save(s) mirrored from the leader's "
                                               "steps, %lld window", &rs, &sa, &wb);
        }
        fprintf(stderr, "    H1 W(%s) %s lane(s), window 24: %d of %zu requests differ from one process (cache off); "
                        "attention-cached alone %.0f (one process %.0f); the follower mirrored %lld restore(s), %lld save(s), "
                        "%lld window block(s)\n", a.cut, a.lanes.size() > 2 ? a.lanes[3].c_str() : "1", differ, cold.size(),
                hit, hit_one, rs, sa, wb);
        if (differ || rs <= 0) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(sv.lead.output()).c_str(),
                                       tail(flog).c_str());
        CHECK_EQ(differ, 0);
        CHECK_EQ(hit, hit_one);
        CHECK(rs > 0);
        CHECK(sa > 0);
        CHECK(wb > 0);
        CHECK(flog.find("NOT the owner's bytes") == std::string::npos);
    }
}

/* tp8 loop H1 part 2: CONV STATE AT A CUT -- the tiny llama under RADIANCE_LLAMA_TEST_NGRAM=0,2: layers 0 and 2 each add a row of a
 * 64-row table addressed by a 2-gram hash of the token ids (ngram_ids over a RAD_KV_CONV window of the committed ids: DeepSeek's
 * Engram form), so every snapshot carries a CONV window and, at W(1,3) / W(2,4), each node holds one such layer (0 the leader's,
 * 2 the follower's). --checkpoint-interval 64; three requests alone (300 tokens, the same + 40, the first again), a probe resuming
 * AT the 256 snapshot (its tokens + every n_probs 3 probability: the first new row's 2-gram reads the restored window) and three at
 * once: one process with the cache on = with it off; the pipeline at W(1,3) one / two lanes and W(2,4) two / three lanes = one
 * process (cache off), attention-cached = one process's, the follower mirrored restores and saves. */
TEST(h1b_conv_windows_at_a_cut_restore_on_both_nodes_and_serve_one_process_tokens) {
    REQUIRE(worldng().ok);
    const std::vector<std::string> ng = { "RADIANCE_LLAMA_TEST_NGRAM=0,2" };
    const std::vector<std::string> ck = { "--checkpoint-interval", "64" };
    const std::vector<int32_t> base = prompt_ids(81, 300);
    std::vector<int32_t> longer = base;
    for (int32_t t : prompt_ids(82, 40)) longer.push_back(t);
    const std::vector<int32_t> other = prompt_ids(83, 200);
    auto run = [&](int port, double* hit_alone) {
        std::vector<std::vector<int32_t>> out;
        out.push_back(complete(port, base, 16));
        out.push_back(complete(port, longer, 16));
        out.push_back(complete(port, base, 8));
        {
            std::vector<int32_t> pr(base.begin(), base.begin() + 266);
            for (int32_t x : prompt_ids(84, 6)) pr.push_back(x);
            const json b = { { "prompt", pr }, { "n_predict", 6 }, { "temperature", 0.0 }, { "ignore_eos", true },
                             { "return_tokens", true }, { "n_probs", 3 } };
            Call call;
            std::string body;
            const json j = call.send(port, "/completion", b.dump()) && call.read(&body) == 200 ? json::parse(body, nullptr, false)
                                                                                              : json();
            std::vector<int32_t> o = j.is_object() && j.contains("tokens") ? j["tokens"].get<std::vector<int32_t>>()
                                                                            : std::vector<int32_t>{};
            if (!o.empty()) o.push_back((int32_t)std::hash<std::string>{}(j.value("completion_probabilities", json::array()).dump()));
            out.push_back(o);
        }
        *hit_alone = metric(get(port, "/metrics"), "radiance:attn_cached_tokens_total");
        std::vector<std::future<std::vector<int32_t>>> f;
        for (const std::vector<int32_t>* p : std::vector<const std::vector<int32_t>*>{ &longer, &other, &base })
            f.push_back(std::async(std::launch::async, [port, p] { return complete(port, *p, 12); }));
        for (auto& x : f) out.push_back(x.get());
        return out;
    };
    std::vector<std::vector<int32_t>> cold, warm;
    double hit_cold = -1, hit_one = -1;
    for (int cache = 0; cache < 2; ++cache) {
        Serving sv;
        sv.model = worldng().llama_rad;
        REQUIRE(sv.start("", cat(cat({ "--max-num-seqs", "6" }, ck), cache ? std::vector<std::string>{}
                                                                             : std::vector<std::string>{ "--no-prefix-cache" }),
                         ng));
        (cache ? warm : cold) = run(sv.port, cache ? &hit_one : &hit_cold);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
    }
    int wd = 0;
    for (size_t i = 0; i < cold.size(); ++i) { CHECK(!cold[i].empty()); if (cold[i] != warm[i]) ++wd; }
    fprintf(stderr, "    H1b one process, 2-gram CONV on layers 0 / 2: attention-cached tokens alone %.0f with the cache (%.0f without); %d of "
                    "%zu requests differ from the cache-off run\n", hit_one, hit_cold, wd, cold.size());
    CHECK_EQ(wd, 0);
    CHECK(hit_one > 0);
    struct Arm { const char* cut; std::vector<std::string> lanes; };
    const std::vector<std::string> kLanes3 = { "--max-num-seqs", "6", "--pp-lanes", "3" };
    for (const Arm& a : { Arm{ "1,3", { "--max-num-seqs", "6" } }, Arm{ "1,3", kLanes2 }, Arm{ "2,4", kLanes2 },
                          Arm{ "2,4", kLanes3 } }) {
        Serving sv;
        sv.model = worldng().llama_rad;
        REQUIRE(sv.start(a.cut, cat(a.lanes, ck), ng));
        double hit = -1;
        const std::vector<std::vector<int32_t>> got = run(sv.port, &hit);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string flog = sv.fol.output();
        int differ = 0;
        REQUIRE_EQ(cold.size(), got.size());
        for (size_t i = 0; i < cold.size(); ++i) if (cold[i] != got[i]) ++differ;
        long long rs = -1, sa = -1, wb = -1;
        if (const size_t at = flog.find("checkpoint restore(s) and "); at != std::string::npos) {
            const size_t ls = flog.rfind("follower: ", at);
            if (ls != std::string::npos)
                std::sscanf(flog.c_str() + ls, "follower: %lld checkpoint restore(s) and %lld save(s) mirrored from the leader's "
                                               "steps, %lld window", &rs, &sa, &wb);
        }
        fprintf(stderr, "    H1b W(%s) %s lane(s), 2-gram CONV on layers 0 / 2: %d of %zu requests differ from one process (cache off); "
                        "attention-cached alone %.0f (one process %.0f); the follower mirrored %lld restore(s), %lld save(s)\n", a.cut,
                a.lanes.size() > 2 ? a.lanes[3].c_str() : "1", differ, cold.size(), hit, hit_one, rs, sa);
        if (differ || rs <= 0) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(sv.lead.output()).c_str(), tail(flog).c_str());
        CHECK_EQ(differ, 0);
        CHECK_EQ(hit, hit_one);
        CHECK(rs > 0);
        CHECK(sa > 0);
    }
}

/* tp8 loop H1 part 2 + lever TI AT A CUT (loop FINDINGS F27's class): RADIANCE_LLAMA_TEST_NGRAM=0,2 in lever G's geometry (engine_e2e
 * lever_g_a_turn_resumed_at_a_fine_tail's, scaled the same: --checkpoint-interval 512, --prefill-span 2, --max-num-batched-tokens 1088,
 * RADIANCE_SCHED_TAIL_GRID=256) with RADIANCE_SCHED_TAIL_INNER=1: a prompt's tail snapshot lies INSIDE its last chunk (lever G's fine
 * tail), so the CONV window saved there is patched from the step's token ids (rad_ckpt_conv_src) -- on the leader in save_checkpoints,
 * on the follower in pp_ck_apply from its own ids. A conversation (2,000 tokens, + 500, + 700, the last again): each later request
 * resumes at the previous prompt's fine tail (cache_n = 1792 / 2304 / 3072) and returns, token and probability, a cold run's of the
 * same prompt (one process, no prefix cache), at W(1,3) and W(2,4) two lanes and in one process with the cache. */
TEST(h1b_ti_conv_patch_at_a_cut_resumes_a_fine_tail_with_one_process_tokens) {
    REQUIRE(worldng().ok);
    std::vector<int32_t> a = prompt_ids(91, 2000), bb = a, c;
    for (int32_t t : prompt_ids(92, 500)) bb.push_back(t);
    c = bb;
    for (int32_t t : prompt_ids(93, 700)) c.push_back(t);
    const std::vector<std::string> env = { "RADIANCE_LLAMA_TEST_NGRAM=0,2", "RADIANCE_SCHED_TAIL_GRID=256", "RADIANCE_SCHED_TAIL_INNER=1" };
    const std::vector<std::string> geo = { "--checkpoint-interval", "512", "--prefill-span", "2", "--max-num-batched-tokens", "1088",
                                           "--max-model-len", "4096", "--max-num-seqs", "4" };
    auto post = [](int port, const std::vector<int32_t>& p, int n) {
        const json b = { { "prompt", p }, { "n_predict", n }, { "temperature", 0.0 }, { "ignore_eos", true }, { "return_tokens", true },
                         { "n_probs", 3 } };
        Call call;
        std::string body;
        return call.send(port, "/completion", b.dump()) && call.read(&body) == 200 ? json::parse(body, nullptr, false) : json();
    };
    auto key = [](const json& j) {   /* tokens + a hash of every probability */
        std::vector<int32_t> o = j.is_object() && j.contains("tokens") ? j["tokens"].get<std::vector<int32_t>>() : std::vector<int32_t>{};
        if (!o.empty()) o.push_back((int32_t)std::hash<std::string>{}(j.value("completion_probabilities", json::array()).dump()));
        return o;
    };
    auto cache_n = [](const json& j) { return j.is_object() ? j.value(json::json_pointer("/timings/cache_n"), (long long)-1) : -2LL; };
    std::vector<std::vector<int32_t>> cold;
    {
        Serving sv;
        sv.model = worldng().llama_rad;
        REQUIRE(sv.start("", cat(geo, { "--no-prefix-cache" }), env));
        for (const std::vector<int32_t>* p : { &a, &bb, &c }) cold.push_back(key(post(sv.port, *p, 12)));
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
    }
    for (const char* cut : { "", "1,3", "2,4" }) {
        Serving sv;
        sv.model = worldng().llama_rad;
        REQUIRE(sv.start(cut, *cut ? cat(geo, { "--pp-lanes", "2" }) : geo, env));
        const json ra = post(sv.port, a, 12), rb = post(sv.port, bb, 12), rc = post(sv.port, c, 12), r2 = post(sv.port, c, 12);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        if (*cut) CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = *cut ? sv.fol.output() : "";
        const bool same = key(ra) == cold[0] && key(rb) == cold[1] && key(rc) == cold[2] && key(r2) == cold[2];
        long long rs = -1, sa = -1, wb = -1;
        if (const size_t at = flog.find("checkpoint restore(s) and "); at != std::string::npos) {
            const size_t ls = flog.rfind("follower: ", at);
            if (ls != std::string::npos)
                std::sscanf(flog.c_str() + ls, "follower: %lld checkpoint restore(s) and %lld save(s) mirrored from the leader's "
                                               "steps, %lld window", &rs, &sa, &wb);
        }
        const bool ti_on = llog.find("lever TI (fn4 sched_tail_inner, RADIANCE_SCHED_TAIL_INNER) available") != std::string::npos;
        fprintf(stderr, "    H1b TI %s%s: cached %lld / %lld / %lld / %lld (want <= 0 / 1792 / 2304 / 3072), %s a cold run's (tokens + "
                        "probabilities); lever TI line %s; the follower mirrored %lld restore(s), %lld save(s)\n", *cut ? "W(" : "one process",
                *cut ? (std::string(cut) + ") 2 lanes").c_str() : "", cache_n(ra), cache_n(rb), cache_n(rc), cache_n(r2),
                same ? "equal to" : "NOT equal to", ti_on ? "present" : "ABSENT", rs, sa);
        if (!same) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 20).c_str(), tail(flog, 20).c_str());
        CHECK(same);
        CHECK(cache_n(ra) <= 0);
        CHECK_EQ(cache_n(rb), 1792LL);
        CHECK_EQ(cache_n(rc), 2304LL);
        CHECK_EQ(cache_n(r2), 3072LL);
        CHECK(ti_on);
        if (*cut) { CHECK(rs > 0); CHECK(sa > 0); }
    }
}

/* tp8 loop H1 x P70 (DECODE round 84, scratch branch ds41-pp-dev-wip-h1pf = ds41-pp-dev-pf c228f145 + H1): lever SNH's head / tail
 * split on a host family WITH state at a cut -- the tiny llama under RADIANCE_LLAMA_TEST_SWA=24 (odd layers windowed, a RAD_KV_WINDOW
 * group) and --checkpoint-interval 64, so a follow-up turn's chunk ends at a window snapshot. Three clients, three turns each (each turn =
 * its last prompt + that reply + 90 new ids: every turn a prefix hit whose rest spans two or more 64-row chunks), against one process
 * (cache on, the same env): at 4 lanes BG 2 (RBG + LBG 2, READY_FIRST, follower segments) W(2,4) -- the leader's head [0, 2) holds the
 * windowed layer 1, so a part save's HEAD rows are window rows -- and W(1,3) (head [0, 1): no window layer in it), and at 2 lanes W(2,4);
 * each with pp_snap_head 1 and 0. Every turn = one process's tokens; with the switch on the run-end line counts snapshots saved by node
 * part (> 0 where a turn qualified); the follower mirrored restores and saves. */
TEST(h1_p70_snap_head_with_window_state_at_a_cut_serves_one_process_tokens) {
    REQUIRE(world().ok);
    auto cnt = [](const std::string& s, const std::string& what) {
        size_t n = 0;
        for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + what.size())) ++n;
        return n;
    };
    /* then PROBES, one at a time: each follow-up turn's prompt cut 10 ids past every 64-row checkpoint inside its rest, plus 6 new
     * ids (the shortest that still resumes AT the checkpoint under exact's 16-row margin; the prompt's last rows then sit within
     * the 24-token window of the checkpoint, so even the LAST layer's restored window rows reach the logits) -- each resumes from the snapshot at that checkpoint (its tokens and probabilities compared), among them the ones lever SNH saved by node part (the next turn
     * resumes at the tail snapshot, which SNH never takes: the chunk after it is the prompt's last) */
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
                    /* tokens + every probability of the reply (n_probs 3), folded into one more int: a restored window's bytes move a
                     * probability before they move a greedy token */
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
                    if (std::getenv("H1P70_PROBES"))
                        fprintf(stderr, "    probe c%d k%d q %zu (prompt %zu): cache_n %lld\n", c, k, q, pr.size(),
                                j.is_object() ? j.value(json::json_pointer("/timings/cache_n"), (long long)-1) : -2LL);
                    out.push_back(o);
                }
            }
        return out;
    };
    const std::vector<std::string> swa = { "RADIANCE_LLAMA_TEST_SWA=24" };
    const std::vector<std::string> ck = { "--checkpoint-interval", "64" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", cat({ "--max-num-seqs", "6" }, ck), swa));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int bg; int snh; };
    long long saved_on = 0;
    for (const Arm arm : { Arm{ 4, "2,4", 2, 1 }, Arm{ 4, "2,4", 2, 0 }, Arm{ 4, "1,3", 2, 1 }, Arm{ 2, "2,4", 0, 1 } }) {
        std::vector<std::string> env = cat(swa, { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                                                  "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0" });
        if (arm.snh) env.push_back("RADIANCE_PP_SNAP_HEAD=1");
        if (arm.bg > 0) env = cat(env, { "RADIANCE_PP_BG_LANE=" + std::to_string(arm.bg), "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=2" });
        Serving sv;
        REQUIRE(sv.start(arm.cut, cat({ "--max-num-seqs", "6", "--pp-lanes", std::to_string(arm.lanes) }, ck), env));
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long saved = -1, rs = -1, sa = -1, wb = -1;
        int now = -1;
        /* the LAST run-end line (the first is printed before the run ends) */
        if (const size_t at = llog.rfind("lever SNH (fn4 pp_snap_head "); at != std::string::npos)
            (void)std::sscanf(llog.c_str() + at, "lever SNH (fn4 pp_snap_head %d now, tp8 loop P70): %lld", &now, &saved);
        if (const size_t at = flog.find("checkpoint restore(s) and "); at != std::string::npos) {
            const size_t ls = flog.rfind("follower: ", at);
            if (ls != std::string::npos)
                (void)std::sscanf(flog.c_str() + ls, "follower: %lld checkpoint restore(s) and %lld save(s) mirrored from the leader's "
                                                     "steps, %lld window", &rs, &sa, &wb);
        }
        const size_t elines = cnt(llog, "\nE ") + cnt(flog, "\nE ");
        const size_t p70_lines = cnt(llog, " snapshot(s) saved by node part");   /* lanes lines that name a part save */
        fprintf(stderr, "    H1 x P70: %d lanes W(%s), BG lanes %d, pp_snap_head %d: %d of %zu turns + probes differ; run-end: pp_snap_head %d now, %lld "
                        "snapshots saved by node part; %zu lanes lines name a part save; the follower mirrored %lld restore(s), %lld save(s), %lld "
                        "window block(s); %zu E lines\n", arm.lanes, arm.cut, arm.bg, arm.snh, differ, ref.size(), now, saved, p70_lines, rs,
                sa, wb, elines);
        if (differ || elines) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK_EQ(differ, 0);
        CHECK_EQ(elines, (size_t)0);
        CHECK(rs > 0);
        CHECK(sa > 0);
        if (arm.snh) { CHECK_EQ(now, 1); CHECK(p70_lines > 0); saved_on += saved > 0 ? saved : 0; }
        else         CHECK_EQ(p70_lines, (size_t)0);
    }
    fprintf(stderr, "    H1 x P70: %lld snapshots saved by node part over the pp_snap_head 1 arms\n", saved_on);
    CHECK(saved_on > 0);
}

/* tp8 loop H1 part 2 x P70 (scratch): h1_p70 with BOTH states at the cut -- the windowed odd layers (RADIANCE_LLAMA_TEST_SWA=24) and
 * the 2-gram CONV ids window on layers 0 (the leader's head at W(2,4) and W(1,3)) and 2 (RADIANCE_LLAMA_TEST_NGRAM=0,2): lever SNH's head
 * part must carry layer 0's CONV window too (DeepSeek: the Engram layer 1 in the leader's head [0, 10)). */
TEST(h1b_p70_snap_head_with_window_and_conv_state_at_a_cut_serves_one_process_tokens) {
    REQUIRE(worldng().ok);
    auto cnt = [](const std::string& s, const std::string& what) {
        size_t n = 0;
        for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + what.size())) ++n;
        return n;
    };
    /* then PROBES, one at a time: each follow-up turn's prompt cut 10 ids past every 64-row checkpoint inside its rest, plus 6 new
     * ids (the shortest that still resumes AT the checkpoint under exact's 16-row margin; the prompt's last rows then sit within
     * the 24-token window of the checkpoint, so even the LAST layer's restored window rows reach the logits) -- each resumes from the snapshot at that checkpoint (its tokens and probabilities compared), among them the ones lever SNH saved by node part (the next turn
     * resumes at the tail snapshot, which SNH never takes: the chunk after it is the prompt's last) */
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
                    /* tokens + every probability of the reply (n_probs 3), folded into one more int: a restored window's bytes move a
                     * probability before they move a greedy token */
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
                    if (std::getenv("H1P70_PROBES"))
                        fprintf(stderr, "    probe c%d k%d q %zu (prompt %zu): cache_n %lld\n", c, k, q, pr.size(),
                                j.is_object() ? j.value(json::json_pointer("/timings/cache_n"), (long long)-1) : -2LL);
                    out.push_back(o);
                }
            }
        return out;
    };
    const std::vector<std::string> swa = { "RADIANCE_LLAMA_TEST_SWA=24", "RADIANCE_LLAMA_TEST_NGRAM=0,2" };
    const std::vector<std::string> ck = { "--checkpoint-interval", "64" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        one.model = worldng().llama_rad;
        REQUIRE(one.start("", cat({ "--max-num-seqs", "6" }, ck), swa));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int bg; int snh; };
    long long saved_on = 0;
    for (const Arm arm : { Arm{ 4, "2,4", 2, 1 }, Arm{ 4, "2,4", 2, 0 }, Arm{ 4, "1,3", 2, 1 }, Arm{ 2, "2,4", 0, 1 } }) {
        std::vector<std::string> env = cat(swa, { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                                                  "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0" });
        if (arm.snh) env.push_back("RADIANCE_PP_SNAP_HEAD=1");
        if (arm.bg > 0) env = cat(env, { "RADIANCE_PP_BG_LANE=" + std::to_string(arm.bg), "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=2" });
        Serving sv;
        sv.model = worldng().llama_rad;
        REQUIRE(sv.start(arm.cut, cat({ "--max-num-seqs", "6", "--pp-lanes", std::to_string(arm.lanes) }, ck), env));
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long saved = -1, rs = -1, sa = -1, wb = -1;
        int now = -1;
        /* the LAST run-end line (the first is printed before the run ends) */
        if (const size_t at = llog.rfind("lever SNH (fn4 pp_snap_head "); at != std::string::npos)
            (void)std::sscanf(llog.c_str() + at, "lever SNH (fn4 pp_snap_head %d now, tp8 loop P70): %lld", &now, &saved);
        if (const size_t at = flog.find("checkpoint restore(s) and "); at != std::string::npos) {
            const size_t ls = flog.rfind("follower: ", at);
            if (ls != std::string::npos)
                (void)std::sscanf(flog.c_str() + ls, "follower: %lld checkpoint restore(s) and %lld save(s) mirrored from the leader's "
                                                     "steps, %lld window", &rs, &sa, &wb);
        }
        const size_t elines = cnt(llog, "\nE ") + cnt(flog, "\nE ");
        const size_t p70_lines = cnt(llog, " snapshot(s) saved by node part");   /* lanes lines that name a part save */
        fprintf(stderr, "    H1b x P70: %d lanes W(%s), BG lanes %d, pp_snap_head %d: %d of %zu turns + probes differ; run-end: pp_snap_head %d now, %lld "
                        "snapshots saved by node part; %zu lanes lines name a part save; the follower mirrored %lld restore(s), %lld save(s), %lld "
                        "window block(s); %zu E lines\n", arm.lanes, arm.cut, arm.bg, arm.snh, differ, ref.size(), now, saved, p70_lines, rs,
                sa, wb, elines);
        if (differ || elines) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK_EQ(differ, 0);
        CHECK_EQ(elines, (size_t)0);
        CHECK(rs > 0);
        CHECK(sa > 0);
        if (arm.snh) { CHECK_EQ(now, 1); CHECK(p70_lines > 0); saved_on += saved > 0 ? saved : 0; }
        else         CHECK_EQ(p70_lines, (size_t)0);
    }
    fprintf(stderr, "    H1b x P70: %lld snapshots saved by node part over the pp_snap_head 1 arms\n", saved_on);
    CHECK(saved_on > 0);
}
/* tp8 loop H1 x P77 (DECODE round 84 pre-review of lever RBH, scratch branch ds41-pp-dev-wip-h1rbh = ds41-pp-dev-pf 73b8f0d5 + H1): a
 * follow-up turn's restore entry HELD for a BG lane (fn4 pp_bg_restore 2) on a host family with window state at a cut -- the H1 llama
 * (RADIANCE_LLAMA_TEST_SWA=24, --checkpoint-interval 64), six clients x three turns (420.. tokens + 90 new ids a turn: the BG lanes busy
 * with LBG pieces when a turn's restore is planned) and then the short-tail probes, against one process (cache on, same env): 4 lanes
 * BG 2 W(2,4) and W(1,3) at pp_bg_restore 2, W(2,4) at 1 (RBG, served). Every turn + probe (tokens + every probability) = one
 * process's; the RBH run-end line counts held plans (> 0 over the arms) and its pins taken = released at the end. */
TEST(h1_rbh_held_restores_with_window_state_at_a_cut_serve_one_process_tokens) {
    REQUIRE(world().ok);
    auto cnt = [](const std::string& s, const std::string& what) {
        size_t n = 0;
        for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + what.size())) ++n;
        return n;
    };
    /* then PROBES, one at a time: each follow-up turn's prompt cut 10 ids past every 64-row checkpoint inside its rest, plus 6 new
     * ids (the shortest that still resumes AT the checkpoint under exact's 16-row margin; the prompt's last rows then sit within
     * the 24-token window of the checkpoint, so even the LAST layer's restored window rows reach the logits) -- each resumes from the snapshot at that checkpoint (its tokens and probabilities compared), among them the ones lever SNH saved by node part (the next turn
     * resumes at the tail snapshot, which SNH never takes: the chunk after it is the prompt's last) */
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(18), prm(18);
        std::vector<std::future<void>> cl;
        for (int c = 0; c < 6; ++c)
            cl.push_back(std::async(std::launch::async, [&, c] {
                std::vector<int32_t> p = prompt_ids(7500 + c, 420 + 60 * c);
                for (int k = 0; k < 3; ++k) {
                    std::vector<int32_t>& o = out[(size_t)(3 * c + k)];
                    prm[(size_t)(3 * c + k)] = p;
                    o = complete(port, p, 10 + 2 * c);
                    p.insert(p.end(), o.begin(), o.end());
                    const std::vector<int32_t> more = prompt_ids(7600 + 10 * c + k, 90);
                    p.insert(p.end(), more.begin(), more.end());
                }
            }));
        for (auto& f : cl) f.get();
        for (int c = 0; c < 6; ++c)
            for (int k = 1; k < 3; ++k) {
                const std::vector<int32_t>& p = prm[(size_t)(3 * c + k)];
                const size_t from = prm[(size_t)(3 * c + k - 1)].size();
                for (size_t q = (from + 63) / 64 * 64; q + 10 < p.size(); q += 64) {
                    std::vector<int32_t> pr(p.begin(), p.begin() + (std::ptrdiff_t)(q + 10));
                    for (int32_t x : prompt_ids(7700 + 100 * c + 10 * k + q / 64, 6)) pr.push_back(x);
                    /* tokens + every probability of the reply (n_probs 3), folded into one more int: a restored window's bytes move a
                     * probability before they move a greedy token */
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
                    if (std::getenv("H1P70_PROBES"))
                        fprintf(stderr, "    probe c%d k%d q %zu (prompt %zu): cache_n %lld\n", c, k, q, pr.size(),
                                j.is_object() ? j.value(json::json_pointer("/timings/cache_n"), (long long)-1) : -2LL);
                    out.push_back(o);
                }
            }
        return out;
    };
    const std::vector<std::string> swa = { "RADIANCE_LLAMA_TEST_SWA=24" };
    const std::vector<std::string> ck = { "--checkpoint-interval", "64" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", cat({ "--max-num-seqs", "6" }, ck), swa));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int lanes; const char* cut; int bg; int snh; int hold_ms = 0; };   /* hold_ms: RADIANCE_PP_LONG_BG_HOLD_MS (0 = its default) */
    long long held_all = 0;
    for (const Arm arm : { Arm{ 4, "2,4", 2, 2 }, Arm{ 4, "1,3", 2, 2 }, Arm{ 4, "2,4", 2, 2, 1 }, Arm{ 4, "2,4", 2, 1 } }) {
        std::vector<std::string> env = cat(swa, { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                                                  "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0" });
        /* arm.snh here = pp_bg_restore: 2 = lever RBH, 1 = RBG (today's served value) */
        env = cat(env, { "RADIANCE_PP_BG_LANE=" + std::to_string(arm.bg), "RADIANCE_PP_BG_RESTORE=" + std::to_string(arm.snh),
                         "RADIANCE_PP_LONG_BG=2" });
        if (arm.hold_ms > 0) env.push_back("RADIANCE_PP_LONG_BG_HOLD_MS=" + std::to_string(arm.hold_ms));   /* the bound runs out: home */
        Serving sv;
        REQUIRE(sv.start(arm.cut, cat({ "--max-num-seqs", "6", "--pp-lanes", std::to_string(arm.lanes) }, ck), env));
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long held = -1, lent = -1, home = -1, pins = -1, unpins = -1, rs = -1, sa = -1, wb = -1;
        /* the LAST run-end BG line */
        if (const size_t at = llog.rfind("lever RBH (pp_bg_restore 2, tp8 loop P77): "); at != std::string::npos)
            (void)std::sscanf(llog.c_str() + at, "lever RBH (pp_bg_restore 2, tp8 loop P77): %lld plans a restore entry was held for a BG "
                                                 "lane, held restores then lent %lld / run home %lld, the hold's pins taken %lld / released %lld",
                              &held, &lent, &home, &pins, &unpins);
        if (const size_t at = flog.find("checkpoint restore(s) and "); at != std::string::npos) {
            const size_t ls = flog.rfind("follower: ", at);
            if (ls != std::string::npos)
                (void)std::sscanf(flog.c_str() + ls, "follower: %lld checkpoint restore(s) and %lld save(s) mirrored from the leader's "
                                                     "steps, %lld window", &rs, &sa, &wb);
        }
        const size_t elines = cnt(llog, "\nE ") + cnt(flog, "\nE ");
        const size_t rbh_lines = cnt(llog, "(lever RBH, tp8 loop P77)") + cnt(llog, "held N plan(s) for a BG lane first");
        fprintf(stderr, "    H1 x RBH: %d lanes W(%s), BG lanes %d, pp_bg_restore %d, hold bound %d ms: %d of %zu turns + probes differ; RBH run-end: held %lld plans, "
                        "then lent %lld / home %lld, pins %lld / released %lld; %zu lanes lines name a hold; the follower mirrored %lld "
                        "restore(s), %lld save(s), %lld window block(s); %zu E lines\n", arm.lanes, arm.cut, arm.bg, arm.snh, arm.hold_ms, differ, ref.size(),
                held, lent, home, pins, unpins, rbh_lines, rs, sa, wb, elines);
        if (differ || elines) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK_EQ(differ, 0);
        CHECK_EQ(elines, (size_t)0);
        CHECK(rs > 0);
        CHECK(sa > 0);
        if (arm.snh == 2) { CHECK_EQ(pins, unpins); held_all += held > 0 ? held : 0; }
    }
    fprintf(stderr, "    H1 x RBH: %lld plans held a restore entry over the pp_bg_restore 2 arms\n", held_all);
    CHECK(held_all > 0);
}

/* tp8 loop D88 (lever AGR on the pair, RADIANCE_SCHED_ADMIT_GATE; the Qwen line's FINDINGS F78 / qfn-on-ds f40c9683): AT THE POOL'S
 * CEILING a fresh prompt that cannot fit beside the running sequences, even with every cache-only block given back, ran the room
 * gate's evict rounds every time the walk asked it -- on a pipeline node (no host tier: engine_node.cpp turns --prefix-cache-mib
 * off) that drops the VRAM prefix cache's entries, other sessions' cached contexts, for nothing. Bed (sizes from the arm's own pool
 * N, bracketed as D56's: the smallest device size holding >= kD88Lo tokens): a session S (0.15 N) answered alone and cached; three
 * decoders (0.12 N prompts, 0.12 N to decode each) start; while they decode a long prompt L (0.7 N: it cannot fit beside them,
 * the cache given back or not) arrives, then S's follow-up F (S + 40 tokens). Arms: one process, 2 lanes W(0,2), 3 lanes W(1,3)
 * (wrap-around) and BEST's shape 4 lanes BG 2 at W(1,3) with the llama KV copy checked; RADIANCE_SCHED_LANE_ROOM=1 in the lane
 * arms (BEST's start); forms RADIANCE_SCHED_ADMIT_GATE unset / 1 / 3 (+ RADIANCE_LOG_STEP_HOST=0 at 1 / 3). Every request's tokens =
 * one process's on the default pool (admission order only), all answered, both nodes exit 0, no E line, KV-copy 0 differ.
 * The lever's own quantity: unset -> L's gate evicts S's blocks before F is asked and F misses its prefix (the F78 class on the
 * pair); 1 -> AGR refuses L before any eviction (counted) and F hits S's cached prefix; 3 -> also the walk ends at L (counted;
 * F's hit not asserted: behind L in one lane it waits for L, first come first seated). Lane arms: the run's 'admission (tp8 loop
 * D88)' line names the counts; at 3 'lane-step-host' lines carry AGR's counters. */
namespace {
constexpr long long kD88Lo = 2000, kD88Hi = 4200;
struct D88Set { std::vector<int32_t> s, f, l; std::vector<std::vector<int32_t>> dec; int dec_n = 0; };
D88Set d88_set(long long n) {
    D88Set d;
    d.s = prompt_ids(881, (size_t)(0.15 * (double)n));
    d.f = d.s;
    for (int32_t t : prompt_ids(882, 40)) d.f.push_back(t);
    for (uint64_t k = 0; k < 3; ++k) d.dec.push_back(prompt_ids(883 + k, (size_t)(0.12 * (double)n)));
    d.dec_n = (int)(0.12 * (double)n);
    d.l = prompt_ids(887, (size_t)(0.7 * (double)n));
    return d;
}
struct D88Run { std::vector<std::vector<int32_t>> tok; std::vector<int> status; double f_hit = -1; };
D88Run d88_run(int port, const D88Set& d) {
    D88Run out;
    auto one = [&](const std::vector<int32_t>& p, int n) {
        int st = -1;
        out.tok.push_back(complete(port, p, n, &st));
        out.status.push_back(st);
    };
    one(d.s, 8);   /* S answered alone: its prompt + reply cached */
    std::vector<std::future<std::pair<int, std::vector<int32_t>>>> f;
    for (size_t k = 0; k < d.dec.size(); ++k)
        f.push_back(std::async(std::launch::async, [port, &d, k] {
            int st = -1;
            std::vector<int32_t> t = complete(port, d.dec[k], d.dec_n, &st);
            return std::make_pair(st, t);
        }));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));   /* the decoders' prompts are in; they decode */
    f.push_back(std::async(std::launch::async, [port, &d] {
        int st = -1;
        std::vector<int32_t> t = complete(port, d.l, 8, &st);
        return std::make_pair(st, t);
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(150));   /* L waits at the ceiling: the walk asks it */
    const double m0 = metric(get(port, "/metrics"), "radiance:attn_cached_tokens_total");
    f.push_back(std::async(std::launch::async, [port, &d] {
        int st = -1;
        std::vector<int32_t> t = complete(port, d.f, 8, &st);
        return std::make_pair(st, t);
    }));
    for (auto& x : f) {
        auto r = x.get();
        out.status.push_back(r.first);
        out.tok.push_back(std::move(r.second));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));   /* every lane's idle publish of its metrics */
    out.f_hit = metric(get(port, "/metrics"), "radiance:attn_cached_tokens_total") - m0;   /* F's (S, the decoders and L share nothing) */
    return out;
}
long long d88_after(const std::string& log, const char* key) {
    const size_t at = log.rfind("admission (tp8 loop D88)");
    if (at == std::string::npos) return -1;
    const size_t k = log.find(key, at);
    const size_t e = log.find('\n', at);
    if (k == std::string::npos || (e != std::string::npos && k > e)) return -1;
    size_t b = k;
    while (b > at && log[b - 1] == ' ') --b;
    while (b > at && std::isdigit((unsigned char)log[b - 1])) --b;
    return std::atoll(log.c_str() + b);
}
}  /* namespace */

TEST(d88_agr_at_the_pools_ceiling_keeps_the_cache_and_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    struct Arm { const char* name; const char* cut; int lanes; bool best, kv; };
    const char* only = std::getenv("PP_E2E_D88_ARM");   /* a debugging aid: the arms whose name holds this text */
    std::map<long long, D88Run> refs;                   /* one process on the default pool, by the sizes' N */
    for (const Arm a : { Arm{ "one process", "", 0, false, false }, Arm{ "2 lanes W(0,2)", "0,2", 2, false, false },
                         Arm{ "3 lanes W(1,3) wrap", "1,3", 3, false, true }, Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true, true } }) {
        if (only && !std::strstr(a.name, only)) continue;
        std::vector<std::string> env = a.lanes ? cat(kSplitEnv, { "RADIANCE_SCHED_LANE_ROOM=1" }) : std::vector<std::string>{};
        if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        std::vector<std::string> ex = { "--max-num-seqs", "8", "--max-model-len", "4096" };
        if (a.lanes) ex = cat(ex, { "--pp-lanes", std::to_string(a.lanes) });
        auto pool_at = [&](int mib) -> long long {
            Serving pr;
            if (!pr.start(a.cut, ex, cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib) }))) return -1;
            const long long p = pool_in(pr.lead.output());
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            if (a.lanes) pr.fol.finish(30);
            return p;
        };
        int lo = 64, hi = 512;
        long long plo = pool_at(lo), phi = pool_at(hi);
        REQUIRE(plo < kD88Lo && phi >= kD88Lo);
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            const long long p = pool_at(m);
            if (p >= kD88Lo) { hi = m; phi = p; } else { lo = m; plo = p; }
        }
        REQUIRE(phi < kD88Hi);
        const D88Set set = d88_set(phi);
        if (!refs.count(phi)) {
            Serving one;
            REQUIRE(one.start("", { "--max-num-seqs", "8", "--max-model-len", "4096" }));
            refs[phi] = d88_run(one.port, set);
            kill(one.lead.child.pid, SIGTERM);
            CHECK_EQ(one.lead.finish(60), 0);
        }
        const D88Run& ref = refs[phi];
        for (size_t i = 0; i < ref.tok.size(); ++i) { CHECK_EQ(ref.status[i], 200); CHECK(!ref.tok[i].empty()); }
        /* tp8 loop D92 (COORD 05:06, the pair's F87): + "4" = lever GEV alone (the room gate asks the cache for its shortfall in one
         * call: L reaches the gate, which evicts as unset does but in one ask a round) and "7" = AGR 3 + GEV (BEST's AgentX form) */
        for (const char* gate : { "", "1", "3", "4", "7" }) {
            std::vector<std::string> fenv = cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(hi) });
            if (*gate) fenv.push_back(std::string("RADIANCE_SCHED_ADMIT_GATE=") + gate);
            if (*gate) fenv.push_back("RADIANCE_LOG_STEP_HOST=0");   /* the counts' lines (one process: step-host's) */
            Serving pp;
            REQUIRE(pp.start(a.cut, ex, fenv));
            /* PP_E2E_D88_SW = a JSON of fn4 switches POSTed after the start (a tree whose served switches this branch lacks, e.g. a
             * PREFILL fold: BEST's milestone set pp_snap_head / pp_wait_steal / pp_bg_restore / pp_long_bg); applied at the next
             * step's release (one short request) */
            if (const char* sw = std::getenv("PP_E2E_D88_SW"); sw && *sw) {
                std::string out;
                Call c;
                const int st = c.send(pp.port, "/admin/fn4", sw) ? c.read(&out) : -1;
                if (st != 200) fprintf(stderr, "    D88 POST %s: %d %s\n", sw, st, out.c_str());
                REQUIRE_EQ(st, 200);
                CHECK(!complete(pp.port, prompt_ids(7, 12), 4).empty());
            }
            const D88Run got = d88_run(pp.port, set);
            kill(pp.lead.child.pid, SIGTERM);
            CHECK_EQ(pp.lead.finish(60), 0);
            if (a.lanes) CHECK_EQ(pp.fol.finish(30), 0);
            const std::string llog = pp.lead.output(), flog = a.lanes ? pp.fol.output() : "";
            REQUIRE_EQ(got.tok.size(), ref.tok.size());
            int differ = 0, failed = 0;
            for (size_t i = 0; i < ref.tok.size(); ++i) {
                if (got.status[i] != 200 || got.tok[i].empty()) { ++failed; continue; }
                if (got.tok[i] != ref.tok[i]) ++differ;
            }
            long long checks = -1, kdiff = -1;
            if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
                if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                    (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
            const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
            /* AGR's counts: the lanes' run line, or (one process) the last step-host line's */
            long long refused = -1, stops = -1, gate_ev = -1;
            if (a.lanes) {
                refused = d88_after(llog, " fresh prompts refused before a restore");
                stops = d88_after(llog, " walks ended at a refused fresh prompt");
                if (const size_t at = llog.rfind("admission (tp8 loop D88)"); at != std::string::npos) {
                    const size_t g = llog.find(" gate ", at), e = llog.find('\n', at);
                    gate_ev = g != std::string::npos && g < e ? std::atoll(llog.c_str() + g + 6) : 0;
                }
            } else if (const size_t at = llog.rfind("agr refused "); at != std::string::npos) {
                (void)std::sscanf(llog.c_str() + at, "agr refused %lld stops %lld", &refused, &stops);
            }
            const size_t hostl = count_of(llog, a.lanes ? "lane-step-host lane " : "step-host ");
            const long long s_blocks = ((long long)set.s.size() / 16) * 16;
            if (const char* dd = std::getenv("PP_E2E_D88_LOGS")) {
                const std::string base = std::string(dd) + "/" + std::to_string(a.lanes) + "-g" + (*gate ? gate : "0");
                tiny::write_text(base + "-leader.log", llog);
                if (a.lanes) tiny::write_text(base + "-follower.log", flog);
            }
            fprintf(stderr, "    D88 %-26s gate %s: pool %lld tokens (%d MiB), S %zu / decoders 3 x %zu + %d / L %zu tokens; %d of %zu differ, "
                            "%d failed; F's cached %.0f (S's blocks %lld); AGR refused %lld, walks ended %lld, gate evict calls %lld; "
                            "step-host lines %zu; KV-copy checks %lld, %lld differ; %zu E lines\n",
                    a.name, *gate ? gate : "unset", phi, hi, set.s.size(), set.dec[0].size(), set.dec_n, set.l.size(), differ,
                    ref.tok.size(), failed, got.f_hit, s_blocks, refused, stops, gate_ev, hostl, checks, kdiff, elines);
            CHECK_EQ(differ, 0);
            CHECK_EQ(failed, 0);
            CHECK_EQ(elines, (size_t)0);
            if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
            const int gbits = *gate ? std::atoi(gate) : 0;
            if (gbits & 4) {   /* D92: GEV's start line on the leader */
                CHECK(llog.find("lever GEV") != std::string::npos);
                CHECK(hostl > 0);
            }
            if (!(gbits & 1)) {
                CHECK(got.f_hit < (double)s_blocks);   /* the F78 class: L's gate gave S's blocks back for nothing (GEV alone too) */
                if (a.lanes) CHECK(gate_ev > 0);
            } else {
                CHECK(refused > 0);                    /* AGR counted L first */
                CHECK(hostl > 0);
                /* S's prefix kept for its follow-up -- while L is still refused when F asks. Under a loaded host the decoders can end
                 * before F's request is in (the full set at e41aed79, load ~12: 3 lanes W(1,3) refused L 26 times, not ~250, and its
                 * gate's second evict call seated L on S's blocks): an eviction that SEATS a prompt is the gate's to make, so F's miss
                 * is then correct; the case asks AGR's own quantity there -- no evict storm (<= 2 gate evict calls, unset 246-257). */
                if (!std::strcmp(gate, "1")) {
                    if (a.lanes) CHECK(gate_ev >= 0 && gate_ev <= 2);
                    const bool l_early = refused >= 0 && refused < 100;   /* L seated before F asked */
                    if (got.f_hit < (double)s_blocks && l_early)
                        fprintf(stderr, "    D88 %s gate 1: L seated after %lld refusals, before F asked -- F's miss is the gate's eviction "
                                        "for L (timing), not checked\n", a.name, refused);
                    else
                        CHECK(got.f_hit >= (double)s_blocks);
                }
                if (gbits & 2) CHECK(stops > 0);
            }
            if (differ || failed || elines)
                fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        }
    }
}

/* tp8 loop D93 (lever FWS, RADIANCE_PC_WALK_SKIP=1): D88's bed AT THE POOL'S CEILING, where the long prompt L asks the room gate
 * again at every walk while the decoders hold the pool -- F87's futile calls (each one two LRU walks over every entry a live
 * sequence shares, nothing freed). With FWS the cache answers such a call without a walk when no block fell to one holder since its
 * last full walk. Arms: 2 lanes W(0,2) (GEV 4 without FWS = the control, then 4 + FWS), 3 lanes W(1,3) wrap + the KV-copy check
 * (7 + FWS), BEST's shape 4 lanes BG 2 + the KV-copy check (4 + FWS, unset gate + FWS), and with BEST's leader env
 * RADIANCE_SCHED_PUB_PROMPT=2 (running prompts' entries on the list, shared: 4 off / on). Every request = one process's tokens on the
 * default pool, all answered, both nodes exit 0, no E line, KV-copy 0 differ; the run line's FWS counts: calls answered without
 * a walk > 0 and walks fewer than the gate's evict calls (control: walks >= the gate's calls, none answered without one). */
TEST(d93_fws_at_the_pools_ceiling_keeps_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    struct Arm { const char* name; const char* cut; int lanes; bool best, kv; std::vector<std::pair<const char*, bool>> forms; };
    std::map<long long, D88Run> refs;
    for (const Arm& a : { Arm{ "2 lanes W(0,2)", "0,2", 2, false, false, { { "4", false }, { "4", true } } },
                          Arm{ "3 lanes W(1,3) wrap", "1,3", 3, false, true, { { "7", true } } },
                          Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true, true, { { "4", true }, { "", true } } },
                          Arm{ "BEST's shape + PUB_PROMPT 2", "1,3", 4, true, true, { { "4", false }, { "4", true } } } }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_SCHED_LANE_ROOM=1" });
        /* BEST's leader env publishes a running prompt's entries (shared with it) -- the list F87's walks crossed */
        if (std::strstr(a.name, "PUB_PROMPT")) env = cat(env, { "RADIANCE_SCHED_PUB_PROMPT=2", "RADIANCE_SCHED_PUB_HOLD_MS=3000" });
        if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        const std::vector<std::string> ex = { "--max-num-seqs", "8", "--max-model-len", "4096", "--pp-lanes", std::to_string(a.lanes) };
        auto pool_at = [&](int mib) -> long long {
            Serving pr;
            if (!pr.start(a.cut, ex, cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib) }))) return -1;
            const long long p = pool_in(pr.lead.output());
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            pr.fol.finish(30);
            return p;
        };
        int lo = 64, hi = 512;
        long long plo = pool_at(lo), phi = pool_at(hi);
        REQUIRE(plo < kD88Lo && phi >= kD88Lo);
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            const long long p = pool_at(m);
            if (p >= kD88Lo) { hi = m; phi = p; } else { lo = m; plo = p; }
        }
        REQUIRE(phi < kD88Hi);
        const D88Set set = d88_set(phi);
        if (!refs.count(phi)) {
            Serving one;
            REQUIRE(one.start("", { "--max-num-seqs", "8", "--max-model-len", "4096" }));
            refs[phi] = d88_run(one.port, set);
            kill(one.lead.child.pid, SIGTERM);
            CHECK_EQ(one.lead.finish(60), 0);
        }
        const D88Run& ref = refs[phi];
        for (const auto& fm : a.forms) {
            std::vector<std::string> fenv = cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(hi), "RADIANCE_LOG_STEP_HOST=0" });
            if (*fm.first) fenv.push_back(std::string("RADIANCE_SCHED_ADMIT_GATE=") + fm.first);
            if (fm.second) fenv.push_back("RADIANCE_PC_WALK_SKIP=1");
            Serving pp;
            REQUIRE(pp.start(a.cut, ex, fenv));
            const D88Run got = d88_run(pp.port, set);
            kill(pp.lead.child.pid, SIGTERM);
            CHECK_EQ(pp.lead.finish(60), 0);
            CHECK_EQ(pp.fol.finish(30), 0);
            const std::string llog = pp.lead.output(), flog = pp.fol.output();
            REQUIRE_EQ(got.tok.size(), ref.tok.size());
            int differ = 0, failed = 0;
            for (size_t i = 0; i < ref.tok.size(); ++i) {
                if (got.status[i] != 200 || got.tok[i].empty()) { ++failed; continue; }
                if (got.tok[i] != ref.tok[i]) ++differ;
            }
            long long checks = -1, kdiff = -1;
            if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
                if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                    (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
            const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
            long long gate_ev = -1, on = -1, walks = -1, visited = -1, skips = -1;
            if (const size_t at = llog.rfind("admission (tp8 loop D88)"); at != std::string::npos) {
                const size_t g = llog.find(" gate ", at), e = llog.find('\n', at);
                gate_ev = g != std::string::npos && g < e ? std::atoll(llog.c_str() + g + 6) : 0;
            }
            if (const size_t at = llog.rfind("RADIANCE_PC_WALK_SKIP="); at != std::string::npos)
                (void)std::sscanf(llog.c_str() + at, "RADIANCE_PC_WALK_SKIP=%lld): %lld walks visited %lld entries; %lld calls", &on, &walks,
                                  &visited, &skips);
            const bool start_line = llog.find("RADIANCE_PC_WALK_SKIP=1 (tp8 loop D93, lever FWS)") != std::string::npos;
            fprintf(stderr, "    D93 %-26s gate %-5s FWS %s: pool %lld tokens; %d of %zu differ, %d failed; gate evict calls %lld; LRU walks %lld "
                            "visiting %lld entries, %lld calls answered without a walk; KV-copy checks %lld, %lld differ; %zu E lines\n",
                    a.name, *fm.first ? fm.first : "unset", fm.second ? "on " : "off", phi, differ, ref.tok.size(), failed, gate_ev, walks,
                    visited, skips, checks, kdiff, elines);
            CHECK_EQ(differ, 0);
            CHECK_EQ(failed, 0);
            CHECK_EQ(elines, (size_t)0);
            if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
            CHECK_EQ(on, fm.second ? 1LL : 0LL);
            CHECK_EQ(start_line, fm.second);
            if (fm.second) {
                CHECK(skips > 0);
                if (gate_ev > 4) CHECK(walks < gate_ev);   /* each gate call was a trim + an evict walk before */
            } else {
                CHECK_EQ(skips, 0LL);
                CHECK(walks >= gate_ev);
            }
            if (differ || failed || elines)
                fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        }
    }
}

/* tp8 loop D94 (lever GPB, RADIANCE_SCHED_ADMIT_GATE bit 8): D88's bed reshaped (S 0.4 N, decoders 3 x 0.08 N + 0.08 N, F' = S + 40 +
 * 0.3 N, L 0.7 N): beside the decoders neither L nor F' fits. F' has a hit (S, cached), so after its first ask it holds S's blocks with n_computed = the hit,
 * and AGR's early count (fresh prompts, n_computed 0) never sees its re-asks: at 5 (AGR 1 + GEV, the AgentX form) every walk asks the
 * room gate an eviction for F' that frees nothing (F87). At 13 (+ GPB) the gate refuses F' without the call where the free blocks plus
 * those only the cache holds cannot seat it. Arms: 2 lanes W(0,2) and BEST's shape 4 lanes BG 2 + the KV-copy check; forms 5 / 13 /
 * 13 + FWS. Every request = one process's tokens on the default pool, all answered, KV-copy 0 differ, no E line; 13: the start line
 * and the run line's GPB count present (re-asks are timing-dependent here; sched_test gpb holds the mechanism). */
TEST(d94_gpb_refuses_a_hit_prompts_reasks_without_an_eviction) {
    REQUIRE(world().ok);
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    struct Arm { const char* name; const char* cut; int lanes; bool best, kv; };
    std::map<long long, D88Run> refs;
    for (const Arm& a : { Arm{ "2 lanes W(0,2)", "0,2", 2, false, false }, Arm{ "BEST's shape 4 lanes BG 2", "1,3", 4, true, true } }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_SCHED_LANE_ROOM=1" });
        if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        const std::vector<std::string> ex = { "--max-num-seqs", "8", "--max-model-len", "4096", "--pp-lanes", std::to_string(a.lanes) };
        auto pool_at = [&](int mib) -> long long {
            Serving pr;
            if (!pr.start(a.cut, ex, cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib) }))) return -1;
            const long long p = pool_in(pr.lead.output());
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            pr.fol.finish(30);
            return p;
        };
        int lo = 64, hi = 512;
        long long plo = pool_at(lo), phi = pool_at(hi);
        REQUIRE(plo < kD88Lo && phi >= kD88Lo);
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            const long long p = pool_at(m);
            if (p >= kD88Lo) { hi = m; phi = p; } else { lo = m; plo = p; }
        }
        REQUIRE(phi < kD88Hi);
        /* S 0.4 N (cached, its blocks the cache's alone once it ends), three decoders of 0.08 N + 0.08 N, F' = S + 40 + 0.3 N, L 0.7 N:
         * F''s first ask passes AGR's early count (S's blocks count as room AND as its own: free + 0.4 N >= 0.3 N + the decoders' rest)
         * and adopts S; the gate then finds no room (free < 0.3 N + the rest, nothing else evictable) -- so F' waits holding S with
         * n_computed = S, and its re-asks skip AGR. L is refused by AGR's early count throughout. */
        D88Set set;
        set.s = prompt_ids(881, (size_t)(0.4 * (double)phi));
        set.f = set.s;
        for (int32_t t : prompt_ids(882, 40)) set.f.push_back(t);
        for (int32_t t : prompt_ids(889, (size_t)(0.3 * (double)phi))) set.f.push_back(t);
        for (uint64_t k = 0; k < 3; ++k) set.dec.push_back(prompt_ids(883 + k, (size_t)(0.08 * (double)phi)));
        set.dec_n = (int)(0.08 * (double)phi);
        set.l = prompt_ids(887, (size_t)(0.7 * (double)phi));
        if (!refs.count(phi)) {
            Serving one;
            REQUIRE(one.start("", { "--max-num-seqs", "8", "--max-model-len", "4096" }));
            refs[phi] = d88_run(one.port, set);
            kill(one.lead.child.pid, SIGTERM);
            CHECK_EQ(one.lead.finish(60), 0);
        }
        const D88Run& ref = refs[phi];
        for (size_t i = 0; i < ref.tok.size(); ++i) { CHECK_EQ(ref.status[i], 200); CHECK(!ref.tok[i].empty()); }
        long long gate5 = -1;
        for (const auto& fm : std::vector<std::pair<const char*, bool>>{ { "5", false }, { "13", false }, { "13", true } }) {
            std::vector<std::string> fenv = cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(hi), "RADIANCE_LOG_STEP_HOST=0",
                                                       std::string("RADIANCE_SCHED_ADMIT_GATE=") + fm.first });
            if (fm.second) fenv.push_back("RADIANCE_PC_WALK_SKIP=1");
            Serving pp;
            REQUIRE(pp.start(a.cut, ex, fenv));
            const D88Run got = d88_run(pp.port, set);
            kill(pp.lead.child.pid, SIGTERM);
            CHECK_EQ(pp.lead.finish(60), 0);
            CHECK_EQ(pp.fol.finish(30), 0);
            const std::string llog = pp.lead.output(), flog = pp.fol.output();
            REQUIRE_EQ(got.tok.size(), ref.tok.size());
            int differ = 0, failed = 0;
            for (size_t i = 0; i < ref.tok.size(); ++i) {
                if (got.status[i] != 200 || got.tok[i].empty()) { ++failed; continue; }
                if (got.tok[i] != ref.tok[i]) ++differ;
            }
            long long checks = -1, kdiff = -1;
            if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
                if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                    (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
            const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
            long long gate_ev = 0, gpb = -1;
            const long long refused = d88_after(llog, " fresh prompts refused before a restore");
            if (const size_t at = llog.rfind("admission (tp8 loop D88)"); at != std::string::npos) {
                const size_t g = llog.find(" gate ", at), e = llog.find('\n', at);
                gate_ev = g != std::string::npos && g < e ? std::atoll(llog.c_str() + g + 6) : 0;
                gpb = d88_after(llog, " room-gate refusals asked no eviction");
            }
            /* the start line's own words (the D88 run line names 'lever GPB' in every form) */
            const bool start_line = llog.find("its re-asks with a hit too (tp8 loop D94 lever GPB)") != std::string::npos;
            fprintf(stderr, "    D94 %-26s gate %-2s%s: pool %lld tokens, F' %zu tokens (S %zu), L %zu; %d of %zu differ, %d failed; AGR refused %lld; "
                            "gate evict calls %lld; GPB refusals %lld; KV-copy checks %lld, %lld differ; %zu E lines\n",
                    a.name, fm.first, fm.second ? " + FWS" : "", phi, set.f.size(), set.s.size(), set.l.size(), differ, ref.tok.size(), failed,
                    refused, gate_ev, gpb, checks, kdiff, elines);
            CHECK_EQ(differ, 0);
            CHECK_EQ(failed, 0);
            CHECK_EQ(elines, (size_t)0);
            if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0); }
            /* The re-ask stretch depends on the host's timing (the decoders' pace against F''s arrival): on the workstation at load
             * ~15 F' was refused by AGR's early count at its first ask in every form (gate evict calls 2), so this case holds the
             * tokens and the counts' presence; GPB's own quantity is sched_test gpb's (the same gate code, a fake pool) */
            if (!std::strcmp(fm.first, "5")) {
                gate5 = gate_ev;
                CHECK(!start_line);
                CHECK_EQ(gpb, 0LL);
            } else {
                CHECK(start_line);
                CHECK(gpb >= 0);                    /* the run line names GPB's count */
                if (gpb > 0) CHECK(gate_ev <= gate5);
            }
            if (differ || failed || elines)
                fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        }
    }
}

/* tp8 loop D91 (lever SAI, fn4 host_spin + 4096, the leader): a whole lane head is issued BEFORE its step's frame is sent -- the frame
 * made where pp_ship makes it, the drafter builds queued + the frame sent once the ranks are back (the link's order unchanged; on
 * the host backend the head runs at issue, so X1 is out before the frame in every SAI step: lever P27's order, the worst case).
 * The DSpark-drafted pipeline serves one process's tokens at 2 lanes W(1,3), 3 lanes W(0,3), BEST's shape (4 lanes BG 2, READY_FIRST,
 * FOL_ORDER 2, follower segments) with the KV-copy check every 4 trunk steps, BEST's drafting form at low load (lever DHD's head +
 * the reference confidence gate), D80's issue-ahead (its heads issued in the drafter wait go through SAI too), D79's builds in the
 * drafter wait, and in process (POST 4096 -> 0; 8192 refused); SAI's run line counts the heads. Unset / 1 lane: no SAI line. */
TEST(d91_heads_issued_before_their_frame_keep_one_process_tokens) {
    REQUIRE(worldds().ok);
    const std::vector<std::string> spec = { "--num-speculative-tokens", "3" };
    std::vector<Drafted> ref;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", cat(spec, { "--max-num-seqs", "6" })));
        ref = drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    auto post = [](int port, int v, int want) {
        std::string out;
        Call c;
        const int st = c.send(port, "/admin/fn4", json{ { "host_spin", v } }.dump()) ? c.read(&out) : -1;
        CHECK_EQ(st, want);
        if (want == 400) CHECK(out.find("lever SAI") != std::string::npos);
        if (st != want) fprintf(stderr, "    POST host_spin %d: %d %s\n", v, st, out.c_str());
    };
    auto sai_heads = [](const std::string& log) -> long long {   /* the last SAI line's count, -1 = none */
        const char* key = " whole heads issued before their frame was sent (lever SAI";
        const size_t at = log.rfind(key);
        if (at == std::string::npos) return -1;
        const size_t b = log.rfind("two-node pipeline: ", at);
        return b == std::string::npos ? -1 : std::atoll(log.c_str() + b + 19);
    };
    struct Arm { const char* name; int lanes; const char* cut; const char* env; bool best = false, kvc = false, gate = false, d80 = false,
                 d79 = false, post = false; int bnd = 0; };   /* bnd (tp8 loop D91b): 1 = heads over SAI's load bound expected, 2 = none */
    auto sai_over = [](const std::string& log) -> long long {   /* D91b: the last SAI line's heads over the load bound, -1 = none */
        const char* key = " heads shipped first over the load bound (lever SAI";
        const size_t at = log.rfind(key);
        if (at == std::string::npos) return -1;
        const size_t b = log.rfind("; ", at);
        return b == std::string::npos ? -1 : std::atoll(log.c_str() + b + 2);
    };
    const Arm arms[] = {
        Arm{ "2 lanes W(1,3)", 2, "1,3", "4096" },
        Arm{ "3 lanes W(0,3)", 3, "0,3", "4096" },
        Arm{ "BEST's shape + KV check 4", 4, "1,3", "4096", true, true },
        Arm{ "BEST's shape + DHD + confidence gate", 4, "1,3", "4096", true, false, true },
        Arm{ "BEST's shape + D80 issue-ahead + KV check 4", 4, "1,3", "4096", true, true, false, true },
        Arm{ "2 lanes W(1,3) + D79 builds in the drafter wait + spin 20 at the barrier", 2, "1,3", "4372", false, false, false, false, true },
        Arm{ "2 lanes W(1,3), POST 4096 -> 0", 2, "1,3", nullptr, false, false, false, false, false, true },
        Arm{ "1 lane W(0,2)", 1, "0,2", "4096" },
        Arm{ "2 lanes W(1,3) unset", 2, "1,3", nullptr },
        /* tp8 loop D91b (lever SAI's load bound, + 8192 x L): L 1 = SAI for the two prompts alone, the first head over it once the
         * four at once decode; L 63 = never over it; BEST's shape at L 2 */
        Arm{ "2 lanes W(1,3) + load bound 1", 2, "1,3", "12288", false, false, false, false, false, false, 1 },
        Arm{ "2 lanes W(1,3) + load bound 63", 2, "1,3", "520192", false, false, false, false, false, false, 2 },
        Arm{ "BEST's shape + load bound 2 + KV check 4", 4, "1,3", "20480", true, true, false, false, false, false, 1 },
    };
    for (const Arm& a : arms) {
        std::vector<std::string> env = kSplitEnv;
        if (a.env) env.push_back(std::string("RADIANCE_HOST_SPIN=") + a.env);
        if (a.best) env = cat(env, kBest);
        if (a.gate) env = cat(env, { "RADIANCE_DRAFT_HEAD_CUT=1", "RADIANCE_DEBUG_DRAFT_CONF=1", "RADIANCE_FN4_DSPARK_CONF=1" });
        if (a.d80) env.push_back("RADIANCE_PP_ISSUE_AHEAD=1");
        if (a.kvc) {   /* the stand-in copies its KV layers so the core's check has something to compare */
            env.push_back("RADIANCE_LLAMA_PP_KVCOPY=1");
            env.push_back("RADIANCE_PP_KV_CHECK=4");
        }
        Serving pp;
        pp.model = worldds().llama_rad;
        if (a.d80) pp.lenv_more.push_back("RADIANCE_PP_POST_AHEAD=1");
        if (a.d79) pp.lenv_more.push_back("RADIANCE_PP_DRAFT_SHIP=1");
        std::vector<std::string> ex = spec;
        if (a.gate) ex = cat(ex, { "--draft-window", "adaptive" });
        REQUIRE(pp.start(a.cut, cat(ex, lane_shape(a.lanes)), env));
        std::vector<Drafted> got, again;
        if (a.post) {
            post(pp.port, 4096, 200);
            got = drafted_set(pp.port);
            post(pp.port, 0, 200);
            again = drafted_set(pp.port);
            post(pp.port, 8192, 400);
            post(pp.port, 8192 * 3, 400);         /* D91b: a load bound without the SAI bit */
            post(pp.port, 4096 + 8192 * 64, 400);
            post(pp.port, 4096 + 8192 * 2, 200);  /* ... and with it */
            post(pp.port, 0, 200);
        } else {
            got = drafted_set(pp.port);
        }
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0, differ2 = 0;
        long long drafted = 0, accepted = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].tok.empty());
            if (ref[i].tok != got[i].tok) ++differ;
            drafted += got[i].drafted;
            accepted += got[i].accepted;
            if (a.post && (i >= again.size() || ref[i].tok != again[i].tok)) ++differ2;
        }
        long long kv_ok = 0;
        for (size_t at = 0; (at = flog.find("on both nodes (", at)) != std::string::npos; ++at) ++kv_ok;
        long long n_post = -1;   /* D80's heads issued in the drafter wait */
        if (const size_t at = llog.rfind(" lane steps' heads issued in their lane's drafter wait after the commit"); at != std::string::npos) {
            const size_t b = llog.rfind("two-node pipeline: ", at);
            if (b != std::string::npos) n_post = std::atoll(llog.c_str() + b + 19);
        }
        const long long n_sai = sai_heads(llog), n_over = sai_over(llog);
        const int elines = (int)count_of(llog, "\nE ") + (int)count_of(flog, "\nE ");
        fprintf(stderr, "    D91 %s: %d of %zu prompts differ%s%d); %lld drafted, %lld accepted; SAI heads %lld (over the load bound %lld); D80 "
                        "heads %lld; KV checks equal %lld; E lines %d\n", a.name, differ, ref.size(), a.post ? " (after POST 0: " : " (",
                differ2, drafted, accepted, n_sai, n_over, n_post, kv_ok, elines);
        if (const size_t at = llog.rfind(" whole heads issued before their frame was sent"); at != std::string::npos) {
            const size_t b = llog.rfind("two-node pipeline: ", at), e = llog.find('\n', at);
            fprintf(stderr, "      %s\n", llog.substr(b, e == std::string::npos ? std::string::npos : e - b).c_str());
        }
        if (differ || differ2 || elines)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 20).c_str());
        CHECK_EQ(differ, 0);
        CHECK_EQ(differ2, 0);
        CHECK_EQ(elines, 0);
        CHECK(drafted > accepted);
        CHECK(accepted > 0);
        if (a.lanes == 1 || (!a.env && !a.post)) {
            CHECK_EQ(n_sai, -1);   /* one lane: the classic step loop ships as before; unset: no line */
        } else {
            CHECK(n_sai > 0);
            if (a.post) CHECK(llog.find("host_spin 0 now") != std::string::npos);   /* the run's end line, after POST 0 */
        }
        if (a.d80) CHECK(n_post > 0);
        if (a.bnd == 1) CHECK(n_over > 0);    /* D91b: the four at once decoded over L */
        if (a.bnd == 2) CHECK_EQ(n_over, 0LL);
        if (a.bnd) CHECK(llog.find("L " + std::to_string(std::atoi(a.env) >> 13) + " now") != std::string::npos);
        if (a.kvc) {
            CHECK(kv_ok >= 4);
            CHECK(flog.find("NOT the owner's bytes") == std::string::npos);
        }
    }
}

/* tp8 loop P81 (PREFILL round 82): fn4 pp_merge 1 (the MERGE track's form 1: the decode lanes run as ONE lane while a BG lane has a step
 * in flight or a newcomer in its inbox) BESIDE TODAY'S LANE LEVERS -- the merge's own cases (merged_decode_lanes_ / merge_holds_ /
 * relay_lane_) predate WST (pp_wait_steal 258 / 770: off while merged, lanes.cpp wait_scan_locked), LBG (pp_long_bg 2: a merged lane's
 * MIXED chunk of a two-chunk prompt lent to an idle BG lane), RBG 1 and SNH 1. A c4-shaped load: four clients in a closed loop (each a
 * short prompt with a long decode, then a short follow-up), and beside them two waves of newcomers (~600-token prompts, one of 1,800 =
 * two chunks at the 1,040 budget), at BEST's lane shape 4 lanes BG 2 W(1,3) with follower segments, READY_FIRST and the KV copy
 * checked: env 1 with WST 258 (BEST's) and with 770 (WSL), POST 1 at W(0,2), and the control without the merge. Every request = one
 * process's tokens, KV copies byte-equal, 0 E lines; the merge arms merge, split and move requests in / out; the control never merges. */
std::vector<std::vector<int32_t>> p81_set(int port) {
    std::vector<std::vector<int32_t>> out(12);
    std::vector<std::future<void>> f;
    for (int c = 0; c < 4; ++c)
        f.push_back(std::async(std::launch::async, [&out, port, c] {
            out[(size_t)(2 * c)] = complete(port, prompt_ids(8100 + (uint64_t)c, 12 + 4 * (size_t)c), 150 + 10 * c);
            out[(size_t)(2 * c + 1)] = complete(port, prompt_ids(8110 + (uint64_t)c, 40 + 16 * (size_t)c), 30 + 4 * c);
        }));
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    std::vector<std::future<std::vector<int32_t>>> g;
    for (uint64_t s : { 8171, 8172 }) {
        g.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 600 + 40 * (s - 8171)), 40); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    g.push_back(std::async(std::launch::async, [port] { return complete(port, prompt_ids(8181, 1800), 30); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    g.push_back(std::async(std::launch::async, [port] { return complete(port, prompt_ids(8182, 640), 40); }));
    for (auto& x : f) x.get();
    for (size_t k = 0; k < g.size(); ++k) out[8 + k] = g[k].get();
    return out;
}

TEST(p81_merge_beside_todays_lane_levers_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "1040", "--max-model-len", "2048" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", ext));
        ref = p81_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { const char* name; const char* cut; int merge; bool post; const char* wst; bool kvc = true; };
    long long merges_all = 0, moved_all = 0;
    long long mlb2_merges = -1;   /* lever MLB: N 2's merges, below N 8's in the same run */
    for (const Arm a : { Arm{ "m1 wst 258", "1,3", 1, false, "258" }, Arm{ "m1 wsl 770", "1,3", 1, false, "770" },
                         Arm{ "m1 POST, wst 258", "0,2", 1, true, "258" }, Arm{ "control (no merge), wst 258", "1,3", 0, false, "258" }, Arm{ "m1 wst 258, no KV check", "1,3", 1, false, "258", false },
                         Arm{ "control, no KV check", "1,3", 0, false, "258", false },
                         /* tp8 loop P81 lever MLB (+ 128 x N): the four decoders keep the decode load at 4 or more, so N 2 never merges
                          * (its rounds over the bound counted) and N 8 merges as 1 does */
                         Arm{ "mlb N 2", "1,3", 1 + 128 * 2, false, "258" }, Arm{ "mlb N 8", "1,3", 1 + 128 * 8, false, "258" },
                         Arm{ "mlb N 8 POST", "0,2", 1 + 128 * 8, true, "258" } }) {
        std::vector<std::string> env = kSplitEnv;
        for (const char* v : { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_LONG_BG=2", "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_SNAP_HEAD=1",
                               "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15",
                               "RADIANCE_PP_READY_FIRST=1" })
            env.push_back(v);
        if (a.kvc) {
            env.push_back("RADIANCE_LLAMA_PP_KVCOPY=1");
            env.push_back("RADIANCE_PP_KV_CHECK=4");   /* every 4 trunk steps: a check due drains the lanes behind a BG step's tail, so at 1 no decode step (merged or not) runs while a BG step is in flight */
        }
        env.push_back(std::string("RADIANCE_PP_WAIT_STEAL=") + a.wst);
        if (!a.post && a.merge) env.push_back("RADIANCE_PP_MERGE=" + std::to_string(a.merge));
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back("4");
        Serving pp;
        REQUIRE(pp.start(a.cut, ex, env));
        if (a.post) {
            Call c;
            std::string out;
            const int st = c.send(pp.port, "/admin/fn4", json{ { "pp_merge", a.merge } }.dump()) ? c.read(&out) : -1;
            CHECK_EQ(st, 200);
            if (st != 200) fprintf(stderr, "    POST pp_merge: %d %s\n", st, out.c_str());
            if (a.merge >= 128)   /* lever MLB's refusals: a bound without bit 1 / 2, past N 63 */
                for (int bad : { 128, 128 * 5 + 4, 127 + 128 * 63 + 1 }) {
                    Call r;
                    std::string o2;
                    const int s2 = r.send(pp.port, "/admin/fn4", json{ { "pp_merge", bad } }.dump()) ? r.read(&o2) : -1;
                    CHECK_EQ(s2, 400);
                    CHECK(o2.find("lever MLB") != std::string::npos);
                }
        }
        const std::vector<std::vector<int32_t>> got = p81_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long merges = -1, drains = -1, splits = -1, steps_m = -1, tok_m = -1, rows_m = -1, steps_s = -1, moved_in = -1, moved_out = -1;
        double drain_ms = 0, merged_s = 0, wall_s = 0;
        int pm = -1;
        if (const size_t at = llog.rfind("two-node pipeline: merge over the run (fn4 pp_merge="); at != std::string::npos) {
            (void)std::sscanf(llog.c_str() + at, "two-node pipeline: merge over the run (fn4 pp_merge=%d, tp8 MERGE): %lld merges (%lld "
                                                 "drains, %lf ms), %lld splits, merged %lf s of %lf s; decode lane steps merged %lld (%lld "
                                                 "tokens, %lld rows) / split %lld", &pm, &merges, &drains, &drain_ms, &splits, &merged_s,
                              &wall_s, &steps_m, &tok_m, &rows_m, &steps_s);
            if (const size_t mi = llog.find("requests moved in ", at); mi != std::string::npos)
                (void)std::sscanf(llog.c_str() + mi, "requests moved in %lld / out %lld", &moved_in, &moved_out);
        }
        long long wst = -1;
        if (const size_t at = llog.find("lever WST (fn4 pp_wait_steal "); at != std::string::npos) {
            int d = 0;
            (void)std::sscanf(llog.c_str() + at, "lever WST (fn4 pp_wait_steal %d now, tp8 loop P65): %lld", &d, &wst);
        }
        long long lbg = -1;
        if (const size_t at = llog.rfind("; lever LBG (fn4 pp_long_bg "); at != std::string::npos) {
            int v = 0;
            (void)std::sscanf(llog.c_str() + at, "; lever LBG (fn4 pp_long_bg %d now, tp8 loop P59b): %lld", &v, &lbg);
        }
        long long mlb_over = -1;   /* tp8 loop P81 lever MLB: the merge line's rounds over the bound */
        int mlb_n = -1;
        if (const size_t at = llog.rfind("; lever MLB (+ 128 x N, tp8 loop P81) bound "); at != std::string::npos)
            (void)std::sscanf(llog.c_str() + at, "; lever MLB (+ 128 x N, tp8 loop P81) bound %d: %lld", &mlb_n, &mlb_over);
        const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
        const int kv_n = (int)count_of(flog, "on both nodes (");
        const int elines = (int)count_of(llog, "\nE ") + (int)count_of(flog, "\nE ");
        fprintf(stderr, "    P81 %s, 4 lanes BG 2 W(%s): %d of %zu requests differ; KV copy %s (%d checks); E lines %d; pp_merge %d: %lld merges "
                        "(%lld drains, %.1f ms), %lld splits, merged %.2f of %.2f s; lane steps merged %lld (%lld tokens, %lld rows) / split "
                        "%lld; moved in %lld / out %lld; WST takes %lld; LBG pieces %lld; MLB bound %d, rounds over it %lld\n", a.name, a.cut, differ,
                ref.size(), kv_equal ? "byte-equal" : "DIFFERS", kv_n, elines, pm, merges, drains, drain_ms, splits, merged_s, wall_s, steps_m,
                tok_m, rows_m, steps_s, moved_in, moved_out, wst, lbg, mlb_n, mlb_over);
        if (differ || elines || !kv_equal)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 30).c_str());
        CHECK_EQ(differ, 0);
        CHECK(kv_equal);
        CHECK_EQ(elines, 0);
        CHECK(wst >= 0);   /* WST's run-end line: the lever is on in every arm */
        if (a.kvc && std::string(a.cut) == "1,3") CHECK(kv_n >= 4);   /* the copy was checked while lanes merged and split */
        CHECK(llog.find("RADIANCE_PP_LONG_BG=2 (tp8 loop P59b, lever LBG") != std::string::npos);
        if (a.merge >= 128) {   /* tp8 loop P81 lever MLB */
            CHECK_EQ(pm, a.merge);
            CHECK_EQ(mlb_n, a.merge >> 7);
            CHECK(llog.find("lever MLB (fn4 pp_merge + 128 x N, tp8 loop P81)") != std::string::npos || a.post);
            if ((a.merge >> 7) < 4) {   /* over the bound while the four decoders run: refused rounds; a merge only at the load's edges */
                CHECK(mlb_over > 0);
                mlb2_merges = std::max(0LL, merges);
                continue;
            }
            CHECK(merges > 0);
            CHECK(moved_in > 0);
            CHECK_EQ(mlb_over, 0LL);   /* the load (<= 8) never over N 8 */
            if (!a.post && mlb2_merges >= 0) CHECK(merges > mlb2_merges);
            continue;
        }
        if (a.merge) {
            CHECK_EQ(pm, a.merge);
            CHECK_EQ(mlb_n, 0);
            CHECK(merges > 0);
            CHECK(splits > 0);
            CHECK(steps_m > 0);
            CHECK(moved_in > 0);
            CHECK(moved_out > 0);
            if (merges > 0) merges_all += merges;
            if (moved_in > 0) moved_all += moved_in;
        } else {
            CHECK(merges <= 0);
        }
    }
    fprintf(stderr, "    P81 over the three merge arms: %lld merges, %lld requests moved in\n", merges_all, moved_all);
}

/* tp8 loop P81 (PREFILL round 82), the drafted form: the merge in BEST's drafting form at low load -- the DSpark llama world (block 3,
 * --draft-window adaptive) with lever DHD's head (RADIANCE_DRAFT_HEAD_CUT=1 + fn4 draft_head_cut 1) and the reference confidence gate
 * (dspark_conf 1, the test confidence source), BEST's lane shape 4 lanes BG 2 W(1,3) with WST 258, LBG 2, RBG 1, SNH 1: four drafted
 * decoders (the c4 cell's shape), then two ~500-token newcomers lent to the BG lanes beside them (the merged lane then carries the four
 * drafted sequences and their DraftController moves with them) -- pp_merge 1 at start and the control. Every request's greedy tokens =
 * the plain one-process run's (rule B: the merge moves only which lane verifies a sequence's drafts), drafts made and accepted, the
 * merge arm merges and runs merged lane steps; the control never merges. */
std::vector<Drafted> p81_drafted_set(int port) {
    std::vector<std::future<Drafted>> f;
    for (uint64_t s : { 8201, 8202, 8203, 8204 })
        f.push_back(std::async(std::launch::async, [port, s] { return complete_drafted(port, prompt_ids(s, 20 + 6 * (s - 8201)), 120); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    for (uint64_t s : { 8271, 8272 }) {
        f.push_back(std::async(std::launch::async, [port, s] { return complete_drafted(port, prompt_ids(s, 480 + 40 * (s - 8271)), 20); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
    std::vector<Drafted> out;
    for (auto& x : f) out.push_back(x.get());
    return out;
}

TEST(p81b_merge_in_bests_drafting_form_keeps_one_process_tokens) {
    REQUIRE(worldds().ok);
    std::vector<Drafted> plain;
    {
        Serving one;
        one.model = worldds().llama_rad;
        REQUIRE(one.start("", { "--num-speculative-tokens", "0", "--max-num-seqs", "8", "--max-num-batched-tokens", "1040" }));
        plain = p81_drafted_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    for (const int merge : { 1, 0 }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                                        "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                                                        "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_WAIT_STEAL=258", "RADIANCE_PP_LONG_BG=2",
                                                        "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_SNAP_HEAD=1", "RADIANCE_DRAFT_HEAD_CUT=1",
                                                        "RADIANCE_DEBUG_DRAFT_CONF=1", "RADIANCE_FN4_DSPARK_CONF=1" });
        if (merge) env.push_back("RADIANCE_PP_MERGE=" + std::to_string(merge));
        Serving s;
        s.model = worldds().llama_rad;
        REQUIRE(s.start("1,3", { "--num-speculative-tokens", "3", "--draft-window", "adaptive", "--max-num-seqs", "8",
                                 "--max-num-batched-tokens", "1040", "--pp-lanes", "4" }, env));
        {
            Call c;
            std::string out;
            const int st = c.send(s.port, "/admin/fn4", json{ { "draft_head_cut", 1 } }.dump()) ? c.read(&out) : -1;
            if (st != 200) fprintf(stderr, "    POST draft_head_cut 1: %d %s\n", st, out.substr(0, 300).c_str());
            CHECK_EQ(st, 200);
        }
        const std::vector<Drafted> got = p81_drafted_set(s.port);
        kill(s.lead.child.pid, SIGTERM);
        const int lrc = s.lead.finish(60), frc = s.fol.finish(30);
        const std::string llog = s.lead.output(), flog = s.fol.output();
        REQUIRE_EQ(got.size(), plain.size());
        int differ = 0;
        long long drafted = 0, accepted = 0;
        for (size_t i = 0; i < plain.size(); ++i) {
            CHECK(!got[i].tok.empty());
            differ += got[i].tok != plain[i].tok;
            drafted += got[i].drafted;
            accepted += got[i].accepted;
        }
        long long merges = -1, drains = -1, splits = -1, steps_m = -1, tok_m = -1, rows_m = -1, steps_s = -1, moved_in = -1, moved_out = -1;
        double drain_ms = 0, merged_s = 0, wall_s = 0;
        int pm = -1;
        if (const size_t at = llog.rfind("two-node pipeline: merge over the run (fn4 pp_merge="); at != std::string::npos) {
            (void)std::sscanf(llog.c_str() + at, "two-node pipeline: merge over the run (fn4 pp_merge=%d, tp8 MERGE): %lld merges (%lld "
                                                 "drains, %lf ms), %lld splits, merged %lf s of %lf s; decode lane steps merged %lld (%lld "
                                                 "tokens, %lld rows) / split %lld", &pm, &merges, &drains, &drain_ms, &splits, &merged_s,
                              &wall_s, &steps_m, &tok_m, &rows_m, &steps_s);
            if (const size_t mi = llog.find("requests moved in ", at); mi != std::string::npos)
                (void)std::sscanf(llog.c_str() + mi, "requests moved in %lld / out %lld", &moved_in, &moved_out);
        }
        const int elines = (int)count_of(llog, "\nE ") + (int)count_of(flog, "\nE ");
        fprintf(stderr, "    P81b pp_merge %d, BEST's drafting form, 4 lanes BG 2 W(1,3): %d of %zu requests differ from the plain run; %lld drafted, "
                        "%lld accepted; exit %d / %d; E lines %d; %lld merges, %lld splits, merged %.2f of %.2f s; lane steps merged %lld (%lld "
                        "tokens, %lld rows) / split %lld; moved in %lld / out %lld\n", merge, differ, plain.size(), drafted, accepted, lrc, frc,
                elines, merges, splits, merged_s, wall_s, steps_m, tok_m, rows_m, steps_s, moved_in, moved_out);
        if (differ || elines) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 20).c_str());
        CHECK_EQ(differ, 0);
        CHECK_EQ(lrc, 0);
        CHECK_EQ(frc, 0);
        CHECK_EQ(elines, 0);
        CHECK(drafted > 0);
        CHECK(accepted > 0);
        CHECK(llog.find("RADIANCE_DRAFT_HEAD_CUT") != std::string::npos);
        if (merge) {
            CHECK_EQ(pm, merge);
            CHECK(merges > 0);
            CHECK(moved_in > 0);
            CHECK(steps_m > 0);
        } else {
            CHECK(merges <= 0);
        }
    }
}

/* tp8 loop P82 (RADIANCE_PC_MISS=1; lever PCK, fn4 pc_keep): the prefix cache's miss accounting and the run-time retention / free
 * reserve on a host family WITH state at a cut -- the tiny llama under RADIANCE_LLAMA_TEST_SWA=24 (windowed odd layers: a hit resumes
 * from a window snapshot) and --checkpoint-interval 64, with a TINY snapshot store (--checkpoint-slots 6, keep-all, BEST's policy) so
 * three conversations' snapshots evict each other the way 32 AgentX sessions' do in 512 slots. Three clients, three turns each (each
 * turn = its last prompt + that reply + 90 new ids), against one process (cache on, the store auto): at BEST's lane shape 4 lanes BG 2
 * (RBG + LBG 2, READY_FIRST, follower segments) W(2,4) with pc_keep 0 (keep-all, the quarter reserve), 1 (geometric-backoff), 17
 * (geometric-backoff, no reserve trim) and 3 (keep-all by the switch), each with the accounting on; and pc_keep 0 with it off. Every
 * turn = one process's tokens (rule A: which snapshot a hit resumes from moves, --prefix-resume exact keeps every answer); the run-end
 * 'prefix cache (tp8 loop P82 ...' line names the switch's value and, with the accounting on, its lookups and the store's
 * evictions by reason; keep-all's tiny store loses turns to a full store and says so ('prefix lookup (tp8 loop P82)' lines). */
TEST(p82_prefix_miss_accounting_and_pc_keep_on_a_state_cut_serve_one_process_tokens) {
    REQUIRE(world().ok);
    auto cnt = [](const std::string& s, const std::string& what) {
        size_t n = 0;
        for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + what.size())) ++n;
        return n;
    };
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(9);
        std::vector<std::future<void>> cl;
        for (int c = 0; c < 3; ++c)
            cl.push_back(std::async(std::launch::async, [&, c] {
                std::vector<int32_t> p = prompt_ids(8200 + c, 300 + 40 * c);
                for (int k = 0; k < 3; ++k) {
                    std::vector<int32_t>& o = out[(size_t)(3 * c + k)];
                    o = complete(port, p, 10 + 2 * c);
                    p.insert(p.end(), o.begin(), o.end());
                    const std::vector<int32_t> more = prompt_ids(8300 + 10 * c + k, 90);
                    p.insert(p.end(), more.begin(), more.end());
                }
            }));
        for (auto& f : cl) f.get();
        return out;
    };
    const std::vector<std::string> swa = { "RADIANCE_LLAMA_TEST_SWA=24" };
    const std::vector<std::string> ck = { "--checkpoint-interval", "64" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", cat({ "--max-num-seqs", "6" }, ck), swa));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { int keep; bool pmr; };
    long long lossy_keepall = 0;
    for (const Arm arm : { Arm{ 0, true }, Arm{ 1, true }, Arm{ 17, true }, Arm{ 3, true }, Arm{ 0, false } }) {
        std::vector<std::string> env = cat(swa, { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                                                  "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_BG_LANE=2",
                                                  "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=2" });
        if (arm.pmr) env.push_back("RADIANCE_PC_MISS=1");
        if (arm.keep) env.push_back("RADIANCE_PC_KEEP=" + std::to_string(arm.keep));
        Serving sv;
        REQUIRE(sv.start("2,4", cat({ "--max-num-seqs", "6", "--pp-lanes", "4", "--checkpoint-slots", "6", "--checkpoint-policy",
                                      "keep-all" }, ck), env));
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        /* the aggregate hit rate (the live line's prefix_hit, the vLLM gauge) = the lanes' summed cached / prompt tokens, not one
         * lane's own ratio (COORD 05:06) */
        std::this_thread::sleep_for(std::chrono::milliseconds(150));   /* every lane's idle publish of its metrics */
        const std::string mt = get(sv.port, "/metrics");
        const double gauge = metric(mt, "vllm:gpu_prefix_cache_hit_rate"), cached = metric(mt, "radiance:attn_cached_tokens_total"),
                     prompt = metric(mt, "vllm:prompt_tokens_total");
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        fprintf(stderr, "    P82 pc_keep %2d: hit-rate gauge %.4f, cached / prompt tokens %.0f / %.0f = %.4f\n", arm.keep, gauge, cached, prompt,
                prompt > 0 ? cached / prompt : -1.0);
        CHECK(prompt > 0);
        CHECK(cached > 0);
        CHECK(std::fabs(gauge - cached / prompt) < 0.002);
        int now = -1;
        long long looked = -1, resumed = -1, lossy = -1, lost = -1;
        const size_t at = llog.rfind("two-node pipeline: prefix cache (tp8 loop P82; fn4 pc_keep ");
        if (at != std::string::npos) {
            (void)std::sscanf(llog.c_str() + at, "two-node pipeline: prefix cache (tp8 loop P82; fn4 pc_keep %d now", &now);
            const size_t b = llog.find("): ", at);
            if (b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "): %lld admissions looked up (%lld tokens resumed), %lld of them short of what was "
                                                    "evicted by %lld tokens", &looked, &resumed, &lossy, &lost);
        }
        const std::string line = at == std::string::npos ? std::string() : llog.substr(at, llog.find('\n', at) - at);
        const size_t per = cnt(llog, "prefix lookup (tp8 loop P82): request ");
        const size_t elines = cnt(llog, "\nE ") + cnt(flog, "\nE ");
        fprintf(stderr, "    P82 pc_keep %2d, accounting %s: %d of %zu turns differ; run-end pc_keep %d, %lld lookups, %lld tokens resumed, %lld "
                        "short by %lld tokens; %zu per-request lines; %zu E lines\n      %s\n", arm.keep, arm.pmr ? "on " : "off", differ,
                ref.size(), now, looked, resumed, lossy, lost, per, elines, line.c_str());
        if (differ || elines) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 30).c_str());
        CHECK_EQ(differ, 0);
        CHECK_EQ(elines, (size_t)0);
        CHECK(llog.find(arm.pmr ? "lanes: prefix cache (tp8 loop P82): miss accounting on" : "miss accounting on") != std::string::npos ||
              (!arm.pmr && !arm.keep));
        if (arm.pmr) {
            CHECK_EQ(now, arm.keep);
            CHECK(looked >= 6);   /* the six follow-up turns at least */
            CHECK(resumed >= 0);
            CHECK_EQ((long long)per, lossy);
            CHECK(line.find(arm.keep % 4 == 1 ? "retention 'geometric-backoff'" : "retention 'keep-all'") != std::string::npos);
            if (arm.keep % 4 != 1) lossy_keepall += lossy;
        } else {
            CHECK_EQ(at, std::string::npos);   /* pc_keep 0 and the accounting off: no line, today's log */
            CHECK_EQ(per, (size_t)0);
        }
    }
    fprintf(stderr, "    P82: %lld turns short under keep-all's six slots\n", lossy_keepall);
    CHECK(lossy_keepall > 0);
}

/* tp8 loop D95 (lever LSO, fn4 pp_lead_seg + 524288; DECODE round 91): a long prompt's PIECES (LBG's, RADIANCE_PP_LONG_BG=2, lent to the BG
 * lanes while the home lane decodes) run their leader parts in segments, in position order. W(2,4) of the six-layer llama: the leader's head
 * [0, 2) with LEAD_SEG=1's boundary 1 and its tail [4, 6) with boundary 5, the follower [2, 4) in one-layer segments; the KV copy on
 * (RADIANCE_LLAMA_PP_KVCOPY: X1 carries layer h - 1's KV = deepseek41's source 8 at W(10,32), the layer F81 broke) and the KV-copy check at
 * every trunk step; 4 lanes BG 2, FOL_ORDER 2, READY_FIRST; the leader's and the follower's segments paced 15 ms (the _TEST_WAIT_MS envs) so
 * a later piece's head comes while an earlier piece is still in segments. Load: two decoders (form 2 segments only beside decode), then
 * three long prompts of 7-11 chunks of 256 rows, staggered, and four one-chunk newcomers. Arms: lsp (form 2, the guard keeps the pieces whole),
 * lso (form 2 + 524288, one ring), lso2 (the same, two rings: two pieces in segments at once), ng2 (+ 65536, F81's unguarded form with two
 * rings -- the negative control, printed, not required to differ: the host's timing may not land the reorder). Every request in lsp / lso /
 * lso2 = one process's tokens, the KV copies byte-equal; LSO's run line counts its pieces in segments (> 0 in each LSO arm) and its two
 * rules' acts (heads that flushed another step's head segments + tail starts held: > 0 over the two LSO arms). */
static std::vector<std::vector<int32_t>> d95_set(int port) {
    std::vector<std::vector<int32_t>> out(9);
    const double dec0 = metric(get(port, "/metrics"), "radiance:decode_tokens_total");
    auto f1 = std::async(std::launch::async, [port] { return complete(port, prompt_ids(9501, 40), 360); });
    auto f2 = std::async(std::launch::async, [port] { return complete(port, prompt_ids(9502, 56), 360); });
    for (int k = 0; k < 200 && metric(get(port, "/metrics"), "radiance:decode_tokens_total") < dec0 + 8; ++k)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::vector<std::future<std::vector<int32_t>>> f;
    for (uint64_t s : { 9511, 9512, 9513 }) {   /* long prompts: 1,700 / 2,200 / 2,700 tokens = 7 / 9 / 11 chunks of 256 */
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 1700 + 500 * (int)(s - 9511)), 16); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
    }
    for (uint64_t s : { 9521, 9522, 9523, 9524 }) {   /* whole newcomers beside them: one chunk each = whole fresh BG steps (+ 1048576's) */
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 120 + 40 * (int)(s - 9521)), 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
    }
    for (size_t i = 0; i < f.size(); ++i) out[2 + i] = f[i].get();
    out[0] = f1.get();
    out[1] = f2.get();
    return out;
}

TEST(d95_lso_runs_long_prompt_pieces_in_leader_segments_in_position_order) {
    REQUIRE(world6().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "256", "--max-model-len", "4096" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        one.model = world6().llama_rad;
        REQUIRE(one.start("", ext));
        ref = d95_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    /* wait: the leader's segment pacing in ms (40 in lso2w: a piece's tail segments outlast the next piece's body on the follower, so with
     * two rings rule 2 is what holds the later tail); mut: RADIANCE_PP_LSO_TEST_RULES (1 / 2 = LSO without rule 1 / 2: mutants, printed) */
    struct Arm { const char* name; const char* form; bool rings2; bool neg; int wait = 15; int mut = 0; };
    long long acts_all = 0, held_all = 0;
    for (const Arm a : { Arm{ "lsp", "2", false, false }, Arm{ "lso", "524290", false, false }, Arm{ "lso2", "524290", true, false },
                         Arm{ "lso2w", "524290", true, false, 40 }, Arm{ "lsop", "1572866", true, false },
                         Arm{ "ng2", "65538", true, true },
                         Arm{ "m1", "524290", true, true, 15, 1 }, Arm{ "m2w", "524290", true, true, 40, 2 } }) {
        std::vector<std::string> env = kSplitEnv;
        for (const char* v : { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_SEG_AHEAD=0",
                               "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15",
                               "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1", "RADIANCE_PP_LONG_BG=2", "RADIANCE_PP_LEAD_SEG=1" })
            env.push_back(v);
        env.push_back("RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=" + std::to_string(a.wait));
        env.push_back(std::string("RADIANCE_PP_LEAD_SEG_FORM=") + a.form);
        if (a.rings2) env.push_back("RADIANCE_PP_LEAD_SEG_RINGS=2");
        if (a.mut) env.push_back("RADIANCE_PP_LSO_TEST_RULES=" + std::to_string(a.mut));
        std::vector<std::string> ex = ext;
        ex.push_back("--pp-lanes");
        ex.push_back("4");
        Serving pp;
        pp.model = world6().llama_rad;
        REQUIRE(pp.start("2,4", ex, env));
        const std::vector<std::vector<int32_t>> got = d95_set(pp.port);
        kill(pp.lead.child.pid, SIGTERM);
        CHECK_EQ(pp.lead.finish(60), 0);
        CHECK_EQ(pp.fol.finish(30), 0);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const bool notowner = flog.find("NOT the owner's bytes") != std::string::npos;
        long long pieces = 0;
        for (size_t at = llog.find("lever LBG (fn4 pp_long_bg, tp8 loop P59b): "); at != std::string::npos;
             at = llog.find("lever LBG (fn4 pp_long_bg, tp8 loop P59b): ", at + 1)) {
            int n = 0;
            if (std::sscanf(llog.c_str() + at, "lever LBG (fn4 pp_long_bg, tp8 loop P59b): %d piece(s)", &n) == 1) pieces += n;
        }
        long long steps = -1, parts = -1;
        if (const size_t at = llog.rfind(" BG steps ran their leader parts in "); at != std::string::npos)
            if (const size_t b = llog.rfind("two-node pipeline: ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "two-node pipeline: %lld BG steps ran their leader parts in %lld segments", &steps, &parts);
        long long guard = -1;
        const char* gkey = " steps ran their parts whole by the position-order guard";
        if (const size_t at = llog.rfind(gkey); at != std::string::npos)
            if (const size_t b = llog.rfind(", ", at); b != std::string::npos) guard = std::atoll(llog.c_str() + b + 2);
        long long n = -1, nh = -1, fl = -1, fsegs = -1, tw = -1, fresh = -1;
        const std::string lkey = "two-node pipeline: lever LSO (pp_lead_seg + 524288, tp8 loop D95)";
        const bool lso_line = llog.find(lkey) != std::string::npos;
        if (const size_t at = llog.rfind(lkey); at != std::string::npos)
            if (const size_t b = llog.find(": ", at + lkey.size()); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, ": %lld steps carrying a piece of a longer prompt ran their leader parts in segments in "
                                                    "position order (%lld of them their head), %lld heads first issued another step's "
                                                    "remaining head segments of one of their requests (%lld segments), %lld tail starts",
                                  &n, &nh, &fl, &fsegs, &tw);
        if (const size_t at = llog.rfind(" BG steps of whole fresh prompts ran whole by + 1048576"); at != std::string::npos)
            if (const size_t b = llog.rfind("; ", at); b != std::string::npos) fresh = std::atoll(llog.c_str() + b + 2);
        const bool start_line = llog.find("pp_lead_seg + 524288 = lever LSO (tp8 loop D95): ON at start") != std::string::npos;
        fprintf(stderr, "    %-5s (form %s%s, pacing %d ms%s): %d of %zu requests differ; KV-copy checks %lld, %lld differ%s; LBG pieces %lld; leader: "
                        "%lld BG steps in %lld segments, the F81 guard kept %lld whole; LSO: %lld piece steps in segments (%lld heads), %lld heads "
                        "flushed another's head segments (%lld segments), %lld tail starts held\n",
                a.name, a.form, a.rings2 ? ", two rings" : "", a.wait, a.mut == 1 ? ", MUTANT no rule 1" : a.mut == 2 ? ", MUTANT no rule 2" : "",
                differ, ref.size(), checks, kdiff, notowner ? " (NOT the owner's bytes)" : "", pieces, steps, parts, guard, n, nh, fl, fsegs, tw);
        CHECK(pieces > 0);
        CHECK(steps >= 0);
        if (a.neg) {   /* F81's form / LSO's mutants: printed (the host's timing decides whether the reorder lands) */
            CHECK_EQ(guard, 0LL);
            if (a.mut) {
                CHECK(lso_line);
                if (a.mut == 1) CHECK_EQ(fl, 0LL);
                if (a.mut == 2) CHECK_EQ(tw, 0LL);
            } else {
                CHECK(!lso_line);
            }
            continue;
        }
        CHECK_EQ(differ, 0);
        CHECK(checks > 0);
        CHECK_EQ(kdiff, 0LL);
        CHECK(!notowner);
        if (std::strcmp(a.name, "lsp") == 0) {
            CHECK(guard > 0);      /* the pieces kept whole */
            CHECK(!lso_line);
            CHECK(!start_line);
        } else {
            CHECK(start_line);
            CHECK(lso_line);
            CHECK(n > 0);
            CHECK(nh > 0);
            CHECK(nh <= n);
            CHECK(fsegs >= fl);
            if (std::strcmp(a.name, "lsop") == 0) {   /* pieces only: every segmented BG step is LSO's (whole newcomers whole: printed, timing) */
                fprintf(stderr, "    lsop: %lld whole fresh BG steps kept whole by + 1048576\n", fresh);
                CHECK_EQ(steps, n);
                CHECK(fresh >= 0);
            } else {
                CHECK_EQ(fresh, 0LL);
            }
            acts_all += std::max(0LL, fl) + std::max(0LL, tw);
            held_all += std::max(0LL, tw);
        }
        if (differ || kdiff) fprintf(stderr, "    leader:\n%s\n", tail(llog, 40).c_str());
    }
    fprintf(stderr, "    LSO's order rules acted %lld times over the four LSO arms (%lld tail starts held by rule 2)\n", acts_all, held_all);
    CHECK(acts_all > 0);
}

/* tp8 loop D95 (lever LSO) beside the admission levers BEST serves, on DECODE's H1 host family with STATE AT A CUT (P77's bed): Claude
 * Code-shaped FOLLOW-UP TURNS whose rests run 3-5 chunks of 64 (LBG 2 lends them to the BG lanes as pieces while the home decodes; RBG
 * 2 lends a hit's restore, SNH 1 saves a follow-up turn's snapshot by node part, WSH 258) at W(2,4) of the six-layer llama under
 * RADIANCE_LLAMA_TEST_SWA=24 (odd layers windowed: each node holds an odd and an even layer; window snapshots restored on both nodes;
 * the leader's head [0, 2) holds LEAD_SEG=1's boundary 1, its tail [4, 6) boundary 5; no KV copy: the SWA stand-in refuses
 * RADIANCE_LLAMA_PP_KVCOPY), the leader's segments paced 15 ms. Arms: the levers without LSO (pp_lead_seg 2: the guard keeps the
 * pieces whole) and with it (524290): every request = one process's tokens with the prefix cache OFF, the follower mirrors restores; LSO's run
 * line counts its pieces in segments (printed: how many arise is the load's timing) -- a piece carrying a snapshot restore or a snap_head
 * entry stays whole by LSO's piece check / PREFILL's snap_head check, which read the planning lane's plan (c078a805's re-select). */
TEST(d95b_lso_beside_rbg_snh_wsh_on_a_state_cut_serves_one_process_tokens) {
    REQUIRE(world6().ok);
    const std::vector<std::string> swa = { "RADIANCE_LLAMA_TEST_SWA=24" };
    const std::vector<int32_t> head = prompt_ids(9531, 300);
    auto plus = [&](int seed, int n) {
        std::vector<int32_t> v = head;
        for (int32_t x : prompt_ids(seed, n)) v.push_back(x);
        return v;
    };
    const std::vector<int32_t> f1 = plus(9532, 200), f2 = plus(9533, 300), f3 = plus(9534, 150);
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(9);
        out[0] = complete(port, head, 8);   /* primes the head's snapshots */
        std::vector<std::future<void>> cl;
        cl.push_back(std::async(std::launch::async, [&] { out[1] = complete(port, prompt_ids(9535, 90), 160); }));
        cl.push_back(std::async(std::launch::async, [&] { out[2] = complete(port, prompt_ids(9536, 70), 160); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        cl.push_back(std::async(std::launch::async, [&] { out[3] = complete(port, f1, 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        cl.push_back(std::async(std::launch::async, [&] { out[4] = complete(port, prompt_ids(9537, 50), 10); }));
        cl.push_back(std::async(std::launch::async, [&] { out[5] = complete(port, f2, 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        cl.push_back(std::async(std::launch::async, [&] { out[6] = complete(port, prompt_ids(9538, 56), 10); }));
        cl.push_back(std::async(std::launch::async, [&] { out[7] = complete(port, f3, 12); }));
        cl.push_back(std::async(std::launch::async, [&] { out[8] = complete(port, plus(9539, 240), 12); }));
        for (auto& f : cl) f.get();
        return out;
    };
    const std::vector<std::string> ext = { "--max-num-seqs", "12", "--max-num-batched-tokens", "64", "--max-model-len", "1024",
                                           "--checkpoint-interval", "64" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        one.model = world6().llama_rad;
        REQUIRE(one.start("", cat(ext, { "--no-prefix-cache" }), swa));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    const std::vector<std::string> base_env = { "RADIANCE_LLAMA_TEST_SWA=24", "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_SEG_LAYERS=1",
                                                "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0",
                                                "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_BG_RESTORE=2", "RADIANCE_PP_LONG_BG=2",
                                                "RADIANCE_PP_SNAP_HEAD=1", "RADIANCE_PP_WAIT_STEAL=258", "RADIANCE_PP_LEAD_SEG=1",
                                                "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15" };
    for (const char* form : { "2", "524290" }) {
        Serving sv;
        sv.model = world6().llama_rad;
        REQUIRE(sv.start("2,4", cat(ext, { "--pp-lanes", "4" }), cat(base_env, { std::string("RADIANCE_PP_LEAD_SEG_FORM=") + form })));
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long rs = -1, sa = -1, wb = -1;
        if (const size_t at = flog.find("checkpoint restore(s) and "); at != std::string::npos)
            if (const size_t ls = flog.rfind("follower: ", at); ls != std::string::npos)
                std::sscanf(flog.c_str() + ls, "follower: %lld checkpoint restore(s) and %lld save(s) mirrored from the leader's steps, "
                                               "%lld window", &rs, &sa, &wb);
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
        auto part = [&](const char* key) {   /* the last run-end line's part from `key` to its ';' */
            const size_t at = llog.rfind(key);
            if (at == std::string::npos) return std::string("(none)");
            const size_t e = llog.find_first_of(";\n", at + 1);
            return llog.substr(at, (e == std::string::npos ? llog.size() : e) - at);
        };
        long long guard = -1;
        if (const size_t at = llog.rfind(" steps ran their parts whole by the position-order guard"); at != std::string::npos)
            if (const size_t b = llog.rfind(", ", at); b != std::string::npos) guard = std::atoll(llog.c_str() + b + 2);
        fprintf(stderr, "    W(2,4) 4 lanes BG 2, window 24, RBG 2 + LBG 2 + SNH 1 + WSH 258, pp_lead_seg %s: %d of %zu requests differ from one "
                        "process (cache off); KV copy %s (%lld checks, %lld differ); the follower mirrored %lld restore(s), %lld save(s); guard "
                        "kept %lld whole; %s | %s | %s\n", form, differ, ref.size(), kv_equal ? "byte-equal" : "DIFFERS", checks, kdiff, rs, sa,
                guard, part("lever LSO (pp_lead_seg + 524288, tp8 loop D95): ").c_str(), part("lever RBG (fn4 pp_bg_restore").c_str(),
                part("lever SNH (fn4 pp_snap_head").c_str());
        if (differ || !kv_equal) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 20).c_str());
        CHECK_EQ(differ, 0);
        CHECK(kv_equal);
        CHECK(rs > 0);
        CHECK(kdiff <= 0);
        CHECK(llog.find("tp8 loop P67, lever RBG") != std::string::npos);
        if (std::strcmp(form, "524290") == 0) CHECK(llog.find("pp_lead_seg + 524288 = lever LSO (tp8 loop D95): ON at start") != std::string::npos);
    }
}

/* tp8 loop D96 (DECODE round 92): THE DS AGENTX ARM SET TOGETHER -- lever LSO (fn4 pp_lead_seg + 524288, D95: a long prompt's pieces run
 * their leader parts in segments under two order rules) beside lever LBA (fn4 pp_long_bg + 128 x k, P86: LBG's walk runs BEFORE the
 * admission walk -- a running M8 whole lend now after LBG's pieces, so which BG lane runs what may differ -- and short whole rests are
 * admitted past a head refused for budget) and the admission / prefix-cache levers the next DS AgentX starts carry: RBG 1, SNH 1, WSL
 * 770, the room gate 13 (AGR + GEV + GPB), FWS, pc_keep 17 + the miss accounting. The two KEEP candidates of that window are A/B'd as
 * separate arms on cards; this is the host case for them in ONE start. Two beds:
 * (a) d95's: W(2,4) of the six-layer llama (the leader's head [0, 2) with LEAD_SEG=1's boundary 1, its tail [4, 6) with boundary 5, the
 *     follower in one-layer segments), the KV copy (RADIANCE_LLAMA_PP_KVCOPY) + its check every trunk step, 4 lanes BG 2, FOL_ORDER 2,
 *     READY_FIRST, segments paced 15 ms; d95_set's load (two decoders, three long prompts = LBG's pieces, four one-chunk newcomers after
 *     them) with arms lso + lba (524290, one ring), lsop + lba (1572866 = pieces only, two rings) and the AgentX set on lsop, and d96_set's
 *     (four short whole rests right behind a second long head while the first one's chunks go out as pieces = LBA's asks, beside LSO's
 *     segments and the KV-copy check) with lso + lba and the AgentX set;
 * (b) d95b's state cut (RADIANCE_LLAMA_TEST_SWA=24 window snapshots restored on both nodes, no KV copy; follow-up turns whose rests run
 *     3-5 chunks of 64 beside two decoders); arms RBG 2 + SNH 1 + WSH 258 + LBG 2 + LBA + LSO, and the AgentX set on lsop.
 * Every request = one process's tokens (bed (b): the prefix cache off there), KV copies byte-equal, the follower mirrors restores in (b);
 * LSO and LBA name themselves at start and count in their run lines. How many pieces go in segments and how many rests LBA admits is the
 * host's timing (printed, with the short rests' lanes lines of the d96_set arms); required: LSO's pieces in segments > 0 over bed (a)'s
 * arms. Round 92 (three runs): LBG's early walk took 496-1,856 rows out of 3-8 plans an arm in bed (a), 0 asks there (the short rests
 * waited 134-168 ms for their lane's next plan, not behind a head refused for budget: a long prompt whose pieces are in flight is not
 * in its lane's plan); LBA's asks 0-4 and admissions 0-1 an arm in bed (b) -- its admission path is p86's case. */
/* d96's second load for bed (a): the short whole newcomers come RIGHT BEHIND a second long head while the first long prompt's chunks
 * go out as LBG's pieces, so that head is refused for the budget the running chunk took and LBA's asks (past it) admit them beside
 * LSO's pieces in segments; a third long prompt after them. */
static std::vector<std::vector<int32_t>> d96_set(int port) {
    std::vector<std::vector<int32_t>> out(9);
    const double dec0 = metric(get(port, "/metrics"), "radiance:decode_tokens_total");
    auto f1 = std::async(std::launch::async, [port] { return complete(port, prompt_ids(9601, 40), 360); });
    auto f2 = std::async(std::launch::async, [port] { return complete(port, prompt_ids(9602, 56), 360); });
    for (int k = 0; k < 200 && metric(get(port, "/metrics"), "radiance:decode_tokens_total") < dec0 + 8; ++k)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::vector<std::future<std::vector<int32_t>>> f;
    f.push_back(std::async(std::launch::async, [port] { return complete(port, prompt_ids(9611, 2200), 16); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    f.push_back(std::async(std::launch::async, [port] { return complete(port, prompt_ids(9612, 1900), 16); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    for (uint64_t s : { 9621, 9622, 9623, 9624 })   /* short whole rests behind the second long head */
        f.push_back(std::async(std::launch::async, [port, s] { return complete(port, prompt_ids(s, 40 + 10 * (int)(s - 9621)), 12); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    f.push_back(std::async(std::launch::async, [port] { return complete(port, prompt_ids(9613, 1700), 16); }));
    for (size_t i = 0; i < f.size(); ++i) out[2 + i] = f[i].get();
    out[0] = f1.get();
    out[1] = f2.get();
    return out;
}

TEST(d96_lso_beside_lba_and_the_agentx_admission_set_serves_one_process_tokens) {
    REQUIRE(world6().ok);
    struct Got { int differ = -1; long long checks = -1, kdiff = -1, rs = -1, pieces = 0, n = -1, nh = -1, fl = -1, fsegs = -1, tw = -1;
                 long long plans = -1, rows = -1, asks = -1, adm = -1; bool kv_equal = false, lso_start = false, lba_start = false; };
    auto read = [](const std::string& llog, const std::string& flog, const std::vector<std::vector<int32_t>>& ref,
                   const std::vector<std::vector<int32_t>>& got) {
        Got g;
        g.differ = 0;
        for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++g.differ;
        }
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &g.checks, &g.kdiff);
        g.kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
        if (const size_t at = flog.find("checkpoint restore(s) and "); at != std::string::npos)
            if (const size_t ls = flog.rfind("follower: ", at); ls != std::string::npos) {
                long long sa = -1, wb = -1;
                (void)std::sscanf(flog.c_str() + ls, "follower: %lld checkpoint restore(s) and %lld save(s) mirrored from the leader's steps, "
                                                     "%lld window", &g.rs, &sa, &wb);
            }
        for (size_t at = llog.find("lever LBG (fn4 pp_long_bg, tp8 loop P59b): "); at != std::string::npos;
             at = llog.find("lever LBG (fn4 pp_long_bg, tp8 loop P59b): ", at + 1)) {
            int k = 0;
            if (std::sscanf(llog.c_str() + at, "lever LBG (fn4 pp_long_bg, tp8 loop P59b): %d piece(s)", &k) == 1) g.pieces += k;
        }
        const std::string lkey = "two-node pipeline: lever LSO (pp_lead_seg + 524288, tp8 loop D95)";
        if (const size_t at = llog.rfind(lkey); at != std::string::npos)
            if (const size_t b = llog.find(": ", at + lkey.size()); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, ": %lld steps carrying a piece of a longer prompt ran their leader parts in segments in "
                                                    "position order (%lld of them their head), %lld heads first issued another step's "
                                                    "remaining head segments of one of their requests (%lld segments), %lld tail starts",
                                  &g.n, &g.nh, &g.fl, &g.fsegs, &g.tw);
        if (const size_t q = llog.rfind("two-node pipeline: lever LBA (fn4 pp_long_bg "); q != std::string::npos) {
            int v = 0, n = 0;
            (void)std::sscanf(llog.c_str() + q, "two-node pipeline: lever LBA (fn4 pp_long_bg %d now = rests of <= %d rows, tp8 loop P86): %lld "
                                                "plans ran LBG's walk before the admission walk and took %lld rows out", &v, &n, &g.plans, &g.rows);
        }
        if (const size_t q = llog.rfind("asks past a head refused for budget admitted "); q != std::string::npos)
            if (const size_t b = llog.rfind("; ", q); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "; %lld asks past a head refused for budget admitted %lld", &g.asks, &g.adm);
        g.lso_start = llog.find("pp_lead_seg + 524288 = lever LSO (tp8 loop D95): ON at start") != std::string::npos;
        g.lba_start = llog.find("(tp8 loop P86, LBA): LBG's walk runs before the admission walk") != std::string::npos;
        return g;
    };
    const std::vector<std::string> agx = { "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_SNAP_HEAD=1", "RADIANCE_PP_WAIT_STEAL=770",
                                           "RADIANCE_SCHED_ADMIT_GATE=13", "RADIANCE_PC_WALK_SKIP=1", "RADIANCE_PC_KEEP=17", "RADIANCE_PC_MISS=1" };
    long long seg_a = 0, adm_all = 0, acts_all = 0, adm_a = 0;
    /* bed (a) */
    {
        const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "256", "--max-model-len", "4096" };
        using SetFn = std::vector<std::vector<int32_t>> (*)(int);
        const SetFn sets[2] = { d95_set, d96_set };
        std::vector<std::vector<int32_t>> refs[2];
        for (int k = 0; k < 2; ++k) {
            Serving one;
            one.model = world6().llama_rad;
            REQUIRE(one.start("", ext));
            refs[k] = sets[k](one.port);
            kill(one.lead.child.pid, SIGTERM);
            CHECK_EQ(one.lead.finish(60), 0);
        }
        struct Arm { const char* name; const char* form; bool rings2; bool agx; int set; };
        for (const Arm a : { Arm{ "lso+lba", "524290", false, false, 0 }, Arm{ "lsop+lba", "1572866", true, false, 0 },
                             Arm{ "agx", "1572866", true, true, 0 }, Arm{ "lso+lba", "524290", false, false, 1 },
                             Arm{ "agx", "1572866", true, true, 1 } }) {
            const std::vector<std::vector<int32_t>>& ref = refs[a.set];
            std::vector<std::string> env = kSplitEnv;
            for (const char* v : { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_SEG_AHEAD=0",
                                   "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15",
                                   "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1", "RADIANCE_PP_LONG_BG=130", "RADIANCE_PP_LEAD_SEG=1",
                                   "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15" })
                env.push_back(v);
            env.push_back(std::string("RADIANCE_PP_LEAD_SEG_FORM=") + a.form);
            if (a.rings2) env.push_back("RADIANCE_PP_LEAD_SEG_RINGS=2");
            if (a.agx) env = cat(env, agx);
            Serving pp;
            pp.model = world6().llama_rad;
            REQUIRE(pp.start("2,4", cat(ext, { "--pp-lanes", "4" }), env));
            const std::vector<std::vector<int32_t>> got = sets[a.set](pp.port);
            kill(pp.lead.child.pid, SIGTERM);
            CHECK_EQ(pp.lead.finish(60), 0);
            CHECK_EQ(pp.fol.finish(30), 0);
            const std::string llog = pp.lead.output(), flog = pp.fol.output();
            REQUIRE_EQ(ref.size(), got.size());
            const Got g = read(llog, flog, ref, got);
            fprintf(stderr, "    (a) %s %-8s (form %s%s%s): ", a.set ? "d96_set" : "d95_set", a.name, a.form, a.rings2 ? ", two rings" : "",
                    a.agx ? ", + RBG 1 SNH 1 WSL 770 gate 13 FWS pc_keep 17 PC_MISS" : "");
            fprintf(stderr, "%d of %zu requests differ; KV-copy checks %lld, %lld differ%s; LBG pieces %lld; LSO: %lld "
                            "piece steps in segments (%lld heads), %lld heads flushed another's head segments (%lld segments), %lld tail starts "
                            "held; LBA: %lld plans took %lld rows out, %lld asks, %lld admitted\n",
                    g.differ, ref.size(), g.checks, g.kdiff, g.kv_equal ? "" : " (NOT the owner's bytes)", g.pieces, g.n, g.nh, g.fl, g.fsegs,
                    g.tw, g.plans, g.rows, g.asks, g.adm);
            if (g.differ || g.kdiff) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 20).c_str());
            CHECK_EQ(g.differ, 0);
            CHECK(g.checks > 0);
            CHECK_EQ(g.kdiff, 0LL);
            CHECK(g.kv_equal);
            CHECK(g.pieces > 0);
            CHECK(g.lso_start);
            CHECK(g.lba_start);
            CHECK(g.n >= 0);
            CHECK(g.plans >= 0);
            CHECK(g.asks >= 0);
            if (a.agx) {
                CHECK(llog.find("RADIANCE_PC_WALK_SKIP=1 (tp8 loop D93, lever FWS)") != std::string::npos);
                CHECK(llog.find("(tp8 loop D94 lever GPB)") != std::string::npos);
            }
            if (a.set == 1) {   /* the short rests' lanes lines (where they waited and how they went in) */
                adm_a += std::max(0LL, g.adm);
                for (size_t at = llog.find("lanes: request "); at != std::string::npos; at = llog.find("lanes: request ", at + 1)) {
                    long long id = 0, n = 0;
                    if (std::sscanf(llog.c_str() + at, "lanes: request %lld's prompt of %lld tokens", &id, &n) != 2 || n >= 100) continue;
                    const size_t e = llog.find('\n', at);
                    const std::string line = llog.substr(at, (e == std::string::npos ? llog.size() : e) - at);
                    fprintf(stderr, "      %s%s\n", line.substr(0, 420).c_str(), line.size() > 420 ? " ..." : "");
                }
            }
            seg_a += std::max(0LL, g.n);
            adm_all += std::max(0LL, g.adm);
            acts_all += std::max(0LL, g.fl) + std::max(0LL, g.tw);
        }
    }
    /* bed (b) */
    {
        const std::vector<std::string> swa = { "RADIANCE_LLAMA_TEST_SWA=24" };
        const std::vector<int32_t> head = prompt_ids(9631, 300);
        auto plus = [&](int seed, int n) {
            std::vector<int32_t> v = head;
            for (int32_t x : prompt_ids(seed, n)) v.push_back(x);
            return v;
        };
        const std::vector<int32_t> f1 = plus(9632, 200), f2 = plus(9633, 300), f3 = plus(9634, 150);
        auto load = [&](int port) {
            std::vector<std::vector<int32_t>> out(11);
            out[0] = complete(port, head, 8);   /* primes the head's snapshots */
            std::vector<std::future<void>> cl;
            cl.push_back(std::async(std::launch::async, [&] { out[1] = complete(port, prompt_ids(9635, 90), 160); }));
            cl.push_back(std::async(std::launch::async, [&] { out[2] = complete(port, prompt_ids(9636, 70), 160); }));
            std::this_thread::sleep_for(std::chrono::milliseconds(120));
            cl.push_back(std::async(std::launch::async, [&] { out[3] = complete(port, f1, 12); }));
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            /* short whole newcomers right behind a follow-up turn's long rest (LBA's asks) */
            cl.push_back(std::async(std::launch::async, [&] { out[4] = complete(port, prompt_ids(9637, 50), 10); }));
            cl.push_back(std::async(std::launch::async, [&] { out[9] = complete(port, prompt_ids(9640, 44), 10); }));
            cl.push_back(std::async(std::launch::async, [&] { out[5] = complete(port, f2, 12); }));
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            cl.push_back(std::async(std::launch::async, [&] { out[10] = complete(port, prompt_ids(9641, 60), 10); }));
            cl.push_back(std::async(std::launch::async, [&] { out[6] = complete(port, prompt_ids(9638, 56), 10); }));
            cl.push_back(std::async(std::launch::async, [&] { out[7] = complete(port, f3, 12); }));
            cl.push_back(std::async(std::launch::async, [&] { out[8] = complete(port, plus(9639, 240), 12); }));
            for (auto& f : cl) f.get();
            return out;
        };
        const std::vector<std::string> ext = { "--max-num-seqs", "12", "--max-num-batched-tokens", "64", "--max-model-len", "1024",
                                               "--checkpoint-interval", "64" };
        std::vector<std::vector<int32_t>> ref;
        {
            Serving one;
            one.model = world6().llama_rad;
            REQUIRE(one.start("", cat(ext, { "--no-prefix-cache" }), swa));
            ref = load(one.port);
            kill(one.lead.child.pid, SIGTERM);
            CHECK_EQ(one.lead.finish(60), 0);
        }
        const std::vector<std::string> base_env = { "RADIANCE_LLAMA_TEST_SWA=24", "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_SEG_LAYERS=1",
                                                    "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_SEG_AHEAD=0",
                                                    "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_LONG_BG=130",
                                                    "RADIANCE_PP_LEAD_SEG=1", "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15" };
        struct Arm { const char* name; std::vector<std::string> env; };
        for (const Arm& a : { Arm{ "rbh", { "RADIANCE_PP_LEAD_SEG_FORM=524290", "RADIANCE_PP_BG_RESTORE=2", "RADIANCE_PP_SNAP_HEAD=1",
                                            "RADIANCE_PP_WAIT_STEAL=258" } },
                              Arm{ "agx", cat({ "RADIANCE_PP_LEAD_SEG_FORM=1572866", "RADIANCE_PP_LEAD_SEG_RINGS=2" }, agx) } }) {
            Serving sv;
            sv.model = world6().llama_rad;
            REQUIRE(sv.start("2,4", cat(ext, { "--pp-lanes", "4" }), cat(base_env, a.env)));
            const std::vector<std::vector<int32_t>> got = load(sv.port);
            kill(sv.lead.child.pid, SIGTERM);
            CHECK_EQ(sv.lead.finish(60), 0);
            CHECK_EQ(sv.fol.finish(30), 0);
            const std::string llog = sv.lead.output(), flog = sv.fol.output();
            REQUIRE_EQ(ref.size(), got.size());
            const Got g = read(llog, flog, ref, got);
            fprintf(stderr, "    (b) %-4s (W(2,4) 4 lanes BG 2, window 24, %s): %d of %zu requests differ from one process (cache off); KV copy %s; "
                            "the follower mirrored %lld restore(s); LBG pieces %lld; LSO: %lld piece steps in segments (%lld heads), %lld "
                            "flushes, %lld tail starts held; LBA: %lld plans took %lld rows out, %lld asks, %lld admitted\n",
                    a.name, a.name[0] == 'r' ? "LSO 524290 + LBG 2 + LBA 256 + RBG 2 + SNH 1 + WSH 258"
                                             : "lsop two rings + LBG 2 + LBA 256 + RBG 1 + SNH 1 + WSL 770 + gate 13 + FWS + pc_keep 17",
                    g.differ, ref.size(), g.kv_equal ? "byte-equal" : "DIFFERS", g.rs, g.pieces, g.n, g.nh, g.fl, g.tw, g.plans, g.rows,
                    g.asks, g.adm);
            if (g.differ || !g.kv_equal) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 20).c_str());
            CHECK_EQ(g.differ, 0);
            CHECK(g.kv_equal);
            CHECK(g.rs > 0);
            CHECK(g.lso_start);
            CHECK(g.lba_start);
            CHECK(llog.find("tp8 loop P67, lever RBG") != std::string::npos);
            adm_all += std::max(0LL, g.adm);
            acts_all += std::max(0LL, g.fl) + std::max(0LL, g.tw);
        }
    }
    fprintf(stderr, "    D96: LSO piece steps in segments over bed (a) %lld; LSO's order rules acted %lld times; LBA admitted %lld rests over "
                    "the seven arms (%lld in bed (a)'s d96_set arms, beside LSO's pieces with the KV-copy check)\n", seg_a, acts_all, adm_all, adm_a);
    CHECK(seg_a > 0);
}

/* tp8 loop D96 (DECODE round 92): LSO and LBA SWITCHED WHILE PIECES ARE IN FLIGHT -- the card kit moves its arms by POST /admin/fn4 inside
 * one start (swx files, lcburst.sh), so an LSO step may be in head or tail segments when pp_lead_seg loses + 524288 (its rules must
 * still hold for it: lsg's lso flag is the step's own, rule 1 runs for every step's head) and LBA's rows may be taken out of a plan when
 * pp_long_bg loses + 128. d95's bed (W(2,4) six-layer llama, the KV copy + its check every trunk step, 4 lanes BG 2, two rings, segments
 * paced 15 ms; d95_set's load) started at pp_lead_seg 2 / pp_long_bg 2; a thread POSTs {pp_lead_seg, pp_long_bg} = (1572866, 130),
 * (524290, 2), (2, 130), (524290, 130), ... every 90 ms until the load ends. Claims: every POST 200, every request = one process's
 * tokens, the KV-copy checks 0 differ, LSO's run line counts > 0 piece steps in segments. */
TEST(d96b_lso_and_lba_switched_while_pieces_are_in_flight_serve_one_process_tokens) {
    REQUIRE(world6().ok);
    const std::vector<std::string> ext = { "--max-num-seqs", "8", "--max-num-batched-tokens", "256", "--max-model-len", "4096" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        one.model = world6().llama_rad;
        REQUIRE(one.start("", ext));
        ref = d95_set(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    std::vector<std::string> env = kSplitEnv;
    for (const char* v : { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_SEG_AHEAD=0",
                           "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_LLAMA_PP_KVCOPY=1",
                           "RADIANCE_PP_KV_CHECK=1", "RADIANCE_PP_LONG_BG=2", "RADIANCE_PP_LEAD_SEG=1", "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15",
                           "RADIANCE_PP_LEAD_SEG_FORM=2", "RADIANCE_PP_LEAD_SEG_RINGS=2" })
        env.push_back(v);
    Serving pp;
    pp.model = world6().llama_rad;
    REQUIRE(pp.start("2,4", cat(ext, { "--pp-lanes", "4" }), env));
    std::atomic<bool> done{ false };
    std::atomic<int> posts{ 0 }, bad{ 0 };
    std::thread tog([&] {
        const int forms[4][2] = { { 1572866, 130 }, { 524290, 2 }, { 2, 130 }, { 524290, 130 } };
        for (int i = 0; !done.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(90));
            if (done.load()) break;
            Call cl;
            std::string out;
            const int* f = forms[i % 4];
            const int st = cl.send(pp.port, "/admin/fn4", json{ { "pp_lead_seg", f[0] }, { "pp_long_bg", f[1] } }.dump()) ? cl.read(&out) : -1;
            ++posts;
            if (st != 200) {
                ++bad;
                fprintf(stderr, "    POST pp_lead_seg %d pp_long_bg %d: %d %s\n", f[0], f[1], st, out.substr(0, 300).c_str());
            }
        }
    });
    const std::vector<std::vector<int32_t>> got = d95_set(pp.port);
    done = true;
    tog.join();
    kill(pp.lead.child.pid, SIGTERM);
    CHECK_EQ(pp.lead.finish(60), 0);
    CHECK_EQ(pp.fol.finish(30), 0);
    const std::string llog = pp.lead.output(), flog = pp.fol.output();
    REQUIRE_EQ(ref.size(), got.size());
    int differ = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(!got[i].empty());
        if (ref[i] != got[i]) ++differ;
    }
    long long checks = -1, kdiff = -1;
    if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
        if (const size_t b = flog.rfind("(", at); b != std::string::npos)
            (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
    long long n = -1, nh = -1, fl = -1, fsegs = -1, tw = -1;
    const std::string lkey = "two-node pipeline: lever LSO (pp_lead_seg + 524288, tp8 loop D95)";
    if (const size_t at = llog.rfind(lkey); at != std::string::npos)
        if (const size_t b = llog.find(": ", at + lkey.size()); b != std::string::npos)
            (void)std::sscanf(llog.c_str() + b, ": %lld steps carrying a piece of a longer prompt ran their leader parts in segments in "
                                                "position order (%lld of them their head), %lld heads first issued another step's "
                                                "remaining head segments of one of their requests (%lld segments), %lld tail starts",
                              &n, &nh, &fl, &fsegs, &tw);
    long long plans = -1, rows = -1;
    if (const size_t q = llog.rfind("two-node pipeline: lever LBA (fn4 pp_long_bg "); q != std::string::npos) {
        int v = 0, k = 0;
        (void)std::sscanf(llog.c_str() + q, "two-node pipeline: lever LBA (fn4 pp_long_bg %d now = rests of <= %d rows, tp8 loop P86): %lld "
                                            "plans ran LBG's walk before the admission walk and took %lld rows out", &v, &k, &plans, &rows);
    }
    const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
    fprintf(stderr, "    W(2,4) 4 lanes BG 2, two rings, pp_lead_seg / pp_long_bg switched %d times in flight (%d not 200): %d of %zu requests "
                    "differ; KV-copy checks %lld, %lld differ%s; LSO: %lld piece steps in segments (%lld heads), %lld flushes (%lld segments), "
                    "%lld tail starts held; LBA: %lld plans took %lld rows out\n", posts.load(), bad.load(), differ, ref.size(), checks, kdiff,
            kv_equal ? "" : " (NOT the owner's bytes)", n, nh, fl, fsegs, tw, plans, rows);
    if (differ || kdiff) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 20).c_str());
    CHECK_EQ(differ, 0);
    CHECK(checks > 0);
    CHECK_EQ(kdiff, 0LL);
    CHECK(kv_equal);
    CHECK(posts.load() > 4);
    CHECK_EQ(bad.load(), 0);
    CHECK(n > 0);
}

/* tp8 loop P85 (lever HKT, RADIANCE_KV_TIER_PAIR=1 on both nodes + --prefix-cache-mib): the prefix cache's host KV tier on the
 * pair. A session S is answered and cached (its finished conversation copied to the host tier at once, the follower's layers by
 * the leader's kTier frames), unrelated fillers then push it out of VRAM (the pool's own size, the arm's start report), and S's
 * follow-up F comes back from the host tier: a restore chain the leader reserved, run on both nodes before F's step. Then three
 * at once (another follow-up of S, a filler, a new session). Arms: 2 lanes W(0,2); 3 lanes W(1,3) (wrap-around) with the llama KV
 * copy checked; BEST's shape 4 lanes BG 2 at W(1,3). Every token = one process's (default pool, no tier: a host-tier hit is the
 * cold run's bytes, rule A), both nodes exit 0, no E line, the follower ran every frame the leader sent (write-backs and restore
 * chains, counted on both stop lines), F hit its prefix (attention-cached tokens), the KV copy byte-equal. Negative control
 * (RADIANCE_PP_TEST_TIER_SKIP=1 on the follower: it drops the restores): F's tokens differ. */
namespace {
struct P85Set { std::vector<int32_t> s, f, g, t; std::vector<std::vector<int32_t>> fill; };
P85Set p85_set(long long n) {
    P85Set d;
    d.s = prompt_ids(851, (size_t)std::min<long long>(900, (long long)(0.22 * (double)n)));
    d.f = d.s;
    for (int32_t x : prompt_ids(852, 40)) d.f.push_back(x);
    d.g = d.s;
    for (int32_t x : prompt_ids(853, 30)) d.g.push_back(x);
    d.t = prompt_ids(854, 200);
    const size_t fl = (size_t)std::min<long long>(950, (long long)(0.34 * (double)n));
    long long put = (long long)d.s.size();
    for (uint64_t k = 0; put < (long long)(1.6 * (double)n) && k < 64; ++k) {
        d.fill.push_back(prompt_ids(860 + k, fl));
        put += (long long)fl;
    }
    return d;
}
/* The host backend has no device-domain byte-row gather / scatter (libref's are host-domain), so the tier's transfer would be
 * off: a home beside the build's with the KV tier transfer test plugin (core/plugin/testplugin/tierrows.cc, radtest_rows: u8 rows
 * only, in stream order) as a kernel library, named after libref -- what mem_test's transfer case loads by path. */
std::vector<std::string> p85_tier_args() {
    static tiny::TempDir d("pp_p85_home");
    static const bool made = [] {
        const std::string k = d / "kernels";
        return d.ok() && ::mkdir(k.c_str(), 0755) == 0 &&
               ::symlink((std::string(RAD_E2E_HOME) + "/testrows/radtest_rows.so").c_str(), (k + "/radtest_rows.so").c_str()) == 0;
    }();
    if (!made) return {};
    return { "--prefix-cache-mib", "64", "--radiance-home", d.path + ":" + RAD_E2E_HOME, "--kernels", "libref:radtest_rows" };
}
struct P85Run { std::vector<std::vector<int32_t>> tok; double f_hit = -1; };
P85Run p85_run(int port, const P85Set& d) {
    P85Run out;
    out.tok.push_back(complete(port, d.s, 8));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));   /* the tier's tick copies S out (idle) */
    for (const auto& p : d.fill) out.tok.push_back(complete(port, p, 4));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const double m0 = metric(get(port, "/metrics"), "radiance:attn_cached_tokens_total");
    out.tok.push_back(complete(port, d.f, 12));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));   /* every lane's idle publish of its metrics */
    out.f_hit = metric(get(port, "/metrics"), "radiance:attn_cached_tokens_total") - m0;
    std::vector<std::future<std::vector<int32_t>>> f;
    for (const std::vector<int32_t>* p : { &d.g, &d.fill.front(), &d.t })
        f.push_back(std::async(std::launch::async, [port, p] { return complete(port, *p, 10); }));
    for (auto& x : f) out.tok.push_back(x.get());
    return out;
}
/* "<head>A write-back batch(es) of B entries and C restore chain(s) of D entries" on a stop line, {-1..} when absent */
std::array<long long, 4> p85_line(const std::string& log, const char* head) {
    std::array<long long, 4> v = { -1, -1, -1, -1 };
    const size_t at = log.rfind(head);
    if (at != std::string::npos)
        (void)std::sscanf(log.c_str() + at + std::strlen(head), "%lld write-back batch(es) of %lld entries and %lld restore chain(s) of "
                                                                "%lld entries", &v[0], &v[1], &v[2], &v[3]);
    return v;
}
}  /* namespace */

TEST(p85_hkt_a_prefix_pushed_to_the_host_tier_comes_back_on_both_nodes_with_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> tier_args = p85_tier_args();
    REQUIRE(!tier_args.empty());
    std::vector<std::string> kvc = cat(kSplitEnv, { "RADIANCE_KV_TIER_PAIR=1", "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1",
                                                    "RADIANCE_TEST_HOST_DEVICE_ROWS=radtest_rows" });
    /* the small pool: the smallest device size whose pair pool at W(1,3), 3 lanes, the KV copy and the tier on, is >= kLo */
    constexpr long long kLo = 1800, kHi = 4000;
    const std::vector<std::string> ex3 = cat({ "--max-num-seqs", "6", "--pp-lanes", "3" }, tier_args);
    int mib = 0;
    {
        auto pool_at = [&](int m) -> long long {
            Serving pr;
            if (!pr.start("1,3", ex3, cat(kvc, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(m) }))) {
                auto ew = [](const std::string& lg) {   /* the E / W lines and the tier's */
                    std::string o;
                    for (size_t at = 0; at < lg.size();) {
                        size_t e = lg.find('\n', at);
                        if (e == std::string::npos) e = lg.size();
                        const std::string ln = lg.substr(at, e - at);
                        if (ln.rfind("E ", 0) == 0 || (ln.rfind("W ", 0) == 0 && ln.find("reference-kernels") == std::string::npos) ||
                            ln.find("tier") != std::string::npos || ln.find("radtest") != std::string::npos ||
                            ln.find("kernel lib") != std::string::npos)
                            o += ln.substr(0, 400) + "\n";
                        at = e + 1;
                    }
                    return o;
                };
                fprintf(stderr, "    P85: no start at %d MiB:\n    leader:\n%s\n    follower:\n%s\n", m, ew(pr.lead.output()).c_str(),
                        ew(pr.fol.output()).c_str());
                kill(pr.lead.child.pid, SIGTERM);
                pr.lead.finish(30);
                pr.fol.finish(30);
                return -1;
            }
            const long long p = pool_in(pr.lead.output());
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            pr.fol.finish(30);
            return p;
        };
        int lo = 48, hi = 512;
        const long long plo = pool_at(lo), phi0 = pool_at(hi);
        if (!(plo < kLo && phi0 >= kLo))
            fprintf(stderr, "    P85: pools %lld / %lld tokens at %d / %d MiB do not bracket %lld\n", plo, phi0, lo, hi, kLo);
        REQUIRE(plo < kLo && phi0 >= kLo);
        long long phi = phi0;
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            const long long p = pool_at(m);
            if (p >= kLo) { hi = m; phi = p; } else lo = m;
        }
        fprintf(stderr, "    P85: the small pool %lld tokens at %d MiB (W(1,3), 3 lanes, KV copy, tier on)\n", phi, hi);
        REQUIRE(phi < kHi);
        mib = hi;
    }
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16" };
    /* swa: P77's state cut -- the llama under RADIANCE_LLAMA_TEST_SWA=24 (odd layers windowed: window snapshots at every 64-row
     * chunk end, a hit restores them on BOTH nodes beside the tier's restore of the even layers' blocks; no KV copy there) */
    struct Arm { const char* name; const char* cut; int lanes; bool kvcopy, best, skip, swa = false; };
    long long restores_all = 0, swa_ck = -1;
    int ctl_differ = -1;
    for (const Arm a : { Arm{ "2 lanes W(0,2)", "0,2", 2, false, false, false },
                         Arm{ "3 lanes W(1,3), KV copy", "1,3", 3, true, false, false },
                         Arm{ "4 lanes BG 2 W(1,3), KV copy", "1,3", 4, true, true, false },
                         Arm{ "3 lanes W(1,3), window 24 (snapshots)", "1,3", 3, false, false, false, true },
                         Arm{ "4 lanes BG 2 W(1,3), window 24 (snapshots)", "1,3", 4, false, true, false, true },
                         Arm{ "3 lanes W(1,3), the follower drops the restores (ctl)", "1,3", 3, true, false, true } }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_KV_TIER_PAIR=1", "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib),
                                                        "RADIANCE_TEST_HOST_DEVICE_ROWS=radtest_rows" });
        if (a.kvcopy) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        if (a.swa) env.push_back("RADIANCE_LLAMA_TEST_SWA=24");
        const std::vector<std::string> ck = a.swa ? std::vector<std::string>{ "--checkpoint-interval", "64" } : std::vector<std::string>{};
        const std::vector<std::string> ex = cat(cat({ "--max-num-seqs", a.lanes >= 4 ? "8" : "6", "--pp-lanes", std::to_string(a.lanes) },
                                                    tier_args), ck);
        Serving pp;
        if (a.skip) pp.fenv_more = { "RADIANCE_PP_TEST_TIER_SKIP=1" };
        REQUIRE(pp.start(a.cut, ex, env));
        const long long n = pool_in(pp.lead.output());
        REQUIRE(n > 0);
        const P85Set d = p85_set(n);
        const P85Run got = p85_run(pp.port, d);
        kill(pp.lead.child.pid, SIGTERM);
        const int lrc = pp.lead.finish(60), frc = pp.fol.finish(30);
        const std::string llog = pp.lead.output(), flog = pp.fol.output();
        std::vector<std::vector<int32_t>> ref;
        {
            Serving one;
            REQUIRE(one.start("", cat({ "--max-num-seqs", "6" }, ck),
                              a.swa ? std::vector<std::string>{ "RADIANCE_LLAMA_TEST_SWA=24" } : std::vector<std::string>{}));
            ref = p85_run(one.port, d).tok;
            kill(one.lead.child.pid, SIGTERM);
            CHECK_EQ(one.lead.finish(60), 0);
        }
        int differ = 0;
        REQUIRE_EQ(ref.size(), got.tok.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!ref[i].empty());
            if (ref[i] != got.tok[i]) ++differ;
        }
        const size_t fi = 1 + d.fill.size();   /* F's place */
        const bool f_same = ref[fi] == got.tok[fi];
        const std::array<long long, 4> ls = p85_line(llog, "host KV tier (lever HKT, tp8 loop P85): ");
        const std::array<long long, 4> fs = p85_line(flog, "host KV tier (lever HKT, tp8 loop P85): ");
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
        size_t elines = 0;
        for (const std::string* lg : { &llog, &flog })
            for (size_t at = 0; (at = lg->find("\nE ", at)) != std::string::npos; ++at) ++elines;
        fprintf(stderr, "    %s, pool %lld tokens, S %zu + %zu fillers of %zu: %d of %zu requests differ from one process (F %s), F's "
                        "hit %.0f tokens; leader sent %lld write-back(s) / %lld entries, %lld restore(s) / %lld entries; follower ran "
                        "%lld / %lld, %lld / %lld; KV copy %s (%lld checks, %lld differ); exits %d / %d, E lines %zu\n",
                a.name, n, d.s.size(), d.fill.size(), d.fill.front().size(), differ, ref.size(), f_same ? "same" : "DIFFERS",
                got.f_hit, ls[0], ls[1], ls[2], ls[3], fs[0], fs[1], fs[2], fs[3], kv_equal ? "byte-equal" : "DIFFERS", checks, kdiff,
                lrc, frc, elines);
        if (a.skip) {
            ctl_differ = f_same ? 0 : 1;
            continue;
        }
        if (differ || lrc || frc || elines)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 20).c_str());
        CHECK_EQ(lrc, 0);
        CHECK_EQ(frc, 0);
        CHECK_EQ(differ, 0);
        CHECK_EQ(elines, (size_t)0);
        CHECK(llog.find("RADIANCE_KV_TIER_PAIR=1 -- the prefix cache's host KV tier stays on") != std::string::npos);
        CHECK(flog.find("this follower's host KV tier runs the leader's copies") != std::string::npos);
        long long timed = -1;   /* the follower's fence bound line: its write-back copies timed */
        double fence_ms = -1;
        if (const size_t at = flog.rfind("write-back copies timed "); at != std::string::npos)
            (void)std::sscanf(flog.c_str() + at, "write-back copies timed %lld, %lf ms", &timed, &fence_ms);
        fprintf(stderr, "      the follower's write-back copies timed %lld, %.1f ms summed (the fence's bound)\n", timed, fence_ms);
        CHECK(timed > 0);
        CHECK(ls[0] > 0);
        CHECK(ls[2] > 0);
        CHECK(ls == fs);
        CHECK(got.f_hit >= (double)d.s.size() / 2);
        if (a.kvcopy) {
            CHECK(kv_equal);
            CHECK(checks > 0);
            CHECK_EQ(kdiff, 0);
        }
        if (a.swa) {   /* the window snapshots the hits restored, mirrored on the follower */
            long long rs = -1, sa = -1, wb = -1;
            if (const size_t at = flog.find("checkpoint restore(s) and "); at != std::string::npos)
                if (const size_t l0 = flog.rfind("follower: ", at); l0 != std::string::npos)
                    std::sscanf(flog.c_str() + l0, "follower: %lld checkpoint restore(s) and %lld save(s) mirrored from the leader's steps, "
                                                   "%lld window", &rs, &sa, &wb);
            fprintf(stderr, "      window 24: the follower mirrored %lld snapshot restore(s), %lld save(s)\n", rs, sa);
            CHECK(rs > 0);
            swa_ck = std::max(swa_ck, rs);
        }
        restores_all += ls[2] > 0 ? ls[2] : 0;
    }
    fprintf(stderr, "    P85: %lld restore chain(s) over the arms; the control's F %s\n", restores_all,
            ctl_differ > 0 ? "DIFFERS (the test sees a follower that drops the restores)" : "is the same (a weak bed)");
    CHECK(restores_all > 0);
    CHECK_EQ(ctl_differ, 1);
}

/* tp8 loop D97 (DECODE round 92): lever HKT (P85, the host KV tier on the pair) BENEATH the DS AgentX lanes' set D96 ran -- LSO
 * (1572866: pieces only, two rings), LBG 2 + LBA 256 (130), RBG 1, SNH 1, WSL 770, the room gate 13, FWS, pc_keep 17 + the miss
 * accounting -- with the KV copy + its check every trunk step: P85's load (S answered and written back to the host tier, fillers that
 * push it out of a small pool, S's follow-up F restored from the tier, then three at once) with a DECODER running beside the fillers
 * and F, and 128-token chunks, so the fillers' chunks go as LBG's pieces (LSO's segments) and F's restore chain arrives while pieces
 * are in segments on both nodes. W(2,4) of the six-layer llama (the leader's head [0, 2) with LEAD_SEG=1's boundary 1), 4 lanes BG 2,
 * segments paced 15 ms; the pool bisected (RADIANCE_HOST_VRAM_MIB) to the smallest >= 1,800 tokens of this form. Claims: every request
 * = one process's tokens (default pool, no tier), both nodes exit 0 with no E line, the follower ran every tier frame the leader
 * sent (stop lines equal, write-backs and restores > 0), F hit its prefix, the KV copy 0 differ. */
TEST(d97_hkt_beneath_the_agentx_lanes_set_serves_one_process_tokens) {
    REQUIRE(world6().ok);
    const std::vector<std::string> tier_args = p85_tier_args();
    REQUIRE(!tier_args.empty());
    const std::vector<std::string> base = cat(kSplitEnv, {
        "RADIANCE_KV_TIER_PAIR=1", "RADIANCE_TEST_HOST_DEVICE_ROWS=radtest_rows", "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1",
        "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1",
        "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_LEAD_SEG=1", "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15",
        "RADIANCE_PP_LEAD_SEG_FORM=1572866", "RADIANCE_PP_LEAD_SEG_RINGS=2", "RADIANCE_PP_LONG_BG=130", "RADIANCE_PP_BG_RESTORE=1",
        "RADIANCE_PP_SNAP_HEAD=1", "RADIANCE_PP_WAIT_STEAL=770", "RADIANCE_SCHED_ADMIT_GATE=13", "RADIANCE_PC_WALK_SKIP=1",
        "RADIANCE_PC_KEEP=17", "RADIANCE_PC_MISS=1" });
    const std::vector<std::string> ex = cat({ "--max-num-seqs", "8", "--pp-lanes", "4", "--max-num-batched-tokens", "128" }, tier_args);
    constexpr long long kLo = 1800, kHi = 4000;
    int mib = 0;
    {
        auto pool_at = [&](int m) -> long long {
            Serving pr;
            pr.model = world6().llama_rad;
            if (!pr.start("2,4", ex, cat(base, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(m) }))) {
                kill(pr.lead.child.pid, SIGTERM);
                pr.lead.finish(30);
                pr.fol.finish(30);
                return -1;
            }
            const long long p = pool_in(pr.lead.output());
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            pr.fol.finish(30);
            return p;
        };
        int lo = 48, hi = 768;
        const long long plo = pool_at(lo), phi0 = pool_at(hi);
        if (!(plo < kLo && phi0 >= kLo))
            fprintf(stderr, "    D97: pools %lld / %lld tokens at %d / %d MiB do not bracket %lld\n", plo, phi0, lo, hi, kLo);
        REQUIRE(plo < kLo && phi0 >= kLo);
        long long phi = phi0;
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            const long long p = pool_at(m);
            if (p >= kLo) { hi = m; phi = p; } else lo = m;
        }
        fprintf(stderr, "    D97: the small pool %lld tokens at %d MiB (W(2,4) six-layer llama, 4 lanes BG 2, KV copy, tier on)\n", phi, hi);
        REQUIRE(phi < kHi);
        mib = hi;
    }
    /* P85's run with a decoder D beside the fillers and F: [S, fillers..., F, G, filler 0, T, D] */
    auto run = [](int port, const P85Set& d, double* f_hit) {
        std::vector<std::vector<int32_t>> tok;
        tok.push_back(complete(port, d.s, 8));
        std::this_thread::sleep_for(std::chrono::milliseconds(200));   /* the tier's tick copies S out (idle) */
        const double dec0 = metric(get(port, "/metrics"), "radiance:decode_tokens_total");
        auto dd = std::async(std::launch::async, [port] { return complete(port, prompt_ids(9701, 40), 400); });
        for (int k = 0; k < 200 && metric(get(port, "/metrics"), "radiance:decode_tokens_total") < dec0 + 8; ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        for (const auto& p : d.fill) tok.push_back(complete(port, p, 4));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const double m0 = metric(get(port, "/metrics"), "radiance:attn_cached_tokens_total");
        tok.push_back(complete(port, d.f, 12));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        *f_hit = metric(get(port, "/metrics"), "radiance:attn_cached_tokens_total") - m0;
        std::vector<std::future<std::vector<int32_t>>> f;
        for (const std::vector<int32_t>* p : { &d.g, &d.fill.front(), &d.t })
            f.push_back(std::async(std::launch::async, [port, p] { return complete(port, *p, 10); }));
        for (auto& x : f) tok.push_back(x.get());
        tok.push_back(dd.get());
        return tok;
    };
    Serving pp;
    pp.model = world6().llama_rad;
    REQUIRE(pp.start("2,4", ex, cat(base, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib) })));
    const long long n = pool_in(pp.lead.output());
    REQUIRE(n > 0);
    const P85Set d = p85_set(n);
    double f_hit = -1;
    const std::vector<std::vector<int32_t>> got = run(pp.port, d, &f_hit);
    kill(pp.lead.child.pid, SIGTERM);
    const int lrc = pp.lead.finish(60), frc = pp.fol.finish(30);
    const std::string llog = pp.lead.output(), flog = pp.fol.output();
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        one.model = world6().llama_rad;
        REQUIRE(one.start("", { "--max-num-seqs", "8", "--max-num-batched-tokens", "128" }));
        double fh = -1;
        ref = run(one.port, d, &fh);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    REQUIRE_EQ(ref.size(), got.size());
    int differ = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(!ref[i].empty());
        if (ref[i] != got[i]) ++differ;
    }
    const std::array<long long, 4> ls = p85_line(llog, "host KV tier (lever HKT, tp8 loop P85): ");
    const std::array<long long, 4> fs = p85_line(flog, "host KV tier (lever HKT, tp8 loop P85): ");
    long long checks = -1, kdiff = -1;
    if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
        if (const size_t b = flog.rfind("(", at); b != std::string::npos)
            (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
    const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
    size_t elines = 0;
    for (const std::string* lg : { &llog, &flog })
        for (size_t at = 0; (at = lg->find("\nE ", at)) != std::string::npos; ++at) ++elines;
    long long pieces = 0;
    for (size_t at = llog.find("lever LBG (fn4 pp_long_bg, tp8 loop P59b): "); at != std::string::npos;
         at = llog.find("lever LBG (fn4 pp_long_bg, tp8 loop P59b): ", at + 1)) {
        int k = 0;
        if (std::sscanf(llog.c_str() + at, "lever LBG (fn4 pp_long_bg, tp8 loop P59b): %d piece(s)", &k) == 1) pieces += k;
    }
    long long lso = -1, fl = -1;
    {
        const std::string lkey = "two-node pipeline: lever LSO (pp_lead_seg + 524288, tp8 loop D95)";
        long long nh = -1, fsegs = -1;
        if (const size_t at = llog.rfind(lkey); at != std::string::npos)
            if (const size_t b = llog.find(": ", at + lkey.size()); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, ": %lld steps carrying a piece of a longer prompt ran their leader parts in segments in "
                                                    "position order (%lld of them their head), %lld heads first issued another step's "
                                                    "remaining head segments of one of their requests (%lld segments)", &lso, &nh, &fl, &fsegs);
    }
    fprintf(stderr, "    D97 W(2,4) 4 lanes BG 2 + the AgentX lanes set + HKT, pool %lld tokens, S %zu + %zu fillers of %zu + a decoder: %d of %zu "
                    "requests differ from one process (F %s), F's hit %.0f tokens; leader sent %lld write-back(s) / %lld entries, %lld "
                    "restore(s) / %lld entries; follower ran %lld / %lld, %lld / %lld; KV copy %s (%lld checks, %lld differ); LBG pieces %lld, "
                    "LSO piece steps in segments %lld, flushes %lld; exits %d / %d, E lines %zu\n",
            n, d.s.size(), d.fill.size(), d.fill.front().size(), differ, ref.size(),
            ref[1 + d.fill.size()] == got[1 + d.fill.size()] ? "same" : "DIFFERS", f_hit, ls[0], ls[1], ls[2], ls[3], fs[0], fs[1], fs[2],
            fs[3], kv_equal ? "byte-equal" : "DIFFERS", checks, kdiff, pieces, lso, fl, lrc, frc, elines);
    if (differ || lrc || frc || elines || kdiff)
        fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 20).c_str());
    CHECK_EQ(lrc, 0);
    CHECK_EQ(frc, 0);
    CHECK_EQ(differ, 0);
    CHECK_EQ(elines, (size_t)0);
    CHECK(ls[0] > 0);
    CHECK(ls[2] > 0);
    CHECK(ls == fs);
    CHECK(f_hit >= (double)d.s.size() / 2);
    CHECK(kv_equal);
    CHECK(checks > 0);
    CHECK_EQ(kdiff, 0LL);
    CHECK(llog.find("pp_lead_seg + 524288 = lever LSO (tp8 loop D95): ON at start") != std::string::npos);
    CHECK(llog.find("(tp8 loop P86, LBA): LBG's walk runs before the admission walk") != std::string::npos);
}

/* tp8 loop P87 (lever SRB on the pair, fn4 sched_bi_srpt = core switch 125, RADIANCE_SCHED_BI_SRPT its start value): P86's state-cut bed
 * (SWA window 24, snapshots restored on both nodes, a 700-token long head with follow-up turns and newcomers right behind it) under
 * sched_bi_chunk 3 (the served form's chunking, RADIANCE_SCHED_BI_CHUNK=3) -- the control (SRB 0) and SRB 1 at 4 lanes BG 2 W(1,3) with
 * LBG 2 + RBG 1, SRB with a 50-ms age bound beside LBA 256 + RBG 2 + SNH 1 + WSH 258 at W(1,3), SRB 1 beside LBA at W(0,2) and at 3 lanes
 * BG 1 W(0,2), and one process with its prefix cache at SRB 1: 0 of 13 requests differ from one process (cache off), the KV copy
 * byte-equal, the follower mirrors the restores; the run-end 'lever SRB' line counts the rule's choices (some not today's choice over
 * the SRB arms), none at 0. Only WHEN a chunk runs moves (rule A). */
TEST(p87_srb_short_rests_ahead_of_a_long_head_serve_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<std::string> swa = { "RADIANCE_LLAMA_TEST_SWA=24" };
    const std::vector<int32_t> head = prompt_ids(86, 300), longp = prompt_ids(860, 700);
    auto plus = [&](int seed, int n) {
        std::vector<int32_t> v = head;
        for (int32_t x : prompt_ids(seed, n)) v.push_back(x);
        return v;
    };
    const std::vector<int32_t> f1 = plus(861, 56), f2 = plus(862, 100), f3 = plus(863, 52);
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(13);
        out[0] = complete(port, head, 8);   /* primes the head's snapshots */
        std::vector<std::future<void>> cl;
        cl.push_back(std::async(std::launch::async, [&] { out[1] = complete(port, prompt_ids(864, 90), 64); }));
        cl.push_back(std::async(std::launch::async, [&] { out[2] = complete(port, prompt_ids(865, 70), 64); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        cl.push_back(std::async(std::launch::async, [&] { out[12] = complete(port, longp, 8); }));   /* the long head */
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        cl.push_back(std::async(std::launch::async, [&] { out[7] = complete(port, f3, 12); }));
        cl.push_back(std::async(std::launch::async, [&] { out[3] = complete(port, f1, 12); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        for (int k = 0; k < 4; ++k)
            cl.push_back(std::async(std::launch::async, [&, k] { out[(size_t)(8 + k)] = complete(port, prompt_ids(866 + k, 48 + 2 * k), 8); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        cl.push_back(std::async(std::launch::async, [&] { out[4] = complete(port, prompt_ids(870, 50), 10); }));
        cl.push_back(std::async(std::launch::async, [&] { out[5] = complete(port, f2, 12); }));
        cl.push_back(std::async(std::launch::async, [&] { out[6] = complete(port, prompt_ids(871, 56), 10); }));
        for (auto& f : cl) f.get();
        return out;
    };
    const std::vector<std::string> ext = { "--max-num-seqs", "12", "--max-num-batched-tokens", "64", "--max-model-len", "1024",
                                           "--checkpoint-interval", "64" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", cat(ext, { "--no-prefix-cache" }), swa));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    struct Arm { const char* name; int lanes; const char* cut; int bg; int srb; std::vector<std::string> env; };
    long long ahead_all = 0, chose_all = 0;
    for (const Arm& a : { Arm{ "BI 3 + LBG 2 + RBG 1, SRB 0", 4, "1,3", 2, 0, { "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=2" } },
                          Arm{ "BI 3 + LBG 2 + RBG 1, SRB 1", 4, "1,3", 2, 1, { "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=2" } },
                          Arm{ "BI 3 + LBG 2 + LBA 256 + RBG 2 + SNH 1 + WSH 258, SRB 50 ms", 4, "1,3", 2, 50,
                               { "RADIANCE_PP_BG_RESTORE=2", "RADIANCE_PP_LONG_BG=130", "RADIANCE_PP_SNAP_HEAD=1", "RADIANCE_PP_WAIT_STEAL=258" } },
                          Arm{ "BI 3 + LBG 2 + LBA 256 + RBG 1, SRB 1", 4, "0,2", 2, 1, { "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=130" } },
                          Arm{ "BI 3 + LBG 1 + LBA 256 + RBG 1, SRB 1", 3, "0,2", 1, 1, { "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=129" } },
                          Arm{ "one process, its prefix cache, BI 3, SRB 1", 0, "", 0, 1, {} } }) {
        const bool pair = a.lanes > 0;
        std::vector<std::string> env = { "RADIANCE_LLAMA_TEST_SWA=24", "RADIANCE_SCHED_BI_CHUNK=3",
                                         "RADIANCE_SCHED_BI_SRPT=" + std::to_string(a.srb) };
        if (pair)
            env = cat(env, { "RADIANCE_PP_SPLIT_MIN=16", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_READY_FIRST=1",
                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_BG_LANE=" + std::to_string(a.bg) });
        Serving sv;
        REQUIRE(sv.start(a.cut, pair ? cat(ext, { "--pp-lanes", std::to_string(a.lanes) }) : ext, cat(env, a.env)));
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        if (pair) CHECK_EQ(sv.fol.finish(30), 0);
        const std::string llog = sv.lead.output(), flog = pair ? sv.fol.output() : std::string();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(!got[i].empty());
            if (ref[i] != got[i]) ++differ;
        }
        long long rs = -1, sa = -1;
        if (const size_t at = flog.find("checkpoint restore(s) and "); at != std::string::npos)
            if (const size_t ls = flog.rfind("follower: ", at); ls != std::string::npos)
                std::sscanf(flog.c_str() + ls, "follower: %lld checkpoint restore(s) and %lld save(s) mirrored", &rs, &sa);
        long long chose = -1, ahead = -1, adm_ahead = -1, aged = -1;
        int v = -1;
        if (const size_t q = llog.rfind("two-node pipeline: lever SRB (fn4 sched_bi_srpt "); q != std::string::npos) {
            (void)std::sscanf(llog.c_str() + q, "two-node pipeline: lever SRB (fn4 sched_bi_srpt %d now", &v);
            const size_t b = llog.find("): ", q);
            if (b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "): %lld decode-lane plans chose, %lld of them not today's choice (%lld waiting prompts "
                                                    "admitted ahead of a running prefill), %lld by the age bound", &chose, &ahead, &adm_ahead, &aged);
        }
        /* one process: the scheduler's own line every 2,000 choices is all it prints; its counts are read from the prompts' order here */
        const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
        fprintf(stderr, "    P87 %s%s%s, %d lanes BG %d, window 24, %s: %d of %zu requests differ from one process (cache off); KV copy %s; the "
                        "follower mirrored %lld restore(s), %lld save(s); SRB line: v %d, %lld plans chose, %lld not today's (%lld ahead of a "
                        "running prefill), %lld by the age bound\n", pair ? "W(" : "", a.cut, pair ? ")" : "one process", a.lanes, a.bg, a.name,
                differ, ref.size(), kv_equal ? "byte-equal" : "DIFFERS", rs, sa, v, chose, ahead, adm_ahead, aged);
        if (differ || !kv_equal) fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 20).c_str());
        CHECK_EQ(differ, 0);
        CHECK(kv_equal);
        if (pair) {
            CHECK(rs > 0);
            if (a.srb > 0) {
                CHECK_EQ(v, a.srb);
                CHECK(chose >= 0);
                if (chose > 0) chose_all += chose;
                if (ahead > 0) ahead_all += ahead;
            } else {
                CHECK(llog.find("lever SRB") == std::string::npos);   /* off: no line names it */
                CHECK(llog.find("tp8 loop P87") == std::string::npos);
            }
        }
    }
    fprintf(stderr, "    P87 SRB over the four pair arms: %lld plans chose, %lld not today's choice\n", chose_all, ahead_all);
    CHECK(chose_all > 0);
    CHECK(ahead_all > 0);
}

/* tp8 loop P87 (lever SRB on the pair, fn4 sched_bi_srpt, PREFILL round 87): DECODE's D97 bed -- lever HKT (the host KV tier on the pair)
 * beneath the DS AgentX lanes' set (LSO 1572866, LBG 2 + LBA 256, RBG 1, SNH 1, WSL 770, the room gate 13, FWS, pc_keep 17 + the miss
 * accounting) with the KV copy + its check every trunk step -- under sched_bi_chunk 3 with lever SRB at its age-bound form 20000 (the A/B's
 * arm): S written back to the host tier, fillers past a small pool with a decoder beside them, S's follow-up F restored from the tier
 * (its probe counts the chain the tier holds), then three at once. Claims as D97's: every request = one process's tokens (default
 * pool, no tier), both nodes exit 0 with no E line, the follower ran every tier frame the leader sent, F hit its prefix, KV copy 0
 * differ; and the SRB run line names 20000. */
TEST(p87b_srb_with_hkt_beneath_the_agentx_lanes_set_serves_one_process_tokens) {
    REQUIRE(world6().ok);
    const std::vector<std::string> tier_args = p85_tier_args();
    REQUIRE(!tier_args.empty());
    const std::vector<std::string> base = cat(kSplitEnv, {
        "RADIANCE_KV_TIER_PAIR=1", "RADIANCE_TEST_HOST_DEVICE_ROWS=radtest_rows", "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1",
        "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2", "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1",
        "RADIANCE_PP_SEG_ROWS=16", "RADIANCE_PP_SEG_TEST_WAIT_MS=15", "RADIANCE_PP_LEAD_SEG=1", "RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS=15",
        "RADIANCE_PP_LEAD_SEG_FORM=1572866", "RADIANCE_PP_LEAD_SEG_RINGS=2", "RADIANCE_PP_LONG_BG=130", "RADIANCE_PP_BG_RESTORE=1",
        "RADIANCE_PP_SNAP_HEAD=1", "RADIANCE_PP_WAIT_STEAL=770", "RADIANCE_SCHED_ADMIT_GATE=13", "RADIANCE_PC_WALK_SKIP=1",
        "RADIANCE_PC_KEEP=17", "RADIANCE_PC_MISS=1", "RADIANCE_SCHED_BI_CHUNK=3", "RADIANCE_SCHED_BI_SRPT=20000" });
    const std::vector<std::string> ex = cat({ "--max-num-seqs", "8", "--pp-lanes", "4", "--max-num-batched-tokens", "128" }, tier_args);
    constexpr long long kLo = 1800, kHi = 4000;
    int mib = 0;
    {
        auto pool_at = [&](int m) -> long long {
            Serving pr;
            pr.model = world6().llama_rad;
            if (!pr.start("2,4", ex, cat(base, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(m) }))) {
                kill(pr.lead.child.pid, SIGTERM);
                pr.lead.finish(30);
                pr.fol.finish(30);
                return -1;
            }
            const long long p = pool_in(pr.lead.output());
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            pr.fol.finish(30);
            return p;
        };
        int lo = 48, hi = 768;
        const long long plo = pool_at(lo), phi0 = pool_at(hi);
        if (!(plo < kLo && phi0 >= kLo))
            fprintf(stderr, "    P87b: pools %lld / %lld tokens at %d / %d MiB do not bracket %lld\n", plo, phi0, lo, hi, kLo);
        REQUIRE(plo < kLo && phi0 >= kLo);
        long long phi = phi0;
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            const long long p = pool_at(m);
            if (p >= kLo) { hi = m; phi = p; } else lo = m;
        }
        fprintf(stderr, "    P87b: the small pool %lld tokens at %d MiB (W(2,4) six-layer llama, 4 lanes BG 2, KV copy, tier on)\n", phi, hi);
        REQUIRE(phi < kHi);
        mib = hi;
    }
    /* P85's run with a decoder D beside the fillers and F: [S, fillers..., F, G, filler 0, T, D] */
    auto run = [](int port, const P85Set& d, double* f_hit) {
        std::vector<std::vector<int32_t>> tok;
        tok.push_back(complete(port, d.s, 8));
        std::this_thread::sleep_for(std::chrono::milliseconds(200));   /* the tier's tick copies S out (idle) */
        const double dec0 = metric(get(port, "/metrics"), "radiance:decode_tokens_total");
        auto dd = std::async(std::launch::async, [port] { return complete(port, prompt_ids(9701, 40), 400); });
        for (int k = 0; k < 200 && metric(get(port, "/metrics"), "radiance:decode_tokens_total") < dec0 + 8; ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        for (const auto& p : d.fill) tok.push_back(complete(port, p, 4));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const double m0 = metric(get(port, "/metrics"), "radiance:attn_cached_tokens_total");
        tok.push_back(complete(port, d.f, 12));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        *f_hit = metric(get(port, "/metrics"), "radiance:attn_cached_tokens_total") - m0;
        std::vector<std::future<std::vector<int32_t>>> f;
        for (const std::vector<int32_t>* p : { &d.g, &d.fill.front(), &d.t })
            f.push_back(std::async(std::launch::async, [port, p] { return complete(port, *p, 10); }));
        for (auto& x : f) tok.push_back(x.get());
        tok.push_back(dd.get());
        return tok;
    };
    Serving pp;
    pp.model = world6().llama_rad;
    REQUIRE(pp.start("2,4", ex, cat(base, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib) })));
    const long long n = pool_in(pp.lead.output());
    REQUIRE(n > 0);
    const P85Set d = p85_set(n);
    double f_hit = -1;
    const std::vector<std::vector<int32_t>> got = run(pp.port, d, &f_hit);
    kill(pp.lead.child.pid, SIGTERM);
    const int lrc = pp.lead.finish(60), frc = pp.fol.finish(30);
    const std::string llog = pp.lead.output(), flog = pp.fol.output();
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        one.model = world6().llama_rad;
        REQUIRE(one.start("", { "--max-num-seqs", "8", "--max-num-batched-tokens", "128" }));
        double fh = -1;
        ref = run(one.port, d, &fh);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    REQUIRE_EQ(ref.size(), got.size());
    int differ = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(!ref[i].empty());
        if (ref[i] != got[i]) ++differ;
    }
    const std::array<long long, 4> ls = p85_line(llog, "host KV tier (lever HKT, tp8 loop P85): ");
    const std::array<long long, 4> fs = p85_line(flog, "host KV tier (lever HKT, tp8 loop P85): ");
    long long checks = -1, kdiff = -1;
    if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
        if (const size_t b = flog.rfind("(", at); b != std::string::npos)
            (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
    const bool kv_equal = flog.find("NOT the owner's bytes") == std::string::npos;
    size_t elines = 0;
    for (const std::string* lg : { &llog, &flog })
        for (size_t at = 0; (at = lg->find("\nE ", at)) != std::string::npos; ++at) ++elines;
    long long pieces = 0;
    for (size_t at = llog.find("lever LBG (fn4 pp_long_bg, tp8 loop P59b): "); at != std::string::npos;
         at = llog.find("lever LBG (fn4 pp_long_bg, tp8 loop P59b): ", at + 1)) {
        int k = 0;
        if (std::sscanf(llog.c_str() + at, "lever LBG (fn4 pp_long_bg, tp8 loop P59b): %d piece(s)", &k) == 1) pieces += k;
    }
    long long lso = -1, fl = -1;
    {
        const std::string lkey = "two-node pipeline: lever LSO (pp_lead_seg + 524288, tp8 loop D95)";
        long long nh = -1, fsegs = -1;
        if (const size_t at = llog.rfind(lkey); at != std::string::npos)
            if (const size_t b = llog.find(": ", at + lkey.size()); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, ": %lld steps carrying a piece of a longer prompt ran their leader parts in segments in "
                                                    "position order (%lld of them their head), %lld heads first issued another step's "
                                                    "remaining head segments of one of their requests (%lld segments)", &lso, &nh, &fl, &fsegs);
    }
    fprintf(stderr, "    P87b W(2,4) 4 lanes BG 2 + the AgentX lanes set + HKT, pool %lld tokens, S %zu + %zu fillers of %zu + a decoder: %d of %zu "
                    "requests differ from one process (F %s), F's hit %.0f tokens; leader sent %lld write-back(s) / %lld entries, %lld "
                    "restore(s) / %lld entries; follower ran %lld / %lld, %lld / %lld; KV copy %s (%lld checks, %lld differ); LBG pieces %lld, "
                    "LSO piece steps in segments %lld, flushes %lld; exits %d / %d, E lines %zu\n",
            n, d.s.size(), d.fill.size(), d.fill.front().size(), differ, ref.size(),
            ref[1 + d.fill.size()] == got[1 + d.fill.size()] ? "same" : "DIFFERS", f_hit, ls[0], ls[1], ls[2], ls[3], fs[0], fs[1], fs[2],
            fs[3], kv_equal ? "byte-equal" : "DIFFERS", checks, kdiff, pieces, lso, fl, lrc, frc, elines);
    if (differ || lrc || frc || elines || kdiff)
        fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 40).c_str(), tail(flog, 20).c_str());
    CHECK_EQ(lrc, 0);
    CHECK_EQ(frc, 0);
    CHECK_EQ(differ, 0);
    CHECK_EQ(elines, (size_t)0);
    CHECK(ls[0] > 0);
    CHECK(ls[2] > 0);
    CHECK(ls == fs);
    CHECK(f_hit >= (double)d.s.size() / 2);
    CHECK(kv_equal);
    CHECK(checks > 0);
    CHECK_EQ(kdiff, 0LL);
    CHECK(llog.find("pp_lead_seg + 524288 = lever LSO (tp8 loop D95): ON at start") != std::string::npos);
    CHECK(llog.find("(tp8 loop P86, LBA): LBG's walk runs before the admission walk") != std::string::npos);
    long long chose = -1, ahead = -1;
    int v = -1;
    if (const size_t q = llog.rfind("two-node pipeline: lever SRB (fn4 sched_bi_srpt "); q != std::string::npos) {
        (void)std::sscanf(llog.c_str() + q, "two-node pipeline: lever SRB (fn4 sched_bi_srpt %d now", &v);
        if (const size_t b = llog.find("): ", q); b != std::string::npos)
            (void)std::sscanf(llog.c_str() + b, "): %lld decode-lane plans chose, %lld of them not today's choice", &chose, &ahead);
    }
    fprintf(stderr, "    P87b SRB line: v %d, %lld plans chose, %lld not today's choice\n", v, chose, ahead);
    CHECK_EQ(v, 20000);
    CHECK(chose >= 0);
}

/* tp8 loop D98 (RADIANCE_PREFIX_EXACT: bit 4 observe, bit 1 lever EGN; the Qwen line's gap (a) on this cache): P82's load (three
 * clients, three turns each: each turn = its last prompt + that reply + 90 new ids) on the host family WITH state at a cut (the
 * llama under RADIANCE_LLAMA_TEST_SWA=24, --checkpoint-interval 64: a hit resumes from a window snapshot) in a SMALL pool (the device
 * size bisected so the pair's pool at W(1,3), 3 lanes is just >= 1,400 tokens), so entries a snapshot rests on are erased while the
 * snapshot stays in the store and the next turns index those tokens again. Arms: 1 lane W(1,3) bit 1; 2 lanes W(0,2) bit 4; 3 lanes
 * W(1,3) wrap + the KV copy and its check, bit 1; BEST's shape 4 lanes BG 2 W(2,4) + the KV copy, bits 1 and 4. Every turn = one
 * process's tokens (the default pool, no env; the host backend's rows are one byte pattern whatever the step shape, so a refused
 * snapshot only moves where a turn resumes); both nodes exit 0, no E line, KV-copy 0 differ; the start line names the bits; the lanes'
 * run line 'prefix cache exactness (tp8 loop D98 ...' says the pool was cut under snapshots (erase / republish stamps > 0) and the
 * publishes sealed their snapshots (seals > 0); the stale / refused / retired counts are printed (the load decides whether a lookup
 * meets a re-indexed entry under a sealed snapshot; mem_test d98_egn_... holds the mechanism). */
TEST(d98_egn_under_eviction_keeps_one_process_tokens) {
    REQUIRE(world().ok);
    auto load = [&](int port) {
        std::vector<std::vector<int32_t>> out(9);
        std::vector<std::future<void>> cl;
        for (int c = 0; c < 3; ++c)
            cl.push_back(std::async(std::launch::async, [&, c] {
                std::vector<int32_t> p = prompt_ids(9800 + c, 300 + 40 * c);
                for (int k = 0; k < 3; ++k) {
                    std::vector<int32_t>& o = out[(size_t)(3 * c + k)];
                    o = complete(port, p, 10 + 2 * c);
                    p.insert(p.end(), o.begin(), o.end());
                    const std::vector<int32_t> more = prompt_ids(9900 + 10 * c + k, 90);
                    p.insert(p.end(), more.begin(), more.end());
                }
            }));
        for (auto& f : cl) f.get();
        return out;
    };
    const std::vector<std::string> swa = { "RADIANCE_LLAMA_TEST_SWA=24" };
    const std::vector<std::string> ck = { "--checkpoint-interval", "64" };
    std::vector<std::vector<int32_t>> ref;
    {
        Serving one;
        REQUIRE(one.start("", cat({ "--max-num-seqs", "6" }, ck), swa));
        ref = load(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    constexpr long long kLo = 1400, kHi = 3200;
    int mib = 0;
    {
        auto pool_at = [&](int m) -> long long {
            Serving pr;
            if (!pr.start("1,3", cat({ "--max-num-seqs", "6", "--pp-lanes", "3" }, ck),
                          cat(cat(kSplitEnv, swa), { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(m) }))) {
                if (m == 512) fprintf(stderr, "    D98: no start at %d MiB:\n%s\n%s\n", m, tail(pr.lead.output(), 12).c_str(), tail(pr.fol.output(), 8).c_str());
                kill(pr.lead.child.pid, SIGTERM);
                pr.lead.finish(30);
                pr.fol.finish(30);
                return -1;
            }
            const long long p = pool_in(pr.lead.output());
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            pr.fol.finish(30);
            return p;
        };
        int lo = 32, hi = 512;
        const long long plo = pool_at(lo), phi0 = pool_at(hi);
        if (!(plo < kLo && phi0 >= kLo)) fprintf(stderr, "    D98: pools %lld / %lld tokens at %d / %d MiB do not bracket %lld\n", plo, phi0, lo, hi, kLo);
        REQUIRE(plo < kLo && phi0 >= kLo);
        long long phi = phi0;
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            const long long p = pool_at(m);
            if (p >= kLo) { hi = m; phi = p; } else lo = m;
        }
        fprintf(stderr, "    D98: the small pool %lld tokens at %d MiB (W(1,3), 3 lanes)\n", phi, hi);
        REQUIRE(phi < kHi);
        mib = hi;
    }
    const std::vector<std::string> kBest = { "RADIANCE_PP_BG_LANE=2", "RADIANCE_PP_READY_FIRST=1", "RADIANCE_PP_FOL_ORDER=2",
                                             "RADIANCE_PP_SEG_AHEAD=0", "RADIANCE_PP_SEG_LAYERS=1", "RADIANCE_PP_SEG_ROWS=16",
                                             "RADIANCE_PP_BG_RESTORE=1", "RADIANCE_PP_LONG_BG=2" };
    struct Arm { const char* name; const char* cut; int lanes; int bits; bool kv, best; };
    long long stale_all = 0, refused_all = 0, retired_all = 0;
    for (const Arm a : { Arm{ "1 lane W(1,3)", "1,3", 1, 1, false, false },
                         Arm{ "2 lanes W(0,2)", "0,2", 2, 4, false, false },
                         Arm{ "3 lanes W(1,3) wrap", "1,3", 3, 1, false, false },
                         Arm{ "4 lanes BG 2 W(2,4)", "2,4", 4, 1, false, true },
                         Arm{ "4 lanes BG 2 W(2,4)", "2,4", 4, 4, false, true } }) {
        std::vector<std::string> env = cat(cat(kSplitEnv, swa), { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(mib),
                                                                  "RADIANCE_PREFIX_EXACT=" + std::to_string(a.bits) });
        if (a.kv) env = cat(env, { "RADIANCE_LLAMA_PP_KVCOPY=1", "RADIANCE_PP_KV_CHECK=1" });
        if (a.best) env = cat(env, kBest);
        Serving sv;
        REQUIRE(sv.start(a.cut, cat({ "--max-num-seqs", "6", "--pp-lanes", std::to_string(a.lanes) }, ck), env));
        const std::vector<std::vector<int32_t>> got = load(sv.port);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        kill(sv.lead.child.pid, SIGTERM);
        const int lrc = sv.lead.finish(60), frc = sv.fol.finish(30);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(ref.size(), got.size());
        int differ = 0, empty = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (got[i].empty()) ++empty;
            if (ref[i] != got[i]) ++differ;
        }
        long long checks = -1, kdiff = -1;
        if (const size_t at = flog.rfind(" checks, "); at != std::string::npos)
            if (const size_t b = flog.rfind("(", at); b != std::string::npos)
                (void)std::sscanf(flog.c_str() + b, "(%lld checks, %lld differ)", &checks, &kdiff);
        const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
        const long long pool = pool_in(llog);
        int bits = -1;
        long long stale = -1, lost = -1, refused = -1, retired = -1, reowned = -1, sealed = -1, f72p = -1, f72s = -1, stamps = -1;
        const char* key = "prefix cache exactness (tp8 loop D98, RADIANCE_PREFIX_EXACT=";
        const size_t at = llog.rfind(key);
        if (at != std::string::npos) {
            (void)std::sscanf(llog.c_str() + at + std::strlen(key), "%d", &bits);
            if (const size_t b = llog.find("): ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "): %lld lookups found their deepest snapshot over an entry indexed again since its "
                                                    "owner published (%lld tokens of resume a refusal costs; %lld refused); %lld stale "
                                                    "snapshots retired by a re-indexing publish, %lld re-owned by a re-save, %lld seals; "
                                                    "%lld publishes whose own %lld snapshots rest deeper than an entry the cache keeps "
                                                    "another publisher's copy of (Qwen F72's case: counted, not refused); %lld erase",
                                  &stale, &lost, &refused, &retired, &reowned, &sealed, &f72p, &f72s, &stamps);
        }
        const bool start_line = llog.find("prefix cache: RADIANCE_PREFIX_EXACT=" + std::to_string(a.bits) + " (tp8 loop D98)") != std::string::npos;
        fprintf(stderr, "    D98 %-30s bits %d: pool %lld tokens; %d of %zu turns differ (%d empty); run line bits %d: %lld stale lookups "
                        "(%lld tokens), %lld refused, %lld retired, %lld re-owned, %lld seals, F72 %lld / %lld, %lld erase / republish "
                        "stamps; KV-copy checks %lld, %lld differ; exits %d / %d, %zu E lines\n",
                a.name, a.bits, pool, differ, ref.size(), empty, bits, stale, lost, refused, retired, reowned, sealed, f72p, f72s, stamps,
                checks, kdiff, lrc, frc, elines);
        if (differ || elines || lrc || frc)
            fprintf(stderr, "    leader:\n%s\n    follower:\n%s\n", tail(llog, 30).c_str(), tail(flog, 20).c_str());
        CHECK_EQ(differ, 0);
        CHECK_EQ(empty, 0);
        CHECK_EQ(lrc, 0);
        CHECK_EQ(frc, 0);
        CHECK_EQ(elines, (size_t)0);
        if (a.kv) { CHECK(checks > 0); CHECK_EQ(kdiff, 0LL); }
        CHECK(start_line);
        if (a.lanes > 1) {     /* the lanes' note prints the run line; one lane has none */
            CHECK_EQ(bits, a.bits);
            CHECK(stamps > 0);     /* entries were erased under the load */
            CHECK(sealed > 0);     /* the publishes sealed their snapshots */
            if (a.bits == 4) { CHECK_EQ(refused, 0LL); CHECK_EQ(retired, 0LL); }
            else CHECK_EQ(refused, stale);
            stale_all += stale; refused_all += refused; retired_all += retired;
        }
    }
    fprintf(stderr, "    D98: over the arms %lld stale lookups, %lld refused, %lld retired\n", stale_all, refused_all, retired_all);

    /* gap (a) by construction through the server, with lever G's tail snapshots (RADIANCE_SCHED_TAIL_GRID=128 under
     * --checkpoint-interval 512: a prompt's tail snapshot at a multiple of 128 off the 512 grid, as BEST's 256 under 2,048): A = P
     * (1,000 ids) publishes with its snapshots at 512 (grid) and 768 (its tail; keep-all, 64 slots: they stay); three 600-id fillers
     * push A's entries out of the small pool; B = P + 100 ids computes P again (no hit) and publishes it -- its chunk-end snapshot at
     * 512 re-saves A's (re-owned), A's 768 (a point B does not save) stays A's, sealed, over B's entries now; C = P + 60 other ids
     * hits B's copy to 992 and resumes at the deepest snapshot on it. Observe: C's lookup counted stale (768 over B's bytes); EGN:
     * B's whole publish retired it, C resumes at 512; control (bits 0): no line. Tokens = one process in every arm. */
    auto seq = [&](int port) {
        std::vector<std::vector<int32_t>> out;
        const std::vector<int32_t> P = prompt_ids(9700, 1000);
        out.push_back(complete(port, P, 4));
        for (int k = 0; k < 3; ++k) out.push_back(complete(port, prompt_ids(9710 + k, 600), 4));
        std::vector<int32_t> B = P, C = P;
        const std::vector<int32_t> z = prompt_ids(9720, 100), w = prompt_ids(9730, 60);
        B.insert(B.end(), z.begin(), z.end());
        C.insert(C.end(), w.begin(), w.end());
        out.push_back(complete(port, B, 4));
        out.push_back(complete(port, C, 6));
        return out;
    };
    const std::vector<std::string> ck64 = { "--checkpoint-interval", "512", "--checkpoint-slots", "64", "--checkpoint-policy", "keep-all",
                                            "--max-model-len", "1536" };
    const std::vector<std::string> swag = cat(swa, { "RADIANCE_SCHED_TAIL_GRID=128" });
    std::vector<std::vector<int32_t>> sref;
    {
        Serving one;
        REQUIRE(one.start("", cat({ "--max-num-seqs", "6" }, ck64), swag));
        sref = seq(one.port);
        kill(one.lead.child.pid, SIGTERM);
        CHECK_EQ(one.lead.finish(60), 0);
    }
    for (const Arm a : { Arm{ "seq 2 lanes W(0,2)", "0,2", 2, 0, false, false }, Arm{ "seq 2 lanes W(0,2)", "0,2", 2, 4, false, false },
                         Arm{ "seq 2 lanes W(0,2)", "0,2", 2, 1, false, false }, Arm{ "seq 4 lanes BG 2 W(2,4)", "2,4", 4, 4, false, true },
                         Arm{ "seq 4 lanes BG 2 W(2,4)", "2,4", 4, 1, false, true } }) {
        std::vector<std::string> env = cat(kSplitEnv, swag);
        if (a.bits) env.push_back("RADIANCE_PREFIX_EXACT=" + std::to_string(a.bits));
        if (a.best) env = cat(env, kBest);
        const std::vector<std::string> sargs = cat({ "--max-num-seqs", "6", "--pp-lanes", std::to_string(a.lanes) }, ck64);
        /* this arm's own small pool: the smallest device size that starts with a pool >= 1,600 tokens (A + its reply and B fit,
         * A + the fillers do not) */
        auto spool = [&](int m) -> long long {
            Serving pr;
            const bool ok = pr.start(a.cut, sargs, cat(env, { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(m) }));
            const long long p = ok ? pool_in(pr.lead.output()) : -1;
            kill(pr.lead.child.pid, SIGTERM);
            pr.lead.finish(60);
            pr.fol.finish(30);
            return p;
        };
        int slo = 32, shi = 512;
        REQUIRE(spool(slo) < 1600 && spool(shi) >= 1600);
        while (shi - slo > 1) {
            const int m = (slo + shi) / 2;
            if (spool(m) >= 1600) shi = m; else slo = m;
        }
        env.push_back("RADIANCE_HOST_VRAM_MIB=" + std::to_string(shi));
        Serving sv;
        REQUIRE(sv.start(a.cut, sargs, env));
        const std::vector<std::vector<int32_t>> got = seq(sv.port);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        kill(sv.lead.child.pid, SIGTERM);
        const int lrc = sv.lead.finish(60), frc = sv.fol.finish(30);
        const std::string llog = sv.lead.output(), flog = sv.fol.output();
        REQUIRE_EQ(sref.size(), got.size());
        int differ = 0;
        std::string sizes;
        for (size_t i = 0; i < sref.size(); ++i) {
            if (sref[i] != got[i] || got[i].empty()) ++differ;
            sizes += " " + std::to_string(got[i].size()) + "/" + std::to_string(sref[i].size()) + (sref[i] != got[i] ? "!" : "");
        }
        if (differ) fprintf(stderr, "    D98 seq: tokens a request (got / one process):%s\n", sizes.c_str());
        const size_t elines = count_of(llog, "\nE ") + count_of(flog, "\nE ");
        long long stale = -1, lost = -1, refused = -1, retired = -1, reowned = -1, sealed = -1;
        const char* key = "prefix cache exactness (tp8 loop D98, RADIANCE_PREFIX_EXACT=";
        const size_t at = llog.rfind(key);
        if (at != std::string::npos)
            if (const size_t b = llog.find("): ", at); b != std::string::npos)
                (void)std::sscanf(llog.c_str() + b, "): %lld lookups found their deepest snapshot over an entry indexed again since its "
                                                    "owner published (%lld tokens of resume a refusal costs; %lld refused); %lld stale "
                                                    "snapshots retired by a re-indexing publish, %lld re-owned by a re-save, %lld seals",
                                  &stale, &lost, &refused, &retired, &reowned, &sealed);
        const size_t handed = count_of(llog, "handed out (observe) (tp8 loop D98"), ret_lines = count_of(llog, "retired (tp8 loop D98 EGN");
        fprintf(stderr, "    D98 %-26s bits %d: pool %lld tokens; %d of %zu requests differ; run line: %lld stale lookups (%lld tokens), %lld "
                        "refused, %lld retired, %lld re-owned, %lld seals; %zu 'handed out (observe)' / %zu 'retired' lines; exits %d / %d, "
                        "%zu E lines\n", a.name, a.bits, pool_in(llog), differ, sref.size(), stale, lost, refused, retired, reowned, sealed,
                handed, ret_lines, lrc, frc, elines);
        if (differ || elines || lrc || frc || (a.bits == 4 && stale <= 0) || (a.bits == 1 && retired <= 0)) {
            std::string d98;
            for (size_t p0 = 0; p0 < llog.size();) {
                size_t e = llog.find('\n', p0);
                if (e == std::string::npos) e = llog.size();
                const std::string ln = llog.substr(p0, e - p0);
                if (ln.find("prefix cache") != std::string::npos || ln.find("snapshot") != std::string::npos) d98 += ln.substr(0, 300) + "\n";
                p0 = e + 1;
            }
            fprintf(stderr, "    leader prefix / snapshot lines:\n%s\n", d98.c_str());
        }
        CHECK_EQ(differ, 0);
        CHECK_EQ(lrc, 0);
        CHECK_EQ(frc, 0);
        CHECK_EQ(elines, (size_t)0);
        if (a.bits == 0) { CHECK_EQ(at, std::string::npos); continue; }   /* the control: today's log */
        CHECK(sealed > 0);   /* re-owned: B's chunk-end snapshots re-save A's where B computes them (the pool decides how far B hits) */
        if (a.bits == 4) { CHECK(stale > 0); CHECK(handed > 0); CHECK_EQ(retired, 0LL); }
        else { CHECK(retired > 0); CHECK(ret_lines > 0); CHECK_EQ(refused, stale); }
    }
}

/* tp8 loop D99 (the tape line beside the node-idle lines; RADIANCE_TAPE_CAP = the Qwen line's lever TCAP): the node-idle case's
 * load (a cold 700-id prompt and 32 tokens) at 2 lanes W(0,2) with the cap unset and W(1,3) with RADIANCE_TAPE_CAP=64 -- one
 * process's tokens, and each node prints 'two-node pipeline, <node> node tapes (tp8 loop D99): rank 0's passes over the run: P
 * played, R recorded (...), ...; tape cap C (RADIANCE_TAPE_CAP ... x the lanes)' at stop with C = 24 x 2 / 64 x 2 and the counts
 * read (played + recorded + audited + first + unkeyed > 0: every pass is counted somewhere). */
TEST(d99_the_tapes_line_names_rank_zeros_passes_and_the_cap_on_both_nodes) {
    REQUIRE(world().ok);
    const std::vector<int32_t> p = prompt_ids(979, 700);
    std::vector<int32_t> ref;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }, {}));
        ref = complete(sv.port, p, 32);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
    }
    CHECK(!ref.empty());
    struct Arm { const char* cut; const char* cap; size_t want; };
    for (const Arm a : { Arm{ "0,2", nullptr, 48 }, Arm{ "1,3", "64", 128 } }) {
        std::vector<std::string> env = cat(kSplitEnv, { "RADIANCE_PP_NODE_IDLE=1" });
        if (a.cap) env.push_back(std::string("RADIANCE_TAPE_CAP=") + a.cap);
        Serving sv;
        REQUIRE(sv.start(a.cut, { "--max-num-seqs", "6", "--pp-lanes", "2" }, env));
        const std::vector<int32_t> got = complete(sv.port, p, 32);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        CHECK(got == ref);
        for (const auto& [log, who] : { std::pair<std::string, const char*>{ sv.lead.output(), "leader" },
                                        std::pair<std::string, const char*>{ sv.fol.output(), "follower" } }) {
            const std::string key = std::string("two-node pipeline, ") + who + " node tapes (tp8 loop D99): rank 0's passes over the run: ";
            const size_t at = log.find(key);
            CHECK(at != std::string::npos);
            if (at == std::string::npos) continue;
            const std::string line = log.substr(at, log.find('\n', at) - at);
            long long pl = -1, rc = -1, au = -1, fi = -1, un = -1, rf = -1;
            double pct = -1;
            size_t cap = 0;
            const int n = std::sscanf(line.c_str() + key.size(), "%lld played, %lld recorded (a decode key's first sight or a pass the tape "
                                      "LRU pushed out: issued live and recorded again; %lf %% of the keyed), %lld audited, %lld issued "
                                      "live at a non-decode key's first sight, %lld unkeyed, %lld refused; tape cap %zu",
                                      &pl, &rc, &pct, &au, &fi, &un, &rf, &cap);
            fprintf(stderr, "    D99 W(%s) %s: tokens %s; %s\n", a.cut, who, got == ref ? "identical" : "DIFFERENT", line.c_str());
            CHECK_EQ(n, 8);
            CHECK_EQ(cap, a.want);
            CHECK(pl + rc + au + fi + un + rf > 0);
            CHECK(line.find(a.cap ? "(RADIANCE_TAPE_CAP 64 x the lanes)" : "(RADIANCE_TAPE_CAP unset = 24 x the lanes)") != std::string::npos);
        }
    }
}

/* tp8 loop D101 (lever TCAP in process, fn4 tape_cap = core switch 126, BOTH nodes): D99's load at 2 lanes W(0,2) and W(1,3) with
 * RADIANCE_TAPE_CAP=64, tape_cap POSTed every 40 ms while the request decodes (256, 8, 1024, 0 in turn; 7 refused by name), then
 * 256 and a second request so the follower's last step carries it -- one process's tokens for both requests, both nodes exit 0
 * with no E line, the leader's GET shows tape_cap 256 on both nodes (the follower takes the leader's request), and each node's
 * run-end tapes line says 'tape cap 512 (RADIANCE_TAPE_CAP 64 x the lanes); fn4 tape_cap 256' (256 x 2 lanes; the start's 64 x 2
 * = 128 before). On the host backend no pass records a tape, so this is the switch's path and the line; the LRU's own rule is
 * runtime_test d101's. */
TEST(d101_tape_cap_posted_in_flight_reaches_both_nodes_and_serves_one_process_tokens) {
    REQUIRE(world().ok);
    const std::vector<int32_t> p = prompt_ids(979, 700), p2 = prompt_ids(983, 300);
    std::vector<int32_t> ref, ref2;
    {
        Serving sv;
        REQUIRE(sv.start("", { "--max-num-seqs", "6" }, {}));
        ref = complete(sv.port, p, 32);
        ref2 = complete(sv.port, p2, 16);
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
    }
    CHECK(!ref.empty());
    CHECK(!ref2.empty());
    for (const char* cut : { "0,2", "1,3" }) {
        Serving sv;
        REQUIRE(sv.start(cut, { "--max-num-seqs", "6", "--pp-lanes", "2" },
                         cat(kSplitEnv, { "RADIANCE_PP_NODE_IDLE=1", "RADIANCE_TAPE_CAP=64" })));
        std::atomic<bool> done{ false };
        std::atomic<int> posts{ 0 }, bad{ 0 };
        std::thread tog([&] {
            const int vals[4] = { 256, 8, 1024, 0 };
            for (int i = 0; !done.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                if (done.load()) break;
                Call cl;
                std::string out;
                const int st = cl.send(sv.port, "/admin/fn4", json{ { "tape_cap", vals[i % 4] } }.dump()) ? cl.read(&out) : -1;
                ++posts;
                if (st != 200) {
                    ++bad;
                    fprintf(stderr, "    POST tape_cap %d: %d %s\n", vals[i % 4], st, out.substr(0, 300).c_str());
                }
            }
        });
        const std::vector<int32_t> got = complete(sv.port, p, 32);
        done = true;
        tog.join();
        std::string out;
        Call c7;
        const int st7 = c7.send(sv.port, "/admin/fn4", json{ { "tape_cap", 7 } }.dump()) ? c7.read(&out) : -1;
        CHECK_EQ(st7, 400);
        CHECK(out.find("tape_cap takes 0") != std::string::npos);
        Call c256;
        const int st256 = c256.send(sv.port, "/admin/fn4", json{ { "tape_cap", 256 } }.dump()) ? c256.read(&out) : -1;
        CHECK_EQ(st256, 200);
        const std::vector<int32_t> got2 = complete(sv.port, p2, 16);   /* the steps that carry 256 to the follower */
        int lv = -9, fv = -9;
        Call g;
        if (g.send(sv.port, "/admin/fn4", "") && g.read(&out) == 200) {
            const json j = json::parse(out, nullptr, false);
            if (j.is_object() && j.contains("switches")) lv = j["switches"].value("tape_cap", -9);
            if (j.is_object() && j.contains("peer") && j["peer"].contains("switches")) fv = j["peer"]["switches"].value("tape_cap", -9);
        }
        kill(sv.lead.child.pid, SIGTERM);
        CHECK_EQ(sv.lead.finish(60), 0);
        CHECK_EQ(sv.fol.finish(30), 0);
        fprintf(stderr, "    D101 W(%s): tape_cap POSTed %d times in flight (%d not 200); tokens %s / %s; GET leader %d follower %d\n", cut,
                posts.load(), bad.load(), got == ref ? "identical" : "DIFFERENT", got2 == ref2 ? "identical" : "DIFFERENT", lv, fv);
        CHECK(got == ref);
        CHECK(got2 == ref2);
        CHECK(posts.load() > 2);
        CHECK_EQ(bad.load(), 0);
        CHECK_EQ(lv, 256);
        CHECK_EQ(fv, 256);
        for (const auto& [log, who] : { std::pair<std::string, const char*>{ sv.lead.output(), "leader" },
                                        std::pair<std::string, const char*>{ sv.fol.output(), "follower" } }) {
            CHECK_EQ(log.find("\nE "), std::string::npos);
            const std::string key = std::string("two-node pipeline, ") + who + " node tapes (tp8 loop D99): rank 0's passes over the run: ";
            const size_t at = log.rfind(key);
            CHECK(at != std::string::npos);
            if (at == std::string::npos) continue;
            const std::string line = log.substr(at, log.find('\n', at) - at);
            fprintf(stderr, "    D101 W(%s) %s: %s\n", cut, who, line.c_str());
            CHECK(line.find("tape cap 512 (RADIANCE_TAPE_CAP 64 x the lanes); fn4 tape_cap 256 (tp8 loop D101") != std::string::npos);
        }
    }
}
