/* hostthreads.cpp -- tp8 loop D156 (DECODE round 125): RADIANCE_PP_PLAY_HOST, see hostthreads.h. Log only. */
#include "diag/hostthreads.h"

#include "rad_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <mutex>
#include <string>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace rad {
namespace {

constexpr int kPhtRanks = 8;
const char* const kKindName[kPhtKinds] = { "play", "table", "host-op join", "host-op run", "route", "xp", "xo", "kv stage" };

struct Counter {
    std::atomic<uint64_t> n{ 0 }, ns{ 0 }, mx{ 0 };
};
Counter g_k[kPhtRanks][kPhtKinds];
Counter g_pass[kPhtRanks];

void bump(Counter& c, uint64_t ns) {
    c.n.fetch_add(1, std::memory_order_relaxed);
    c.ns.fetch_add(ns, std::memory_order_relaxed);
    uint64_t m = c.mx.load(std::memory_order_relaxed);
    while (ns > m && !c.mx.compare_exchange_weak(m, ns, std::memory_order_relaxed)) {}
}

std::mutex g_role_mu;
std::unordered_map<int, std::string>& roles() {
    static auto* m = new std::unordered_map<int, std::string>();
    return *m;
}

int gettid_() { return (int)syscall(SYS_gettid); }

bool read_file(const char* path, char* buf, size_t cap) {
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    const size_t n = std::fread(buf, 1, cap - 1, f);
    std::fclose(f);
    buf[n] = 0;
    return n > 0;
}

bool sample_tid(int tid, PhtThreadSample* s) {
    char path[96], buf[4096];
    std::snprintf(path, sizeof path, "/proc/self/task/%d/stat", tid);
    if (!read_file(path, buf, sizeof buf)) return false;
    const char* p = std::strrchr(buf, ')');   /* the name may hold spaces: fields count from after its ')' */
    if (!p) return false;
    /* after ')': field 3 (state) ... utime is field 14, stime 15 */
    unsigned long long ut = 0, st = 0;
    int field = 2;
    for (const char* q = p + 1; *q && field < 15;) {
        while (*q == ' ') ++q;
        ++field;
        if (field == 14) ut = std::strtoull(q, nullptr, 10);
        if (field == 15) st = std::strtoull(q, nullptr, 10);
        while (*q && *q != ' ') ++q;
    }
    s->cpu_ticks = ut + st;
    std::snprintf(path, sizeof path, "/proc/self/task/%d/schedstat", tid);
    if (read_file(path, buf, sizeof buf)) {
        unsigned long long a = 0, b = 0;
        if (std::sscanf(buf, "%llu %llu", &a, &b) == 2) { s->run_ns = a; s->wait_ns = b; }
    }
    std::snprintf(path, sizeof path, "/proc/self/task/%d/status", tid);
    if (read_file(path, buf, sizeof buf)) {
        if (const char* v = std::strstr(buf, "\nvoluntary_ctxt_switches:")) s->vcsw = std::strtoull(v + 25, nullptr, 10);
        if (const char* v = std::strstr(buf, "\nnonvoluntary_ctxt_switches:")) s->nvcsw = std::strtoull(v + 28, nullptr, 10);
    }
    return true;
}

bool machine_jiffies(uint64_t* busy, uint64_t* total) {
    char buf[512];
    if (!read_file("/proc/stat", buf, sizeof buf)) return false;
    unsigned long long v[10] = {};
    if (std::sscanf(buf, "cpu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5],
                    &v[6], &v[7], &v[8], &v[9]) < 4)
        return false;
    uint64_t t = 0;
    for (int i = 0; i < 8; ++i) t += v[i];   /* guest time is inside user already */
    *total = t;
    *busy = t - v[3] - v[4];
    return true;
}

struct Monitor {
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    std::thread th;
    std::string node;
};
std::mutex g_mon_mu;
Monitor* g_mon = nullptr;
std::mutex g_last_mu;
std::string g_last[2];   /* tests: the last threads / play lines */

struct Row {
    int tid = 0;
    std::string role;
    double cpu = 0, wait_ms = 0, nvcsw = 0;
};

void window(Monitor& m, double S, std::unordered_map<int, PhtThreadSample>& prev, uint64_t* pb, uint64_t* pt, Counter (*pk)[kPhtKinds],
            Counter* ppass) {
    const double tck = (double)sysconf(_SC_CLK_TCK);
    std::vector<Row> rows;
    std::unordered_map<int, PhtThreadSample> cur;
    std::unordered_map<int, std::string> rl;
    {
        std::lock_guard<std::mutex> lk(g_role_mu);
        rl = roles();
    }
    if (DIR* d = opendir("/proc/self/task")) {
        while (dirent* e = readdir(d)) {
            if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
            const int tid = std::atoi(e->d_name);
            PhtThreadSample s;
            if (!sample_tid(tid, &s)) continue;
            cur[tid] = s;
            auto it = prev.find(tid);
            if (it == prev.end()) continue;
            Row r;
            r.tid = tid;
            auto ri = rl.find(tid);
            r.role = ri != rl.end() ? ri->second : std::string("tid ") + std::to_string(tid);
            r.cpu = 100.0 * (double)(s.cpu_ticks - it->second.cpu_ticks) / tck / S;
            r.wait_ms = (double)(s.wait_ns - it->second.wait_ns) / 1e6 / S;
            r.nvcsw = (double)(s.nvcsw - it->second.nvcsw) / S;
            rows.push_back(r);
        }
        closedir(d);
    }
    prev.swap(cur);
    uint64_t b = 0, t = 0;
    const bool mj = machine_jiffies(&b, &t);
    const double mbusy = mj && t > *pt ? 100.0 * (double)(b - *pb) / (double)(t - *pt) : -1;
    if (mj) { *pb = b; *pt = t; }
    if (rows.empty()) return;
    double proc = 0;
    for (const Row& r : rows) proc += r.cpu;
    /* the critical threads by role, then the busiest others */
    auto crit = [](const std::string& s) {
        return s.rfind("rank ", 0) == 0 || s == "step" || s.rfind("xp serve", 0) == 0;
    };
    std::vector<Row> c, o;
    for (const Row& r : rows) (crit(r.role) ? c : o).push_back(r);
    std::sort(c.begin(), c.end(), [](const Row& a, const Row& b) { return a.role < b.role; });
    std::sort(o.begin(), o.end(), [](const Row& a, const Row& b) { return a.cpu > b.cpu; });
    std::string cs, os;
    char tmp[160];
    for (const Row& r : c) {
        std::snprintf(tmp, sizeof tmp, "%s%s %.0f %% cpu, runq %.1f ms/s, nv %.0f/s", cs.empty() ? "" : "; ", r.role.c_str(), r.cpu,
                      r.wait_ms, r.nvcsw);
        cs += tmp;
    }
    double owait = 0;
    int obusy = 0;
    for (const Row& r : o) { owait += r.wait_ms; if (r.cpu >= 50) ++obusy; }
    for (size_t i = 0; i < o.size() && i < 8; ++i) {
        if (o[i].cpu < 1.0) break;
        std::snprintf(tmp, sizeof tmp, "%s%s %.0f %% (runq %.1f ms/s)", os.empty() ? "" : ", ", o[i].role.c_str(), o[i].cpu, o[i].wait_ms);
        os += tmp;
    }
    const std::string l1 =
        fmt("host threads (RADIANCE_PP_PLAY_HOST=%d, tp8 loop D156), %s, over the last %.1f s: machine %.1f %% busy of %ld hardware "
            "threads; this process %.2f cores over %zu threads (%d others >= 50 %% of a core, others' run-queue wait %.1f ms/s); "
            "critical: %s | busiest others: %s",
            pht_window_s(), m.node.c_str(), S, mbusy, sysconf(_SC_NPROCESSORS_ONLN), proc / 100.0, rows.size(), obusy, owait,
            cs.empty() ? "none registered" : cs.c_str(), os.empty() ? "none >= 1 %" : os.c_str());
    RAD_INFO("%s", l1.c_str());
    {
        std::lock_guard<std::mutex> lk(g_last_mu);
        g_last[0] = l1;
    }
    /* the played passes' host steps, by rank: rank 0 by kind, every rank's pass mean */
    std::string ks, ps;
    for (int r = 0; r < kPhtRanks; ++r) {
        const uint64_t n = ppass[r].n.exchange(0, std::memory_order_relaxed);
        const uint64_t ns = ppass[r].ns.exchange(0, std::memory_order_relaxed);
        const uint64_t mx = ppass[r].mx.exchange(0, std::memory_order_relaxed);
        if (n) {
            std::snprintf(tmp, sizeof tmp, "%srank %d %llu passes, host %.1f us a pass (max %.0f)", ps.empty() ? "" : "; ", r,
                          (unsigned long long)n, (double)ns / 1e3 / (double)n, (double)mx / 1e3);
            ps += tmp;
        }
        for (int k = 0; k < kPhtKinds; ++k) {
            Counter& cc = pk[r][k];
            const uint64_t kn = cc.n.exchange(0, std::memory_order_relaxed);
            const uint64_t kns = cc.ns.exchange(0, std::memory_order_relaxed);
            const uint64_t kmx = cc.mx.exchange(0, std::memory_order_relaxed);
            if (r != 0 || !kn) continue;
            std::snprintf(tmp, sizeof tmp, "%s%s %llu x %.1f us (max %.0f)", ks.empty() ? "" : ", ", kKindName[k],
                          (unsigned long long)kn, (double)kns / 1e3 / (double)kn, (double)kmx / 1e3);
            ks += tmp;
        }
    }
    if (!ps.empty()) {
        const std::string l2 = fmt("play host (RADIANCE_PP_PLAY_HOST=%d, tp8 loop D156), %s, over the last %.1f s: %s | rank 0's steps by "
                                   "kind: %s", pht_window_s(), m.node.c_str(), S, ps.c_str(), ks.empty() ? "none" : ks.c_str());
        RAD_INFO("%s", l2.c_str());
        std::lock_guard<std::mutex> lk(g_last_mu);
        g_last[1] = l2;
    }
}

void monitor_loop(Monitor* m) {
    host_thread_role("pht monitor");
    const int S = std::max(1, pht_window_s());
    std::unordered_map<int, PhtThreadSample> prev;
    uint64_t pb = 0, pt = 0;
    /* a first reading so the first window has a base (its rows are empty: nothing is printed) */
    window(*m, (double)S, prev, &pb, &pt, g_k, g_pass);
    uint64_t t_last = pht_now_ns();
    std::unique_lock<std::mutex> lk(m->mu);
    while (!m->stop) {
        m->cv.wait_for(lk, std::chrono::seconds(S));
        if (m->stop) break;
        const uint64_t now = pht_now_ns();
        if (now - t_last < 1000000000ull * (uint64_t)S / 2) continue;   /* a spurious wake: the window goes on */
        lk.unlock();
        window(*m, (double)(now - t_last) / 1e9, prev, &pb, &pt, g_k, g_pass);
        t_last = now;
        lk.lock();
    }
}

}  /* namespace */

static std::atomic<int> g_force{ -1 };   /* tests: pht_test_force */

int pht_window_s() {
    static const int s = [] {
        const char* e = std::getenv("RADIANCE_PP_PLAY_HOST");
        const int v = e ? std::atoi(e) : 0;
        return v <= 0 ? 0 : v == 1 ? 10 : std::min(v, 600);
    }();
    const int f = g_force.load(std::memory_order_relaxed);
    return f >= 0 ? f : s;
}

void pht_test_force(int s) { g_force.store(s, std::memory_order_relaxed); }

uint64_t pht_now_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void pht_add(int rank, int kind, uint64_t ns) {
    if (rank < 0 || rank >= kPhtRanks || kind < 0 || kind >= kPhtKinds) return;
    bump(g_k[rank][kind], ns);
}

void pht_pass(int rank, uint64_t ns) {
    if (rank < 0 || rank >= kPhtRanks) return;
    bump(g_pass[rank], ns);
}

void host_thread_role(const char* role, int index) {
    std::string r = role ? role : "?";
    if (index >= 0) r += " " + std::to_string(index);
    const int tid = gettid_();
    std::lock_guard<std::mutex> lk(g_role_mu);
    roles()[tid] = std::move(r);
}

void pht_start(const char* node) {
    if (!pht_on()) return;
    std::lock_guard<std::mutex> lk(g_mon_mu);
    if (g_mon) return;
    g_mon = new Monitor();
    g_mon->node = node ? node : "this process";
    RAD_INFO("host threads (RADIANCE_PP_PLAY_HOST=%d, tp8 loop D156): a monitor reads every thread's /proc CPU, run-queue wait and "
             "involuntary switches every %d s, and every played pass's host steps are timed by kind (log only)",
             pht_window_s(), pht_window_s());
    g_mon->th = std::thread(monitor_loop, g_mon);
}

void pht_stop() {
    Monitor* m = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mon_mu);
        m = g_mon;
        g_mon = nullptr;
    }
    if (!m) return;
    {
        std::lock_guard<std::mutex> lk(m->mu);
        m->stop = true;
    }
    m->cv.notify_all();
    if (m->th.joinable()) m->th.join();
    delete m;
}

bool pht_sample_self(PhtThreadSample* out) {
    if (!out) return false;
    *out = PhtThreadSample{};
    return sample_tid(gettid_(), out);
}

std::string pht_test_last_line(int which) {
    std::lock_guard<std::mutex> lk(g_last_mu);
    return which == 1 ? g_last[1] : g_last[0];
}

void pht_counts(int rank, int kind, uint64_t* n, uint64_t* ns) {
    if (n) *n = 0;
    if (ns) *ns = 0;
    if (rank < 0 || rank >= kPhtRanks || kind < 0 || kind >= kPhtKinds) return;
    if (n) *n = g_k[rank][kind].n.load(std::memory_order_relaxed);
    if (ns) *ns = g_k[rank][kind].ns.load(std::memory_order_relaxed);
}

}  /* namespace rad */
