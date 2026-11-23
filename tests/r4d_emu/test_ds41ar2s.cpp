/* tests/r4d_emu: the four-rank EXACT TWO-SHOT all-reduce's transport on the host -- r4d_ar_twoshot_Nrank_exact.hip's
 * r4d_ar_twoshot_wide_exact_kernel (the trunk's decode-height attention all-reduce from ts_min on, and the body every
 * gather two-shot shares) on FOUR ranks emulated in four PROCESSES over shared memory: each rank's instance (scratch
 * slots [parity][source] with regions A / B, flags [block][source], the sequence and parity counters) in one shared
 * mapping, the peer pushes plain stores into it, the flags the emulator's system-scope atomics (host atomics), every
 * launch the real kernel through the emulator (r4d_ar_twoshot_Nrank_exact.hip compiled with R4D_AR_TWOSHOT_EMU_KERNELS:
 * its kernels, not the fp8 gather or the host side). Until now the transport needed four cards (r4d_selftest's
 * ar_twoshot_4rank_exact case). (tp8 loop DECODE round 78, QUEUE W50b: the host bed for lever ARPN's review, W50.)
 *
 *   BYTES     every rank's out = the fp32 ascending-rank fold of the four inputs, rounded once (what the kernel promises),
 *             at DeepSeek-V4.1's residual width 5120 from 7 to 64 rows and odd widths (shards one word apart), 1 .. 16
 *             blocks, 64 / 256 / 1024 threads, the lockstep and XPUSH first hops, in place and out of place; a guard word
 *             past out untouched.
 *   REGION B  lever ARPN form (a)'s premise (FINDINGS DECODE PRE-REVIEW 08:58): after launch k a reader that takes its own
 *             shard from out and every peer shard from its OWN scratch's region B at launch k's parity assembles out's
 *             bytes -- read (1) right after the launch, (2) after a stall on that rank while the peers run into launch
 *             k + 1 (they push launch k + 1's first hop into this rank's other-parity region A and wait for it), and
 *             (3) after this rank's launch k + 1 has run: region B of launch k's parity holds launch k's words until the
 *             instance's launch k + 2. Controls (must DIFFER, else the checks are vacuous): the same read after launch
 *             k + 2 (the contract broken: k + 2 rewrote it) and a read at the parity counter's value after launch k + 1
 *             (the reader taking the counter instead of its own launch's parity).
 *   COUNTERS  after the run each rank's instance is what the launches leave: parity word b = launches (lockstep, every
 *             launch steps all of them), handshake word b = launches whose grid held block b, flag [b][src] = 2 x that
 *             count from every peer (2 s - 1 then 2 s a launch), 0 from itself.
 *
 *   r4d_emu_ds41ar2s (R4D_AR2S_SLOW=0: no stalls) */
#include <hip/hip_runtime.h>

#define R4D_AR_TWOSHOT_EMU_KERNELS 1
#include "r4d_ar_twoshot_Nrank_exact.hip"

#include <sched.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kWs = 4, kNbw = R4D_AR_WIDE_MAX_BLOCKS;
constexpr int kD = 5120;                                     /* DeepSeek-V4.1's residual width (bf16) */
constexpr int kMaxRows = 64;
constexpr long kN16Max = (long)kMaxRows * kD * 2 / 16;       /* 40,960 words */
constexpr long kSlot16 = 2 * ((kN16Max + kWs - 1) / kWs);    /* regions A and B of the longest shard */
constexpr uint32_t kGuard = 0x6a75ba5eu;

struct Inst {                                                /* one rank's all-reduce instance, r4d_ar_entry.hip's layout */
    int4 scratch[2 * kWs * kSlot16];                         /* slot [parity][source] at (parity * 4 + source) * slot16 */
    unsigned flags[kNbw * kWs];                              /* [block][source] */
    unsigned seq[2 * kNbw + 1];                              /* handshake [0, nbw), parity [nbw, 2 nbw), landed [2 nbw] */
};
struct Res {
    long long launches, words, bad_out, bad_guard, bad_b0, bad_b1, exposed, exposed_hit, ctl_k2, ctl_par, ctl_runs, bad_ctr, stalls, ahead;
    int done;
    char first[240];
};
struct Shared {
    Inst inst[kWs];
    unsigned bar_n, bar_gen;
    Res res[kWs];
};
struct Launch { int rows, width, nb, nt, form, inplace, slow, slow_us; };

void barrier(Shared* sh) {
    const unsigned g = __atomic_load_n(&sh->bar_gen, __ATOMIC_SEQ_CST);
    if (__atomic_add_fetch(&sh->bar_n, 1u, __ATOMIC_SEQ_CST) == (unsigned)kWs) {
        __atomic_store_n(&sh->bar_n, 0u, __ATOMIC_SEQ_CST);
        __atomic_add_fetch(&sh->bar_gen, 1u, __ATOMIC_SEQ_CST);
    } else
        while (__atomic_load_n(&sh->bar_gen, __ATOMIC_SEQ_CST) == g) sched_yield();
}
void note(Res& r, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
void note(Res& r, const char* fmt, ...) {
    if (r.first[0]) return;
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(r.first, sizeof r.first, fmt, ap);
    va_end(ap);
}

/* rank r's input element j of launch i: a bf16 of varied sign and exponent, the same in every process */
uint16_t in_bits(uint64_t seed, int i, int r, long j) {
    uint64_t x = seed ^ ((uint64_t)i * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)r << 56) ^ ((uint64_t)j * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 31; x *= 0x94D049BB133111EBull; x ^= x >> 29;
    const float m = (float)((x >> 11) & 0xFFFFF) / (float)0x100000 - 0.5f;   /* [-0.5, 0.5) */
    const int e = (int)((x >> 40) % 13) - 6;                                  /* 2^-6 .. 2^6 */
    const __hip_bfloat16 b(std::ldexp(m, e));
    uint16_t u;
    std::memcpy(&u, &b, 2);
    return u;
}
float bf_f(uint16_t u) { uint32_t w = (uint32_t)u << 16; float f; std::memcpy(&f, &w, 4); return f; }
uint16_t f_bf(float f) { const __hip_bfloat16 b(f); uint16_t u; std::memcpy(&u, &b, 2); return u; }

template <int FORM>
void launch(const Launch& L, const int4* in, R4DArWidePeers<int4, kWs - 1> peers, Inst& me, int4* out,
            const R4DArShardOff<kWs>& sh, int rank) {
    /* drain 3 / acq 0 / pub 1: the W1P twin's transport settings (the emulator's fences and store counter are no-ops) */
    R4D_EMIT(nullptr, (r4d_ar_twoshot_wide_exact_kernel<__hip_bfloat16, 8, kWs, false, FORM>), dim3(L.nb), dim3(L.nt), 0,
             in, peers, (const int4*)me.scratch, (unsigned*)me.flags, out, (unsigned*)me.seq, sh, (int)kSlot16, rank, 3, 0, 1,
             (long long*)nullptr, (unsigned*)nullptr, 1, (long long*)nullptr);
}

/* the reader lever ARPN form (a) would run: own shard from out, peer shards from this rank's region B at `parity` */
void read_b(const Inst& me, const R4DArShardOff<kWs>& sh, int rank, int parity, const std::vector<uint16_t>& out,
            std::vector<uint16_t>& got) {
    got = out;
    for (int o = 0; o < kWs; ++o) {
        if (o == rank) continue;
        const int4* b = me.scratch + ((size_t)parity * kWs + o) * kSlot16 + sh.sh_max;
        std::memcpy(got.data() + (size_t)sh.off[o] * 8, b, (size_t)(sh.off[o + 1] - sh.off[o]) * 16);
    }
}
long differ(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, long n, long* first) {
    long d = 0;
    *first = -1;
    for (long j = 0; j < n; ++j)
        if (a[(size_t)j] != b[(size_t)j]) { if (*first < 0) *first = j; ++d; }
    return d;
}

struct Pending { int i, parity; R4DArShardOff<kWs> sh; long n; std::vector<uint16_t> want, out; };

int rank_main(Shared* S, int rank, const std::vector<Launch>& plan, uint64_t seed, bool slow_on) {
    Res& R = S->res[rank];
    Inst& me = S->inst[rank];
    R4DArWidePeers<int4, kWs - 1> peers{};
    for (int p = 0; p < kWs - 1; ++p) {
        const int g = p < rank ? p : p + 1;   /* ascending global rank without this one (ar_twoshot_launch's order) */
        peers.scratch[p] = S->inst[g].scratch;
        peers.flags[p] = S->inst[g].flags;
        peers.rank[p] = g;
    }
    std::vector<Pending> pend;   /* the last two launches' reads, re-checked after the next ones */
    std::vector<long> blk(kNbw, 0);
    for (size_t i = 0; i < plan.size(); ++i) {
        const Launch& L = plan[i];
        const long n = (long)L.rows * L.width, n16 = n / 8;
        long off[kWs + 1];
        R4DArShardOff<kWs> sh{};
        sh.sh_max = (int)r4d_ar_shard_table(n16, kWs, nullptr, off);
        for (int s = 0; s <= kWs; ++s) sh.off[s] = (int)off[s];
        /* inputs and the reference fold (fp32, ascending rank, rounded once) */
        std::vector<uint16_t> x((size_t)n + 16), y((size_t)n + 16), want((size_t)n);
        for (long j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (int r = 0; r < kWs; ++r) {
                const uint16_t u = in_bits(seed, (int)i, r, j);
                if (r == rank) x[(size_t)j] = u;
                acc += bf_f(u);
            }
            want[(size_t)j] = f_bf(acc);
        }
        for (int k = 0; k < 16; ++k) x[(size_t)n + k] = y[(size_t)n + k] = (uint16_t)(kGuard >> (k & 1 ? 16 : 0));
        for (long j = 0; j < n; ++j) y[(size_t)j] = 0x7fc1;   /* junk: an unwritten word shows */
        std::vector<uint16_t>& o = L.inplace ? x : y;
        if (L.form == R4D_AR8_FORM_XPUSH)
            launch<R4D_AR8_FORM_XPUSH>(L, (const int4*)x.data(), peers, me, (int4*)o.data(), sh, rank);
        else
            launch<R4D_AR8_FORM_LOCKSTEP>(L, (const int4*)x.data(), peers, me, (int4*)o.data(), sh, rank);
        ++R.launches;
        R.words += n16;
        for (int b = 0; b < L.nb && b < kNbw; ++b) ++blk[(size_t)b];
        long f = -1;
        const long dout = differ(o, want, n, &f);
        if (dout) {
            note(R, "launch %zu rank %d (rows %d width %d nb %d nt %d form %d inplace %d): out %ld words differ, first %ld "
                    "(%04x want %04x)", i, rank, L.rows, L.width, L.nb, L.nt, L.form, L.inplace, dout, f, o[(size_t)f],
                 want[(size_t)f]);
            R.bad_out += dout;
        }
        for (int k = 0; k < 16; ++k)
            if (o[(size_t)n + k] != (uint16_t)(kGuard >> (k & 1 ? 16 : 0))) {
                note(R, "launch %zu rank %d: guard word %d past out overwritten", i, rank, k);
                ++R.bad_guard;
            }
        const int parity = (int)((i + 1) & 1);   /* r4d_ar_seq_take: (parity word + 1) & 1, the word = launches before */
        if (me.seq[kNbw] != (unsigned)(i + 1)) {
            note(R, "launch %zu rank %d: parity word %u, want %zu", i, rank, me.seq[kNbw], i + 1);
            ++R.bad_ctr;
        }
        /* the slow rank stalls BEFORE its read: its peers run into launch i + 1 meanwhile */
        if (slow_on && L.slow == rank) {
            usleep((useconds_t)L.slow_us);
            ++R.stalls;
            /* measured, not assumed: every peer has taken launch i + 1's sequence (its parity word) by the read */
            bool all = i + 1 < plan.size();
            for (int q = 0; q < kWs && all; ++q)
                if (q != rank && __atomic_load_n(&S->inst[q].seq[kNbw], __ATOMIC_SEQ_CST) != (unsigned)(i + 2)) all = false;
            if (all) ++R.ahead;
        }
        std::vector<uint16_t> got;
        read_b(me, sh, rank, parity, o, got);
        const long d0 = differ(got, want, n, &f);
        if (d0) {
            note(R, "launch %zu rank %d: region B read right after the launch%s: %ld words differ, first %ld", i, rank,
                 slow_on && L.slow == rank ? " (after the stall)" : "", d0, f);
            R.bad_b0 += d0;
        }
        /* earlier launches' reads again: i - 1 (one launch between: must hold), i - 2 (the contract broken: must not) */
        for (Pending& p : pend) {
            std::vector<uint16_t> g2;
            read_b(me, p.sh, rank, p.parity, p.out, g2);
            const long d = differ(g2, p.want, p.n, &f);
            if ((int)i - p.i == 1) {
                /* After this rank's launch p.i + 1 the peers may already be in launch p.i + 2 (they need nothing more of
                 * this rank to finish p.i + 1), whose FIRST HOP pushes into this rank's slot [p's parity][src] region A =
                 * words [0, this rank's shard in p.i + 2): it reaches launch p.i's region B (from p.sh_max on) when
                 * p.i + 2 carries a longer shard. Only there may the read differ; anywhere else it must not. */
                long a2 = 0;
                if ((size_t)p.i + 2 < plan.size()) {
                    const Launch& L2 = plan[(size_t)p.i + 2];
                    long o2[kWs + 1];
                    r4d_ar_shard_table((long)L2.rows * L2.width / 8, kWs, nullptr, o2);
                    a2 = o2[rank + 1] - o2[rank];
                }
                if (a2 > p.sh.sh_max) {
                    ++R.exposed;
                    if (d) ++R.exposed_hit;
                } else if (d) {
                    note(R, "launch %d rank %d: region B read after launch %zu: %ld words differ, first %ld (launch %d's first hop "
                            "ends at %ld <= its region B at %d)", p.i, rank, i, d, f, p.i + 2, a2, p.sh.sh_max);
                    R.bad_b1 += d;
                }
                /* control: the parity counter's value now (launch i's) instead of launch p.i's own */
                std::vector<uint16_t> g3;
                read_b(me, p.sh, rank, (int)(me.seq[kNbw] & 1u), p.out, g3);
                if (differ(g3, p.want, p.n, &f)) ++R.ctl_par;
            } else if ((int)i - p.i == 2) {
                /* launch i (= p.i + 2, launch p.i's parity) wrote this rank's slot [parity][o] at [0, my shard) (region A)
                 * and [sh_max, sh_max + o's shard) (region B) of ITS geometry: the control counts where that meets the
                 * words launch p.i's reader takes, [p.sh_max, p.sh_max + o's shard) -- a smaller launch k + 2 leaves
                 * them (region B sits at each launch's own sh_max) */
                bool meets = false;
                for (int q = 0; q < kWs; ++q) {
                    if (q == rank) continue;
                    const long r0 = p.sh.sh_max, r1 = r0 + (p.sh.off[q + 1] - p.sh.off[q]);
                    const long a1 = sh.off[rank + 1] - sh.off[rank];
                    const long b0 = sh.sh_max, b1 = b0 + (sh.off[q + 1] - sh.off[q]);
                    if ((r0 < a1 && 0 < r1) || (r0 < b1 && b0 < r1)) meets = true;
                }
                if (meets) {
                    ++R.ctl_runs;
                    if (d) ++R.ctl_k2;
                }
            }
        }
        pend.erase(std::remove_if(pend.begin(), pend.end(), [&](const Pending& p) { return (int)i - p.i >= 2; }), pend.end());
        pend.push_back(Pending{ (int)i, parity, sh, n, want, std::vector<uint16_t>(o.begin(), o.begin() + n) });
    }
    /* the instance after the run: parity words = launches, handshake word b = launches with block b, flags 2x that */
    barrier(S);
    const long K = (long)plan.size();
    for (int b = 0; b < kNbw; ++b) {
        if (me.seq[kNbw + b] != (unsigned)K) { note(R, "rank %d: parity word %d = %u, want %ld", rank, b, me.seq[kNbw + b], K); ++R.bad_ctr; }
        if (me.seq[b] != (unsigned)blk[(size_t)b]) {
            note(R, "rank %d: handshake word %d = %u, want %ld", rank, b, me.seq[b], blk[(size_t)b]);
            ++R.bad_ctr;
        }
        for (int s = 0; s < kWs; ++s) {
            const unsigned want = s == rank ? 0u : (unsigned)(2 * blk[(size_t)b]);
            if (me.flags[b * kWs + s] != want) {
                note(R, "rank %d: flag [%d][%d] = %u, want %u", rank, b, s, me.flags[b * kWs + s], want);
                ++R.bad_ctr;
            }
        }
    }
    R.done = 1;
    return 0;
}

}  // namespace

int main() {
    const uint64_t seed = 0x2a2b2c2d0078ull;
    const char* se = std::getenv("R4D_AR2S_SLOW");
    const bool slow_on = !se || std::strcmp(se, "0");
    std::mt19937 rng(781123);
    std::vector<Launch> plan;
    /* the served decode band first (rows 7..64 at 5120: nb_for_shard's 2 / 3 blocks of 1,024 threads), then the spread */
    const int rows[] = { 7, 8, 16, 28, 40, 48, 50, 64, 9, 31, 33, 57 };
    for (int k = 0; k < 12; ++k)
        plan.push_back(Launch{ rows[k], kD, k < 8 ? (rows[k] >= 56 ? 3 : 2) : 2 + k % 3, 1024, R4D_AR8_FORM_LOCKSTEP, k & 1, -1, 0 });
    const int nbs[] = { 1, 2, 3, 4, 8, 16 }, nts[] = { 64, 256, 1024 };
    for (int k = 0; k < 96; ++k) {
        Launch L{};
        L.rows = 1 + (int)(rng() % kMaxRows);
        /* every fourth an odd width: words16 % 4 != 0 -> the first shards one word longer than the last */
        L.width = k % 4 == 3 ? kD - 8 * (1 + (int)(rng() % 3)) : kD;
        L.nb = nbs[rng() % 6];
        L.nt = nts[rng() % 3];
        L.form = k % 3 == 1 ? R4D_AR8_FORM_XPUSH : R4D_AR8_FORM_LOCKSTEP;
        L.inplace = (int)(rng() % 2);
        L.slow = rng() % 2 == 0 ? (int)(rng() % kWs) : -1;
        L.slow_us = 2000 + (int)(rng() % 12000);
        plan.push_back(L);
    }
    for (Launch& L : plan)   /* a word a rank at least; odd widths keep whole 16-byte words */
        if ((long)L.rows * L.width / 8 < kWs) L.rows = 1;
    void* m = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) { std::printf("FAIL ds41ar2s: no shared memory\n"); return 1; }
    Shared* S = (Shared*)m;
    std::memset(S, 0, sizeof(Shared));
    std::fflush(stdout);
    std::fflush(stderr);
    pid_t pid[kWs];
    for (int r = 0; r < kWs; ++r) {
        pid[r] = fork();
        if (pid[r] == 0) {
            alarm(600);   /* a handshake that never completes traps first (R4D_AR_SPIN_MAX); this ends the rest */
            _exit(rank_main(S, r, plan, seed, slow_on));
        }
    }
    int st[kWs];
    for (int r = 0; r < kWs; ++r) {
        st[r] = -1;
        if (pid[r] > 0) waitpid(pid[r], &st[r], 0);
    }
    Res t{};
    std::string ex, first;
    bool up = true;
    for (int r = 0; r < kWs; ++r) {
        const Res& x = S->res[r];
        t.launches += x.launches; t.words += x.words; t.bad_out += x.bad_out; t.bad_guard += x.bad_guard;
        t.bad_b0 += x.bad_b0; t.bad_b1 += x.bad_b1; t.ctl_k2 += x.ctl_k2; t.ctl_par += x.ctl_par; t.ctl_runs += x.ctl_runs;
        t.bad_ctr += x.bad_ctr; t.stalls += x.stalls; t.ahead += x.ahead; t.exposed += x.exposed; t.exposed_hit += x.exposed_hit;
        const bool ok = pid[r] > 0 && WIFEXITED(st[r]) && WEXITSTATUS(st[r]) == 0 && x.done;
        up = up && ok;
        if (!ok) ex += " rank " + std::to_string(r) + (pid[r] <= 0 ? " not started" : WIFSIGNALED(st[r]) ? " killed by signal " +
                       std::to_string(WTERMSIG(st[r])) : " exit " + std::to_string(WEXITSTATUS(st[r])));
        if (first.empty() && x.first[0]) first = x.first;
    }
    int cases = 0, fails = 0;
    auto check = [&](bool ok, const std::string& what) {
        ++cases;
        if (!ok) ++fails;
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    };
    check(up, "four ranks ran every launch and exited 0" + ex);
    check(t.bad_out == 0 && t.bad_guard == 0,
          "out = the fp32 ascending-rank fold rounded once, every rank, every launch (" + std::to_string(t.launches) +
          " launches, " + std::to_string(t.words) + " words; " + std::to_string(t.bad_out) + " differ, " +
          std::to_string(t.bad_guard) + " guard words hit)");
    check(t.bad_b0 == 0, "region B at the launch's parity + own shard = out, right after the launch (" +
                         std::to_string(t.stalls) + " reads after a stall, in " + std::to_string(t.ahead) +
                         " of them all three peers inside the next launch; " +
                         std::to_string(t.bad_b0) + " differ)");
    check(t.bad_b1 == 0, "the same read after this rank's NEXT launch: unchanged wherever launch k + 2's first hop cannot "
                         "reach region B (" + std::to_string(t.bad_b1) + " words differ)");
    /* measured, not a pass / fail: how often a reader issued AFTER its rank's next launch is overwritten (lever ARPN:
     * the reader must finish before this rank's next launch on the instance, not merely before launch k + 2) */
    std::printf("     reads after the next launch where k + 2's first hop CAN reach region B (k + 2 carries a longer shard): "
                "%lld, overwritten in %lld\n", t.exposed, t.exposed_hit);
    check(t.ctl_runs > 0 && t.ctl_k2 == t.ctl_runs,
          "control: the read after the instance's launch k + 2 differs wherever k + 2 wrote those words (" + std::to_string(t.ctl_k2) + " of " +
          std::to_string(t.ctl_runs) + ")");
    check(t.ctl_par > 0 && t.ctl_par == (long long)kWs * ((long long)plan.size() - 1),
          "control: the read at the parity counter's value after launch k + 1 differs in every case (" +
          std::to_string(t.ctl_par) + " of " + std::to_string((long long)kWs * ((long long)plan.size() - 1)) + ")");
    check(t.bad_ctr == 0, "counters + flags: parity words = launches, handshake word b = launches holding block b, flags 2x (" +
                          std::to_string(t.bad_ctr) + " wrong)");
    if (!first.empty()) std::printf("     first: %s\n", first.c_str());
    std::printf("ds41ar2s: %d of %d checks pass\n", cases - fails, cases);
    munmap(m, sizeof(Shared));
    return fails ? 1 : 0;
}
