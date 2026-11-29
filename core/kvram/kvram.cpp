/* kvram.cpp -- the KVRAM switches (kvram.h). */
#include "kvram/kvram.h"

#include "rad_internal.h"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace rad {

namespace {
int64_t env_i64(const char* name, int64_t dflt, int64_t lo, int64_t hi) {
    const char* e = std::getenv(name);
    if (!e || !*e) return dflt;
    char* end = nullptr;
    const long long v = std::strtoll(e, &end, 10);
    if (!end || *end || v < lo || v > hi) {
        RAD_WARN("%s=%s is not %lld .. %lld: %lld is used", name, e, (long long)lo, (long long)hi, (long long)dflt);
        return dflt;
    }
    return (int64_t)v;
}
}  /* namespace */

const KvramKnobs& kvram_knobs() {
    static const KvramKnobs k = [] {
        KvramKnobs s;
        const char* e = std::getenv("RADIANCE_KVRAM");
        s.on = e && (!std::strcmp(e, "1") || !std::strcmp(e, "on"));
        if (e && *e && !s.on && std::strcmp(e, "0") && std::strcmp(e, "off"))
            RAD_WARN("RADIANCE_KVRAM=%s is not 1 / on / 0 / off: KVRAM is off", e);
        if (!s.on) return s;
        s.slot_pct     = (int)env_i64("RADIANCE_KVRAM_SLOTS", 50, 0, 95);
        s.slot_tokens  = env_i64("RADIANCE_KVRAM_SLOT_TOKENS", 0, 0, (int64_t)1 << 40);
        s.tokens_cap   = env_i64("RADIANCE_KVRAM_TOKENS", 0, 0, (int64_t)1 << 40);
        s.tail_blocks  = env_i64("RADIANCE_KVRAM_TAIL", 64, 1, (int64_t)1 << 30);
        s.dec_bytes    = env_i64("RADIANCE_KVRAM_DEC_MB", 8, 0, 1 << 20) << 20;
        s.verify_every = env_i64("RADIANCE_KVRAM_VERIFY", 0, 0, (int64_t)1 << 40);
        s.test_mut     = (int)env_i64("RADIANCE_KVRAM_TEST_MUT", 0, 0, 6);   /* 5: VRAM audit 26.11. track K; 6: tp8 loop D143's old order */
        s.lend         = env_i64("RADIANCE_KVRAM_LEND", 0, 0, 1) == 1;
        s.lend_keep    = env_i64("RADIANCE_KVRAM_LEND_KEEP", 0, 0, (int64_t)1 << 40);
        s.lend_pair    = env_i64("RADIANCE_KVRAM_LEND_PAIR", 0, 0, 1) == 1;   /* VRAM audit 26.11. (track K) */
        s.orphan_drop  = env_i64("RADIANCE_KVRAM_ORPHAN_DROP", 0, 0, 1) == 1;  /* VRAM audit 26.11. (track K) */
        s.ix_slot_tokens = env_i64("RADIANCE_KVIX_SLOT_TOKENS", 0, 0, (int64_t)1 << 40);   /* KVIX */
        s.psr          = env_i64("RADIANCE_KVRAM_PSR", 0, 0, 1) == 1;   /* lever PSR (dev1129 KVS track) */
        s.psr_guard    = env_i64("RADIANCE_KVRAM_PSR_GUARD", 0, 0, 1) == 1;   /* lever PSG (dev1129 KVS round 2) */
        return s;
    }();
    return k;
}

/* lever PSG: one planning residency a process (the leader's, or one process's) */
namespace {
std::atomic<int64_t> g_psg_tokens{ 0 }, g_psg_block{ 1 };
}
void kvram_set_psg(int64_t slot_tokens, int64_t block) {
    g_psg_block.store(block > 0 ? block : 1, std::memory_order_relaxed);
    g_psg_tokens.store(slot_tokens > 0 ? slot_tokens : 0, std::memory_order_relaxed);
}
int64_t kvram_psg_tokens() { return g_psg_tokens.load(std::memory_order_relaxed); }
int64_t kvram_psg_block() { return g_psg_block.load(std::memory_order_relaxed); }

}  /* namespace rad */
