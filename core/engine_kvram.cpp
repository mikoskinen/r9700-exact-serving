/* engine_kvram.cpp -- KVRAM in the step loop (core/kvram/kvram.h): the residency records of a step, issued on every
 * rank before its pass, and on a pipeline shipped to the follower in the step frame (pp_ck_list kind 2). */
#include "engine_priv.h"
#include "rad_internal.h"
#include "net/node_rendezvous.h"

#include <algorithm>

namespace rad {

int Engine::kvram_apply_lists(const std::vector<KvramList>& lists) {
    if (lists.empty()) return RAD_OK;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        auto& rk = ranks_[ri];
        if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
        const int st = rk->kvx.apply(lists, rk->ctx.stream());
        if (st < 0) {
            RAD_ERR("kvram: rank %d could not apply a step's residency records: %s", rk->index, rad_strerror(st));
            if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
            return st;
        }
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    return RAD_OK;
}

void Engine::kvram_verify(const char* when) {
    const int64_t every = kvram_knobs().verify_every;
    if (every <= 0 || kvram_steps_ % every) return;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        auto& rk = ranks_[ri];
        if (!rk->kvx.on()) continue;
        if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
        int64_t checked = 0;
        const int64_t bad = rk->kvx.verify(rk->ctx.stream(), &checked);
        kvram_verified_ += checked;
        if (bad != 0) {
            kvram_bad_ += bad > 0 ? bad : 1;
            RAD_ERR("kvram verify (%s, step %lld): rank %d -- %lld of %lld resident blocks' slots are NOT their mirror rows",
                    when, (long long)kvram_steps_, rk->index, (long long)bad, (long long)checked);
        } else if (ri == 0) {
            RAD_INFO("kvram verify (%s, step %lld): rank 0 -- %lld resident blocks, every slot = its mirror rows", when,
                     (long long)kvram_steps_, (long long)checked);
        }
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
}

int Engine::kvram_step(int lane) {
    if (!kvram_.on()) return RAD_OK;
    /* tp8 loop D138 (reads only): this call's host time, summed for the stop line (the one-node KVRAM cost's host share) */
    struct HostNs {
        Engine* e;
        uint64_t t0 = rad_mono_ns();
        ~HostNs() {
            const int64_t d = (int64_t)(rad_mono_ns() - t0);
            e->kvram_host_ns_ += d;
            e->kvram_host_max_ns_ = std::max(e->kvram_host_max_ns_, d);
            ++e->kvram_host_n_;
        }
    } host_ns{ this };
    std::vector<KvramList> lists;
    const int rc = lsched().locked([&]() -> int {
        const StepPlan& plan = lsched().plan();
        std::vector<KvramEntry> es;
        es.reserve(plan.e.size());
        for (const StepEntry& e : plan.e) {
            KvramEntry k;
            k.seq = e.seq;
            k.prompt = e.is_prefill;
            k.rows = e.n_tokens;
            es.push_back(k);
        }
        return kvram_.plan_step(ranks_[0]->kv, es, &lists);
    });
    if (rc < 0) return rc;
    ++kvram_steps_;
    /* the follower applies the same records before its pass (pp_ck_apply kind 2): [2, group, words, 0, seq, words...] -- queued in
     * the order applied here, for the next frame SENT (tp8 loop D143: kvram_take_words); seq = this step's place in that order */
    if (pp_link_ && lane >= 0 && lane < RAD_PP_MAX_LANES) {
        KvramWords kw;
        kw.lane = lane;
        for (const KvramList& L : lists) {
            if (L.rec.empty()) continue;
            if (kw.w.empty()) kw.seq = ++kvram_seq_;
            kw.w.push_back(2);
            kw.w.push_back(L.g);
            kw.w.push_back((int32_t)L.rec.size());
            kw.w.push_back(0);
            kw.w.push_back((int32_t)(kw.seq & 0x7fffffff));
            kw.w.insert(kw.w.end(), L.rec.begin(), L.rec.end());
        }
        if (!kw.w.empty()) kvram_q_.push_back(std::move(kw));
    }
    RAD_TRY(kvram_apply_lists(lists));
    kvram_verify("leader");
    if (kvram_steps_ % 8192 == 0) RAD_INFO("kvram: %s", kvram_.stats_text().c_str());
    return RAD_OK;
}

/* tp8 loop D143: the records a frame of `lane` carries -- every step's not yet sent, in the order the leader applied them (a held
 * frame's own included when it was made before), so the follower's order is the leader's whatever order the frames go in.
 * RADIANCE_KVRAM_TEST_MUT=5: the order before (only `lane`'s own, which a held frame took when it was made). */
void Engine::kvram_take_words(int lane, std::vector<int32_t>* out) {
    const bool own_only = kvram_knobs().test_mut == 5;
    int64_t n = 0;
    for (auto it = kvram_q_.begin(); it != kvram_q_.end();) {
        if (own_only && it->lane != lane) {
            ++it;
            continue;
        }
        if (it->lane != lane) ++kvram_q_moved_;
        out->insert(out->end(), it->w.begin(), it->w.end());
        ++n;
        it = kvram_q_.erase(it);
    }
    if (n > 0) {
        ++kvram_q_frames_;
        kvram_q_steps_ += n;
    }
}

int Engine::kvram_apply_words(const int32_t* q, int32_t n) {
    std::vector<KvramList> lists;
    int32_t i = 0;
    while (i + 5 <= n) {
        const int32_t g = q[i + 1], nw = q[i + 2];
        if (q[i] != 2 || nw < 0 || (nw & 1) || (int64_t)i + 5 + nw > n) return RAD_E_STATE;
        KvramList L;
        L.g = g;
        L.rec.assign(q + i + 5, q + i + 5 + nw);
        lists.push_back(std::move(L));
        /* tp8 loop D143: the leader's order of the step these records are (0: a leader without the word) -- one applied after a
         * newer step's is out of the order the leader applied them in */
        if (const int64_t seq = q[i + 4]; seq > 0) {
            ++kvram_fol_lists_;
            if (seq < kvram_fol_seq_) {
                if (++kvram_fol_ooo_ <= 8)
                    RAD_WARN("kvram (follower): the records of the leader's KVRAM step %lld applied after those of its step %lld -- "
                             "out of the order the leader applied them in (tp8 loop D143)", (long long)seq, (long long)kvram_fol_seq_);
            } else {
                kvram_fol_seq_ = seq;
            }
        }
        i += 5 + nw;
    }
    if (i != n) return RAD_E_STATE;
    if (kvram_knobs().test_mut == 4) return RAD_OK;   /* tests: the follower ignores the leader's records (a negative control) */
    RAD_TRY(kvram_apply_lists(lists));
    ++kvram_steps_;
    kvram_verify("follower");
    return RAD_OK;
}

int Engine::kvram_slot_agree(int64_t* tokens) {
    if (!pp_link_) return RAD_OK;
    net::Facts f, theirs;
    f.add("kvram slot tokens", std::to_string(*tokens));
    std::string err;
    if (net::exchange(*pp_link_, net::kKvramCap, f, &theirs, pp_link_->opts().connect_ms, &err) < 0) {
        RAD_ERR("two-node pipeline: the KVRAM slot caches were not exchanged: %s", err.c_str());
        return RAD_E_IO;
    }
    const std::string* t = theirs.find("kvram slot tokens");
    char* end = nullptr;
    const long long peer = t ? std::strtoll(t->c_str(), &end, 10) : -2;
    if (!t || !end || *end || peer < -1) {
        pp_link_->fail("the peer's KVRAM slot cache is not a token count");
        return RAD_E_STATE;
    }
    const int64_t mine = *tokens;
    if (peer >= 0 && (*tokens < 0 || peer < *tokens)) *tokens = peer;
    RAD_INFO("two-node pipeline: KVRAM slot cache agreed at %lld tokens (this node %lld, the %s %lld): the leader's "
             "residency lists name the same slots on both", (long long)*tokens, (long long)mine,
             pp_leader() ? "follower" : "leader", peer);
    return RAD_OK;
}

}  /* namespace rad */
