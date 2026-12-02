/* hshare.cpp -- see hshare.h, which states why a shared host copy reads today's bytes and what the start checks. */
#include "kvstream/hshare.h"

#include "kvstream/bks_gate.h"
#include "rad_core.h"

#include <cstring>
#include <map>

namespace rad {

std::atomic<int>& kvhshare_test_mutation() {
    static std::atomic<int> m{0};
    return m;
}

int kvhshare_mirror_owner(int rank, int world, int64_t n_head_kv) {
    if (kvhshare_test_mutation().load(std::memory_order_relaxed) == 1) return 0;
    if (rank < 0 || world <= 1 || n_head_kv <= 0 || world <= n_head_kv || world % n_head_kv != 0) return rank;
    const int per = (int)(world / n_head_kv);
    return (rank / per) * per;
}

namespace {

/* The weights the K / V a rank stores come from: the attention's k and v projections (their weight and scale planes) and the
 * k norm -- "blk.<l>.attn_k.*", "blk.<l>.attn_k_norm.*", "blk.<l>.attn_v.*" (qwen4exp_fp8; the MTP head is layer 48). */
bool kv_weight(const std::string& n) {
    return n.find(".attn_k.") != std::string::npos || n.find(".attn_k_norm.") != std::string::npos ||
           n.find(".attn_v.") != std::string::npos;
}
/* The block keys' weights: the indexer's key projection (its weight and scale planes) and the key norm. */
bool bkey_weight(const std::string& n) {
    return n.find(".qsa_qk.") != std::string::npos || n.find(".qsa_k_norm.") != std::string::npos;
}

/* The slice of the checkpoint a rank's weight takes: replicated, or its uneven span(s), or the even shard of `rank`. */
std::string slice_of(const WeightInfo& w, int rank) {
    if (w.decl.shard == RAD_SHARD_NONE) return "none";
    std::string s = "shard" + std::to_string(w.decl.shard);
    if (w.n_part_spans > 0) {
        for (int i = 0; i < w.n_part_spans; ++i)
            s += " [" + std::to_string(w.part_lo[i]) + "," + std::to_string(w.part_hi[i]) + ")/" + std::to_string(w.part_total[i]);
        return s;
    }
    if (w.shard_hi > 0) return s + " [" + std::to_string(w.shard_lo) + "," + std::to_string(w.shard_hi) + ")";
    return s + " even#" + std::to_string(rank);   /* each rank its own share */
}

std::map<std::string, const WeightInfo*> named(const Program& p, bool (*pick)(const std::string&)) {
    std::map<std::string, const WeightInfo*> m;
    for (size_t i = 1; i < p.weights.size(); ++i)
        if (pick(p.weights[i].name)) m[p.weights[i].name] = &p.weights[i];
    return m;
}

}  /* namespace */

KVHSharePlan kvhshare_plan(const std::vector<const Program*>& progs, int bits, bool streams, bool bks,
                           const std::string& arch_plugin) {
    KVHSharePlan out;
    const int world = (int)progs.size();
    out.mirror_owner.resize((size_t)world);
    out.bks_owner.resize((size_t)world);
    for (int r = 0; r < world; ++r) out.mirror_owner[(size_t)r] = out.bks_owner[(size_t)r] = r;
    const int mut = kvhshare_test_mutation().load(std::memory_order_relaxed);
    const char* common = nullptr;
    if (world < 2) common = "one rank: nothing to share";
    for (const Program* p : progs) if (!p) common = "a rank has no program";
    /* the premise (hshare.h) was established for this plugin's attention and indexer blocks: the plugin the loader selected
     * and the model arch it was selected for (lever BKS's gate, kvstream/bks_gate.h) */
    std::string arch_why;
    if (!common && !bks_arch_ok(progs[0]->meta.arch_id, arch_plugin)) {
        arch_why = std::string("only the architecture plugin 'qwen4exp_fp8' (model arch 'qwen4exp') is known to write the same K / V "
                               "on a head's ranks and the same block keys on every rank; this start has model arch '") +
                   (progs[0]->meta.arch_id ? progs[0]->meta.arch_id : "(none)") + "' and plugin '" + arch_plugin + "'";
        common = arch_why.c_str();
    }

    if (bits & 1) {
        std::string why;
        if (common) why = common;
        else if (!streams) why = "no KV group streams (--kv-resident / RADIANCE_FN4_KVS_CTX): there is no host mirror";
        else {
            const int64_t nkv = progs[0]->meta.n_head_kv;
            std::vector<int> own((size_t)world);
            for (int r = 0; r < world; ++r) own[(size_t)r] = kvhshare_mirror_owner(r, world, nkv);
            bool any = false;
            for (int r = 0; r < world; ++r) any |= own[(size_t)r] != r;
            if (!any)
                why = "every rank holds a KV head of its own (world " + std::to_string(world) + ", " + std::to_string(nkv) +
                      " KV heads): no two ranks hold the same mirror";
            /* the plugin's spans: equal inside a group (the same K / V), different between groups (another head) */
            std::vector<std::map<std::string, const WeightInfo*>> kw((size_t)world);
            for (int r = 0; r < world && why.empty(); ++r) kw[(size_t)r] = named(*progs[(size_t)r], kv_weight);
            if (why.empty() && kw[0].empty()) why = "rank 0 declares no k / v projection weights (blk.<l>.attn_k / attn_v)";
            for (int r = 0; r < world && why.empty(); ++r) {
                if (kw[(size_t)r].size() != kw[0].size()) {
                    why = "rank " + std::to_string(r) + " declares " + std::to_string(kw[(size_t)r].size()) +
                          " k / v weights, rank 0 " + std::to_string(kw[0].size());
                    break;
                }
                for (int q = 0; q < r && why.empty(); ++q) {
                    const bool same_group = own[(size_t)r] == own[(size_t)q];
                    int64_t differ = 0;
                    for (const auto& [n, w] : kw[(size_t)r]) {
                        auto it = kw[(size_t)q].find(n);
                        if (it == kw[(size_t)q].end()) {
                            why = "rank " + std::to_string(r) + " declares '" + n + "', rank " + std::to_string(q) + " does not";
                            break;
                        }
                        const std::string a = slice_of(*w, r), b = slice_of(*it->second, q);
                        if (a != b) ++differ;
                        if (same_group && a != b && mut != 2) {
                            why = "ranks " + std::to_string(q) + " and " + std::to_string(r) + " would share a mirror but take "
                                  "different slices of '" + n + "' (" + b + " vs " + a + "): not the same K / V";
                            break;
                        }
                        if (same_group) ++out.kv_weights_checked;
                    }
                    if (why.empty() && !same_group && differ == 0 && mut != 2)
                        why = "ranks " + std::to_string(q) + " and " + std::to_string(r) + " take the same k / v slices but the "
                              "head mapping puts them in different groups: the plugin's mapping is not geom_from's";
                }
            }
            if (why.empty()) {
                out.mirror_owner = own;
                for (int r = 0; r < world; ++r) out.mirror_borrowers += own[(size_t)r] != r ? 1 : 0;
            }
        }
        out.mirror_why = why;
    }

    if (bits & 2) {
        std::string why;
        if (common) why = common;
        else if (!bks) why = "lever BKS (RADIANCE_FN4_KVS_BKS) keeps no host copy of the block keys: nothing to share";
        else {
            for (int r = 0; r < world && why.empty(); ++r) {
                const auto bw = named(*progs[(size_t)r], bkey_weight);
                if (bw.empty()) { why = "rank " + std::to_string(r) + " declares no block-key projection (blk.<l>.qsa_qk)"; break; }
                for (const auto& [n, w] : bw) {
                    if (w->decl.shard != RAD_SHARD_NONE) {
                        why = "rank " + std::to_string(r) + "'s '" + n + "' is sharded (" + slice_of(*w, r) +
                              "): the block keys would differ between ranks";
                        break;
                    }
                    if (r == 0) ++out.bkey_weights_checked;
                }
            }
            if (why.empty()) {
                for (int r = 0; r < world; ++r) out.bks_owner[(size_t)r] = 0;
                out.bks_borrowers = world - 1;
            }
        }
        out.bks_why = why;
    }
    return out;
}

}  /* namespace rad */
