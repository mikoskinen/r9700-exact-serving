/* hshare.h -- Qwen KV-capacity steps L3c / L3d, lever HSHARE (RADIANCE_FN4_KVS_HSHARE=<bits>, kvstream/plan.h; qwen-cstruct LOG
 * [KV-L3c]): pinned host copies that hold the same bytes on several ranks, pinned once and shared by those ranks.
 *
 *   L3c (bit 1): a streamed group's host mirror (kvstream/mirror.h). At TP4 the attention's two KV heads are replicated over
 *        rank pairs (arch/common/rad_arch.h geom_from: kv_off = (rank / (world / n_head_kv)) * head_dim; ranks 0-1 take the
 *        k / v rows [0, 256), ranks 2-3 [256, 512)). A pair computes its head's K and V op for op from the same input codes (the
 *        block input is all-gathered or all-reduced: every rank the same bytes, the exact wire folds in ascending rank order),
 *        the same weight rows and scale planes, the same per-head norm (replicated), the same rotary positions (the batch's)
 *        and the store's constant E4M3 scales, so both ranks write the same bytes to the same mirror rows -- the
 *        qwen-cstruct host test host/l3c/mxf_pairkv_test.cpp checks it on the served plugin by a data-flow over every rank's
 *        recorded passes. The ranks of a pair read the mirror of the pair's LOWEST rank.
 *   L3d (bit 2): lever BKS's host copy of the dense-read block keys (kvstream/bks.h). The block-key projection (qsa_qk) and its
 *        norm are replicated (RAD_SHARD_NONE) and read the same input codes, so every rank holds the same keys: one copy, rank
 *        0's.
 *
 * Why sharing is exact (rule A). Each rank still issues today's writes and reads, only the address of a shared row is another
 * rank's allocation:
 *   (1) identical writes: every rank that writes a shared row writes the bytes every other sharer writes there (the premise
 *       above), so the row's content after any interleaving of those writes is that value;
 *   (2) own-order reads: every read of a shared row -- the ring resolve (after the layer's store in the reading rank's own
 *       stream), the prefill stage's / CST's / KVSC's copies (their copied rows of the pass's own tokens are overwritten by the
 *       rank's own identity store before its attention reads them; history rows were written by both ranks in earlier
 *       passes), lever BKS's loads (after the rank's own write-back of the block, stream-ordered on its compute stream), the
 *       F79 byte compare (RADIANCE_PREFIX_UNREST=2: blocks published by collected steps) -- follows the reading rank's own
 *       write of that row's current bytes, so what it reads is what it wrote;
 *   (3) a row's bytes change (a freed block id handed to another sequence, a rolled-back draft position rewritten, a BKS id
 *       written back with a new tenant's keys) only in a LATER pass than every access to the old bytes, and every pass has an
 *       all-reduce after its last KV access on every rank: a rank's access to the old bytes, its all-reduce contribution, the
 *       other rank's completion of that all-reduce and that rank's next pass are in happens-before order (system-scope
 *       release / acquire of the collective's flags; the pinned range is fine-grained host memory every card maps), so no
 *       rank's old-bytes access overlaps another rank's new-bytes write and no stale write lands after a newer one.
 * Readers that would break (2) are refused, not ordered: none exists in the served path (kvstream/bringup's list in the LOG).
 *
 * The decision (kvhshare_plan) reads the ranks' declarations: the k / v projections' and norms' weight spans must be equal
 * within each sharing group and differ between groups (the head mapping above is the plugin's, checked, not assumed), and the
 * block-key projection's weights must be replicated on every rank. */
#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace rad {

class Program;

struct KVHSharePlan {
    std::vector<int> mirror_owner;    /* by rank: the rank whose streamed-group mirrors it reads (itself: its own) */
    std::vector<int> bks_owner;       /* by rank: the rank whose lever BKS host copy it reads (itself: its own) */
    int     mirror_borrowers = 0;     /* ranks reading another rank's mirror */
    int     bks_borrowers = 0;
    int64_t kv_weights_checked = 0;   /* k / v / k-norm weights compared between sharers */
    int64_t bkey_weights_checked = 0; /* block-key projection weights found replicated */
    std::string mirror_why, bks_why;  /* a requested part refused: why (empty = granted, or not asked) */
};

/* L3c's head mapping (rad_arch.h geom_from): with world > n_head_kv (a multiple) ranks [h * per, (h + 1) * per), per = world /
 * n_head_kv, hold KV head h; the lowest rank of the run owns its mirror. Every other world: the rank itself. */
int kvhshare_mirror_owner(int rank, int world, int64_t n_head_kv);

/* Tests: break one rule (0 none; 1 every rank reads rank 0's mirror -- a share across different head spans; 2 the k / v span
 * check skipped). A mutation the byte model or the start check does not catch is a missing test. */
std::atomic<int>& kvhshare_test_mutation();

/* The share for `bits` (kvstream_hshare()) over the ranks' programs (rank i = progs[i]). `streams`: a KV group streams (L3c has
 * a mirror to share); `bks`: lever BKS carves a host copy (L3d has one); `arch_plugin`: the architecture plugin the loader
 * selected (its declared name; lever BKS's gate, kvstream/bks_gate.h: plugin qwen4exp_fp8 for model arch qwen4exp). A part
 * refused leaves that part's owners = the ranks themselves and says why. */
KVHSharePlan kvhshare_plan(const std::vector<const Program*>& progs, int bits, bool streams, bool bks,
                           const std::string& arch_plugin);

}  /* namespace rad */
