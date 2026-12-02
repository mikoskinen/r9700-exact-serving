/* idcap.h -- Qwen KV-capacity step L3g, lever IDCAP (RADIANCE_FN4_KVS_IDCAP=1, kvstream/plan.h; qwen-cstruct LOG [KV-IDCAP]):
 * the streamed group's id space is RADIANCE_FN4_KVS_CTX / block_size also above max_seqs x max_ctx. The sizing is
 * kv_context_blocks' alone (plan.h); this is the start's check that every consumer took it:
 *
 *   - the streamed group's plan (the allocator's free list, refcounts, the prefix cache's pool) and its host mirror / ring
 *     residency maps (the RadKVStream view: host_layer_stride, host_bytes);
 *   - every dense-read sibling (kv_qsa_bkey: its free list, and with lever BKS its id space and host copy);
 *   - every kv_resolve the architecture declared for the group: its `blocks` (libr4d's resolve resolves ids below it and
 *     clears the residency map of evicted ids below it; an id at or above it stays a raw id in the selection and its map entry
 *     stale -- wrong reads), in the op's base and in every band's resolved geometry (the kernel's RadArgs). The builder lifts
 *     the plugin's declared value (today's rule) to the carve's (kvstream_idcap_resolve_blocks).
 *
 * Exactness (rule A): a block's bytes stay at its id (mirror row id, BKS host row id / its slot); the kernels address ids with
 * 64-bit byte offsets (kv_store_streamed, the fused store, kv_resolve's copy: (size_t)id x row bytes) and 32-bit ids (int32
 * tables, flat slots id x block_size + offset < 2^31), so ids above today's cap read and write their own rows. */
#pragma once
#include "mem/kv.h"

#include <cstdint>

namespace rad {

struct Program;

/* What one rank's check saw. */
struct KVIdcapFacts {
    int64_t id_blocks = 0;     /* the streamed group's id space (blocks) */
    int64_t cap_blocks = 0;    /* today's: the max_seqs contexts, at most the budget */
    int64_t resolves = 0;      /* kv_resolve declarations of the group, at id_blocks */
    int64_t siblings = 0;      /* dense-read siblings at id_blocks */
    int64_t bks_copies = 0;    /* of them with a lever BKS host copy over id_blocks */
};

/* The builder's lift (Builder::decl_op, lever on): the `blocks` a kv_resolve declaration stating `block_bytes` (one layer's
 * block bytes) and `declared` carries -- the lifted id space (kvstream_idcap_resolve_blocks) of the paged full group of those
 * layer bytes (Builder::kv_layer_bytes' rule, its block size known: the plugin asked it before declaring the resolve) when
 * `declared` is today's rule for it; `declared` otherwise (another rule, no such group, the lever not engaged). */
int64_t kvstream_idcap_decl_blocks(const std::vector<KVGroupInfo>& groups, int64_t declared, int64_t block_bytes,
                                   int64_t max_ctx, int64_t max_seqs);

/* One rank: null when every consumer of the streamed `group`'s id space holds the lifted id space (the lever engaged), else
 * the reason (the start refuses it by name). */
const char* kvstream_idcap_check(const Program& prog, const KVManager& kv, int32_t group, int64_t max_ctx, int64_t max_seqs,
                                 KVIdcapFacts* out);

}  /* namespace rad */
