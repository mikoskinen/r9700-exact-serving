# KVS track: KV-shaped VRAM a card at the s19 setting, who reads it, and the lever (29.11.2026)

Marks: [M] measured (s19-prb0 start / stop lines, copied read-only to kvs/logs/), [R] read from code at the base
(b9edb704 + 64fac292 / libr4d 659c2ba1 / deepseek41 69d5916c), [A] arithmetic on those.
s19 = env-s19-prb0.sh: KV_TOKENS 12,582,912, KVRAM_SLOT_TOKENS 3,145,728, KVIX_SLOT_TOKENS 8,388,608, IDXKEY mxfp4, LATENT nvfp4,
STEP_BT_TOKENS 1,048,576, PP_WIN_STEPS 4, --max-model-len 1,048,576; result 206.5 tok/s client, experts 19.95 GiB a leader card.

## 1. The ledger a card [M, the 'kv:' table of each node's start log; id space 15,309,824 tokens on both nodes]

| item (group) | leader | follower | geometry | read every decode step by | read every prompt step by |
|---|---|---|---|---|---|
| latent slot cache r2 (kv_compressed_r2) | 864.00 MiB | 864.00 MiB | 1,572,864 slots x 576 B (2 layers x 288 B nvfp4, block 2 tok) | latent_gather (decode band, <= 64-row pieces): a sequence's selected entries once a gather, resident ones from the slot, the rest from the mirror in place [R] | latent_unpack (DKV-U plan: newest 16 x T entries, once a kv source) + the WMMA tiles per row and layer for the older selections -> the sequence must be resident (mandatory) [R] |
| latent slot cache r1 (kv_compressed_r1) | 864.00 MiB | 864.00 MiB | 3,145,728 slots x 288 B (1 layer, block 1 tok) | as above | as above |
| index-key slot cache r2 (kv_index_r2, KVIX strict) | 640.00 MiB | 320.00 MiB | 4,194,304 slots x 160 B leader (2 layers) / 80 B follower (1 layer) | index_score: every key of the history, every row (strict class: wholly resident) | the same, every prompt row |
| index-key slot cache r1 (kv_index_r1, KVIX strict) | 640.00 MiB | 640.00 MiB | 8,388,608 slots x 80 B | as above | as above |
| residency maps (4 groups) | 175.20 MiB | 175.20 MiB | int32 a block: 2 x 29.20 (r2, 7,654,912 blocks) + 2 x 58.40 (r1, 15,309,824) | one 4-B load an entry read | the same |
| kv_window (trunk) | 435.00 MiB | 456.75 MiB | 1,392 blocks x 320 / 336 KiB (20 / 21 layers x 16 tok x 1 KiB bf16): 32 windows x 10 blocks + 4 steps' tokens (PP_WIN_STEPS) | every layer, the last 128 tokens | the chunk's window |
| kv_dspark (drafter window) | 65.25 MiB | 0 (zero group) | 1,392 blocks x 48 KiB (3 layers) | every drafting step | -- |
| kv_comp_tail_r2 (compressor tails) | 3.50 MiB | 3.50 MiB | 64 slots x 56 KiB | the compressing layers | the same |
| kv_engram_tokens | 1 KiB | 2 KiB | 32 slots | Engram layer | the same |
| **KV pool total** | **3,686.95 MiB = 3.60 GiB** | **3,323.45 MiB = 3.25 GiB** | log: 'kv cache 3.60 GiB' / '3.25 GiB' | | |
| (outside the pool) step staging, block tables | 950.89 MiB | 817.15 MiB | prb's area (STEP_BT_TOKENS) | | |
| (host) latent + index mirrors | 41.98 GiB pinned a node (10.49 GiB a rank) | | the whole id space, every block | | |

Shares of the leader's pool: latent slots 1,728 MiB (46.9 %), index slots 1,280 MiB (34.7 %), windows 500 MiB (13.6 %),
maps 175 MiB (4.8 %). **The largest item is the latent slot cache.**

What the s19 stop line says it did [M]: 16,407 steps; promoted 184,393,084 blocks (68.32 GiB a rank), evictions 796 sequences,
orphaned 60,185,353; prompt blocks left in place 0; decode rows 447,008, of them 169,149 (37.8 %) on a sequence not wholly resident;
latent slots 4,718,592 blocks all held. KVIX: 12,582,912 slots, 12,561,756 held, **4,333,481 pinned** by live sequences at the stop
(~2.89 M tokens), 0 unpinned for room, 0 rows not wholly resident. Step thread's KVRAM work mean 817 us, longest 160 ms.

## 2. Why the latent cache is the one to shrink, and how far

- **Decode does not need it.** Decode rows run in the decode band (BI_DBAND 2: scalar decode kernels in <= 64-row pieces, never the
  WMMA forms), whose latent reads go through latent_gather (NVGATHER 48, DKV_GPIECE 2): each (row, selection) once a gather, TDD sharing a
  sequence's rows; a non-resident block is read from the host mirror in place (ds_centry), the same bytes [R]. Bytes in place a c32 lane
  step if every row is host-read: ~16 sequences x 512 selections x 288 B x ~5.3 gathers a pass (s19 leader's DKV line [M]: 60 gathers
  served 204 attentions of 18 compressing layers) = ~12.5 MB a rank [A]; KVRAM DESIGN's Xeon bench (PCIe 3.0, libr4d's kernel word for
  word): 16-row 4-gather all-host 1,336.6 us vs 68.0 us resident; scaled to 5.3 gathers and by the DMA ratio 2.05 for gpu02 / gpu03 Gen4:
  **~+0.85 ms a lane step** [A] = ~0.4 % of a ~216 ms c32 step (START 34) and ~0.5 % of the host-read MB a c32 step (2,503 MB,
  START 29). s19 already ran 37.8 % of its decode rows this way, so PSR adds ~0.5 ms of it.
- **Prompt steps need it, but only for their own step.** A prompt pass reads its sequence's whole history (DKV-U's plan covers the newest
  16 x T entries; older selections are read per row and layer by the WMMA tiles: in place that would be ~604 MB a layer a 4,096-row
  chunk) -> the existing rule makes the step's prompt sequences wholly resident before the pass [R]. Every lane issues on the rank's one
  compute stream and every residency change is an apply on it before the pass [R, DESIGN 1], so a later step may evict an earlier
  step's sequences: the cache's floor is ONE step's prompt sequences, not the sessions' working set.
- **The index keys stay.** index_score reads every key of the history every row: ~30 MB a 188k-token sequence a rank a row -> in place
  would be seconds a step [A]; the strict class is right. Its cache beyond the pinned need (4.33 M of 12.58 M blocks pinned at the stop)
  is a resume cache whose refill is cheap (160 B a token: a 200k session ~32 MB once, ~2 ms) -- a later knob arm (KVIX 6,291,456 =
  -0.31 GiB), not this round: a short strict cache unpins live sequences and its rows left in place are the expensive case.
- **Windows:** lever KVWIN (fp8 window) would halve kv_window, but START 29 vs 30 showed 'KVWIN alone changed START 29's texts' ->
  not exact on the cards; not taken. PP_WIN_STEPS 4 (325 MiB of the window pool for 4 steps' tokens) is a lane-layout knob (p3k / prb).

## 3. The lever: PSR (prompt-step residency), RADIANCE_KVRAM_PSR=1 + RADIANCE_KVRAM_SLOT_TOKENS=N

Branch ds41-kvs-psr 7af74772 + d801017b (the need histogram) + 27f82e2f (the KVIX pinned-max stat); core only, libr4d and deepseek41.so
unchanged; image candidate radiance-local:ds41-kvs-psr-27f82e2f (bin fcad301a). Under PSR the leader's residency manager (residency.cpp):
1. makes a step's prompt sequences wholly resident (unchanged rule, unchanged walks);
2. promotes NO decode sequence (step 5 skipped: no tail batches, no DEC_MB budget) -- decode rows read the rest in place, as 37.8 % do today;
3. ranks victims after the orphans: sequences whose prompt is done (last step a decode step) first, a sequence still prefilling only when no
   other is left (evicting it costs a whole-history re-promotion at its next chunk), then not-in-step, then least recently stepped;
4. reports, at the stop: the largest step's mandatory need (tokens), steps whose need passed a group's slots, steps whose need passed
   512k / 1M / 1.5M / 2M / 3M tokens, victims by class, decode walks not taken, the most KVIX slots pinned at once. The follower applies the leader's records as before (nothing new crosses the link).
Exact by construction: only which copy a reader takes (slot or mirror) and when blocks are copied change; both hold the same bytes
(write-through + promotion copies, stream-ordered applies); no op, form, reduction or batch shape moves.

**VRAM a card at the s19 setting [A on the M carve rows: slot bytes = slot tokens x 576 B on both nodes; s19 -> s20 (+3,145,728 slot
tokens) measured kv 3.60 -> 5.29 GiB (+1.69 GiB = exactly 3,145,728 x 576 B) and experts 19.95 -> 18.10 GiB]:**

| RADIANCE_KVRAM_SLOT_TOKENS | latent slots a card | KV pool leader / follower | freed a card | freed over the 8 cards |
|---|---|---|---|---|
| 3,145,728 (s19, in use now) | 1,728.0 MiB | 3.60 / 3.25 GiB | -- | -- |
| **1,081,344 (PSR arm s25: MML 1,048,576 + 32,768)** | **594.0 MiB** | **2.49 / 2.14 GiB** | **1,134.0 MiB = 1.107 GiB** | **8.86 GiB** |
| 1,572,864 (fallback arm s26) | 864.0 MiB | 2.76 / 2.40 GiB | 864.0 MiB = 0.844 GiB | 6.75 GiB |

Host declares (kit/dgkvs.sh, the PSR bin fcad301a with KVIX's libr4d / deepseek41.so): PSR unset and set (+ SLOT 1,081,344) leader af964c7c,
follower 1ccef84b = KVIX's published declares (the graphs do not move). The carve itself is the base's code path at a smaller slot
count (kvram_test kvram_carve_* / kvix_carve_* cover it).

Risks the card run reads: (a) a step whose prompt sequences pass the cache leaves the rest in place -- exact, slow (the stop line's
'prompt blocks left in place' and PSR 'past a group's slots'); 1,081,344 holds any one sequence up to --max-model-len, two long prompts in
one step can pass it (then arm s26); (b) more whole-history promotions on follow-up turns whose prefix was evicted (s19: 68.32 GiB a rank
over the run; if every one of s19's 473 requests (mean prompt 113,655 tokens) re-promoted: ~31 GB a rank over 1,200 s = ~26 MB/s,
~0.1 % of a Gen4 link [A]); (c) the decode in-place reads (~+0.85 ms a c32 lane step all host-read, ~+0.5 ms over s19 [A]).
PSR's own stop-line counters (and the RADIANCE_KVRAM_VERIFY / KV-copy checks of the base) read all three.

Prize [A, handover 'each GiB of experts ~ +16 % on AgentX']: +1.107 GiB experts a card -> roughly s19's 206.5 tok/s x 1.16^1.1 =
~243 tok/s if the rule holds at this point (to be read on the cards; s21's repeat 189.1 is the noise width).

## 4. Next items, each gated on the s25 card reading (not built)

| item | what it would free / fix | build only if s25 shows |
|---|---|---|
| per-source transient staging for prompt steps (one kv source's history at a time in a pass, instead of every latent stripe of the step's sequences at once) | the remaining 594 MiB latent floor -> ~300 MiB (288 B of 576 B a token at a time) | the PSR part's 'steps whose need passed 1M' > 0 often, or 'past a group's slots' > 0 (one step's need, not one sequence, binds) |
| decode hot set (DESIGN option D: selection-driven slot fill from the gather's misses) | the decode in-place reads (~+0.85 ms a c32 lane step all host-read, A) | the decode lane step p50 at matched rows > ~2 % above s19's with ~100 % of decode rows host-read |
| KVIX strict cache at the live need (e.g. 6,291,456 = -320 MiB leader / -240 MiB follower) + a max-pinned stat | resume cache only (a 200k session's keys refill in ~2 ms) | s25's 'KVIX ... pinned' stays well under the slots; first a stat-only max-pinned counter (the stop line shows only the last value) |
| a step-composition guard (no BG / MIXED step whose prompt sequences pass the latent cache) | the 'prompt blocks left in place' cliff at small caches | 'prompt blocks left in place' > 0 at 1,081,344; scheduler code: coordinate with prb / p3k first |
