## READY (KVS lever PSR, 29.11.2026) -- cards none yet; for the coordinator after the owner releases gpu02 / gpu03

What: lever PSR (RADIANCE_KVRAM_PSR=1, both nodes) + RADIANCE_KVRAM_SLOT_TOKENS 3,145,728 -> 1,081,344 on the s19 configuration:
the latent slot cache serves prompt steps only, decode rows read the rest from the host mirror in place (LEDGER.md sections 2-3).
Own quantity: -1.107 GiB of KV a card on both nodes (latent slots 1,728 -> 594 MiB; pool leader 3.60 -> 2.49 GiB, follower 3.25 ->
2.14 GiB) that goes to the experts (A on the s19 / s20 carve rows). Exact by construction; host tests in STATE.md.

Image: radiance-local:ds41-kvs-psr-27f82e2f = ONE layer FROM radiance-local:ds41-dev-kvix-b9edb704 (on both nodes) with bin/radiance
fcad301a (ds41-kvs-psr 27f82e2f, stripped); libr4d 402f0bc5 / deepseek41.so 0ac1b995 stay the base's. Context ~/gpu/ds41/tp8/dev1129/kvs/ctx
(Dockerfile 06b29851, provenance 32a7fde1).
Kit (~/gpu/ds41/tp8/dev1129/kvs/kit): ship-kvs.sh 789b1912, mk-env-psr.sh 29eb0851, dryrun-kvs.sh 15a7fa25 (workstation DRYRUN PASS,
host/dryrun2.out), dgkvs.sh 764e3224 (host declares).

Steps (machines released; the s19 runner and switch file as in the handover):
1. From the workstation, one node at a time: `bash ~/gpu/ds41/tp8/dev1129/kvs/kit/ship-kvs.sh gpu02` then `... gpu03` (one zstd stream at
   20 MB/s; refuses without the base or with the tag present). Readback must print bin/radiance fcad301a, libr4d.so 402f0bc5,
   deepseek41.so 0ac1b995.
2. Copy kit/mk-env-psr.sh into ~/gpu/ds41/tp8-s4/kit/ on both nodes and run there:
   `cd ~/gpu/ds41/tp8-s4/kit && bash mk-env-psr.sh env-s19-prb0.sh env-s25-psr.sh` (reads that node's image id; the diff vs s19 must be
   the DRYRUN's 8 words: IMG, IMGID, the two KVRAM_SLOT_TOKENS entries, RADIANCE_KVRAM_PSR=1 in PPENV, env RADIANCE_KVRAM_PSR in ALLOWDIFF).
3. ONE AgentX arm, s19's method (20 min, 32 sessions, full set): `run1.sh s25-psr env-s25-psr.sh '{"pp_prb_x":0}'`.
4. Read (both nodes' engine logs + the client export), against s19-prb0 (206.5 tok/s, 473 requests, ITL 93.5 ms, TTFT p50 / p90
   1.91 / 16.55 s; repeat s21 189.1 = the noise width):
   - own quantity first: the start lines 'vram split ... weights X GiB (experts Y GiB), KV cache Z GiB' (want experts ~21.0 vs 19.95 GiB,
     kv 2.49 / 2.14 vs 3.60 / 3.25 GiB) and 'kvram: ... decode promotions off (lever PSR ...'; the 'live' lines' experts resident % vs s19's 60-66 %;
   - the leader's 'kvram at the stop' line: 'prompt blocks left in place' (want 0), the PSR part -- largest step's mandatory need, steps
     past a group's slots (want 0), the need histogram (512k / 1M / 1.5M / 2M / 3M), victims done / prefilling, KVIX slots pinned at most
     (of 12,582,912: sizes the strict cache next); decode rows on a sequence not wholly resident (~100 % expected); promoted GiB a rank vs
     s19's 68.32;
   - then client tok/s, requests, ITL, TTFT p50 / p90.
5. Fallback (only if step 4 shows steps past the slots or prompt blocks left in place > 0): the same arm with
   `bash mk-env-psr.sh env-s19-prb0.sh env-s26-psr15.sh 1572864` (-0.844 GiB a card instead of -1.107).
Unset RADIANCE_KVRAM_PSR = the base program (host declares equal); removing the image: `docker rmi radiance-local:ds41-kvs-psr-27f82e2f`.
