#!/bin/bash
# p3-cells.sh NAME [CELLS...] (P3 build 26.11.2026): the first start's cells on the running chain, by the pair kit's quick-cell driver
# on gpu02 (~/gpu/ds41/tp8-s4/kit/mx4-qcell.sh: the same harness calls, files and readers as START 34's), the a1 reference = START 34's
# (mx34-xo2/ref-a1.jsonl = 35b05c4b). Default list, in TESTING.md's order (decode blocks before prefill, identity first and again
# after the load):
#   gs:a1        a1 vs the split reference 35b05c4b (20 probes)            -> IDENTICAL (rule A)
#   c16:3:c16    mb c16, 3 gens                                            -> tok/s, ms a decode step; START 34 352.5 / 343.1, START 39 346.1
#   c32:3:c32    mb c32, 3 gens                                            -> owner target 1,200 tok/s; START 34 388.2, START 39 376.5
#   loadid32:l32 the probes beside 32 streams of load                      -> 20 / 20 IDENTICAL vs 35b05c4b
#   gs:a1b       a1 again after the load                                   -> IDENTICAL
#   cold16000:c16k, cold16000:c16kb, cold64000:c64k, cold64000:c64kb, cold130000:c130k, cold130000:c130kb (each twice)
#                cold prompts after a prefix reset (deepq, 64 out)         -> 16k 29099ff3, 64k 07145608, 130k af79d11e (text hashes);
#                                                                             tok/s vs PRICING 6b (64k 20.5-22.2k) and the owner's 130k
#                                                                             target 22,000 tok/s (<= 5.96 s)
#   P3 round 2 (review F3): the colds run under fn4 pp_cold_bg 2 (lever CDP, exact: a lone cold prompt lends its chunks to the 2 BG
#   lanes too = 5 chunks in flight; the looped chain's lane round trip is ~4.5 stage passes, so 3 chunk lanes leave the bound stage
#   idle), then one cold 64k under pp_cold_bg 0 (START 34's, 3 chunk lanes) as its control; texts identical in both.
# Then: bash p3-read.sh NAME all (per-stage busy share, lane step by stage, drafter ms, PF layers ms a 1k rows by stage).
NAME=${1:?NAME}; shift
DEF='gs:a1 c16:3:c16 c32:3:c32 loadid32:l32 gs:a1b sw:cdp2:{"pp_cold_bg":2} cold16000:c16k cold16000:c16kb cold64000:c64k cold64000:c64kb cold130000:c130k cold130000:c130kb sw:cdp0:{"pp_cold_bg":0} cold64000:c64k-cdp0'
CELLS=${*:-$DEF}
Q=""; for c in $CELLS; do Q="$Q $(printf %q "$c")"; done   # each cell quoted for the node's shell (the switch cells' JSON)
ssh -n gpu02 "REFA1=~/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx34-xo2/ref-a1.jsonl bash ~/gpu/ds41/tp8-s4/kit/mx4-qcell.sh $NAME $Q"
