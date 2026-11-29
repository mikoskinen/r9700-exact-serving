#!/bin/bash
# p3k-cells.sh NAME [CELLS...] (P3K 29.11.2026 = tp8/p3/kit/p3-cells.sh with s19's identity reference): the first start's cells on the
# running chain by the pair kit's quick-cell driver on gpu02 (~/gpu/ds41/tp8-s4/kit/mx4-qcell.sh: the same harness calls, files and readers
# as the s19 pair run's), the a1 reference = s19-prb0's ref-a1.jsonl (the KVIX image's own program on two nodes). TESTING.md order
# (decode before prefill, identity first and again after the load); the AgentX 32 arm is the coordinator's (agx-arms / run1.sh, handover 2)
# once these pass:
#   gs:a1            a1 vs s19's reference (20 probes)               -> IDENTICAL (rule A: every layer today's TP4 kernels, crossings carry bytes)
#   c16:3:c16 / c32:3:c32   mb c16 / c32, 3 gens                      -> tok/s, ms a decode step (owner c32 target 1,200 tok/s)
#   loadid32:l32     the probes beside 32 streams                     -> 20 / 20 IDENTICAL
#   gs:a1b           a1 again after the load                          -> IDENTICAL
#   colds under pp_cold_bg 2 (lever CDP; review F3), 16k / 64k / 130k twice each, then one 64k at pp_cold_bg 0 (the control)
#                                                                     -> texts identical to s19's colds; 130k vs the owner's 22,000 tok/s
NAME=${1:?NAME}; shift
DEF='gs:a1 c16:3:c16 c32:3:c32 loadid32:l32 gs:a1b sw:cdp2:{"pp_cold_bg":2} cold16000:c16k cold16000:c16kb cold64000:c64k cold64000:c64kb cold130000:c130k cold130000:c130kb sw:cdp0:{"pp_cold_bg":0} cold64000:c64k-cdp0'
CELLS=${*:-$DEF}
Q=""; for c in $CELLS; do Q="$Q $(printf %q "$c")"; done
if [ "${DRYRUN:-0}" = 1 ]; then echo "DRYRUN would run on gpu02: REFA1=~/gpu/ds41/exl3-test/runs/xdsm/tp8loop/s19-prb0/ref-a1.jsonl bash ~/gpu/ds41/tp8-s4/kit/mx4-qcell.sh $NAME $Q"; exit 0; fi
ssh -n gpu02 "REFA1=~/gpu/ds41/exl3-test/runs/xdsm/tp8loop/s19-prb0/ref-a1.jsonl bash ~/gpu/ds41/tp8-s4/kit/mx4-qcell.sh $NAME $Q"
