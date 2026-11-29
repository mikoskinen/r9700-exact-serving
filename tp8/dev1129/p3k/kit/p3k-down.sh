#!/bin/bash
# p3k-down.sh NAME (P3K 29.11. = tp8/p3/kit/p3-down.sh with its paths): stops the chain -- the leader first (its clean stop stops both stages cleanly), then whatever is left;
# keeps the logs (the node dirs' engine-sK.log.gz, copied to the workstation's kit/runs/NAME/). Never touches power / fans / OD.
NAME=${1:?NAME}; K=$(cd "$(dirname "$0")" && pwd); L=$K/runs/$NAME; mkdir -p $L
ssh -n gpu02 "bash gpu/ds41/tp8/p3kkit/p3k-stage.sh down 0"
sleep 20
ssh -n gpu03 "bash gpu/ds41/tp8/p3kkit/p3k-stage.sh down 1; bash gpu/ds41/tp8/p3kkit/p3k-stage.sh down 2"
# review round 2 R2-B / R2-C: no stage runs on gpu03 now -- whatever a failed or killed start left in the shared directory goes
ssh -n gpu03 "[ -z \"\$(docker ps -q -f name=^/deepseek-s1\$ -f name=^/deepseek-s2\$)\" ] && { n=\$(ls /dev/shm/p3ring 2>/dev/null | grep -cE '^(rad-p3-|p3-coloc-)'); rm -f /dev/shm/p3ring/rad-p3-* /dev/shm/p3ring/p3-coloc-*; echo \"gpu03: \$n file(s) cleared from /dev/shm/p3ring\"; }"
scp -q gpu02:gpu/ds41/exl3-test/runs/xdsm/tp8loop/$NAME/engine-s0.log.gz $L/ 2>/dev/null
scp -q gpu03:gpu/ds41/tp8/p3kruns/$NAME/engine-s1.log.gz gpu03:gpu/ds41/tp8/p3kruns/$NAME/engine-s2.log.gz $L/ 2>/dev/null
for s in 0 1 2; do echo "stage $s exit: $(zcat $L/engine-s$s.log.gz 2>/dev/null | grep -E 'stopped after|link closed|^E ' | tail -2 | tr '\n' ' ' | cut -c1-400)"; done
