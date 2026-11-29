#!/bin/bash
# kms-chain.sh (gpu02): the three KMS one-node starts a -> b -> c one after the other (each waits for the previous to end).
cd ~/gpu/ds41/tp8-s4/kit
for m in a b c; do N=lq346-kms$m
  bash kms-one.sh $N $m > ~/gpu/ds41/exl3-test/runs/xdsm/lq-$N.out 2>&1
  echo "$(date '+%F %T') $N exit $?"
  for i in $(seq 60); do [ "$(docker ps -aq -f name=deepseek | wc -l)" = 0 ] && break; sleep 5; done
done
echo "$(date '+%F %T') chain done"
