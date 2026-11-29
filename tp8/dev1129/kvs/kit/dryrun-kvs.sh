#!/bin/bash
# dryrun-kvs.sh (dev1129 KVS 29.11., lever PSR): the workstation's DRYRUN of the card kit -- no card, no node write. Checks: the ctx (Dockerfile FROM the
# KVIX image, bin md5 = the provenance's / ship-kvs.sh's), the bin's PSR texts, and mk-env-psr.sh on both nodes' s19 env files (read-only copies in
# kvs/logs): the diff must be exactly IMG, IMGID, the two slot lines, PSR in PPENV and ALLOWDIFF (8 changed words a node).
set -uo pipefail
K=$HOME/gpu/ds41/tp8/dev1129/kvs; ok=1
B=$(md5sum < $K/ctx/opt/radiance/bin/radiance | cut -c1-8)
grep -q "^FROM radiance-local:ds41-dev-kvix-b9edb704$" $K/ctx/Dockerfile && echo "ctx Dockerfile FROM the KVIX image: ok" || { echo "Dockerfile: BAD"; ok=0; }
grep -q "bin/radiance $B " $K/ctx/opt/radiance/share/radiance/kvs-psr-PROVENANCE.txt && grep -q "expect bin/radiance $B," $K/kit/ship-kvs.sh \
  && echo "bin $B = provenance = ship-kvs.sh's readback expectation: ok" || { echo "bin md5 $B not in provenance / ship script: BAD"; ok=0; }
n=$(strings $K/ctx/opt/radiance/bin/radiance | grep -c "lever PSR"); [ "$n" -ge 2 ] && echo "bin carries the PSR texts ($n): ok" || { echo "bin without PSR: BAD"; ok=0; }
for node in gpu02 gpu03; do
  IN=$K/logs/env-s19-prb0.sh; [ $node = gpu03 ] && IN=$K/logs/env-s19-prb0-gpu03.sh
  DRYRUN=1 bash $K/kit/mk-env-psr.sh $IN $K/kit/dry/env-s25-psr-$node.sh > $K/kit/dry/mk-$node.out 2>&1 || { echo "$node: mk-env-psr FAILED"; ok=0; continue; }
  d=$(diff <(tr ' ' '\n' < $IN) <(tr ' ' '\n' < $K/kit/dry/env-s25-psr-$node.sh) | grep -c '^>')
  bash -n $K/kit/dry/env-s25-psr-$node.sh || ok=0
  s=$(bash -c "source $K/kit/dry/env-s25-psr-$node.sh; echo \"\$PPENV\" | tr ' ' '\n' | grep -c -e '^RADIANCE_KVRAM_SLOT_TOKENS=1081344$' -e '^RADIANCE_KVRAM_PSR=1$'")
  echo "$node: env-s25-psr.sh $(md5sum < $K/kit/dry/env-s25-psr-$node.sh | cut -c1-8), $d changed words (want 8 incl. split ones), PPENV slot / PSR entries $s (want 3)"
  [ "$s" = 3 ] || ok=0
done
[ $ok = 1 ] && echo "DRYRUN PASS" || echo "DRYRUN FAIL"
