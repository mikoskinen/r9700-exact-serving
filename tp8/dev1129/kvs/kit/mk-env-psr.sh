#!/bin/bash
# mk-env-psr.sh IN OUT [SLOT_TOKENS] (dev1129 KVS 29.11., lever PSR): the AgentX arm's env file = the node's s19 env (IN = tp8-s4/kit/env-s19-prb0.sh,
# the handover's recommended configuration) with ONLY: IMG -> radiance-local:ds41-kvs-psr-27f82e2f, IMGID -> that image's id on this node,
# both RADIANCE_KVRAM_SLOT_TOKENS=3145728 -> SLOT_TOKENS (default 1081344 = --max-model-len 1048576 + 32768), RADIANCE_KVRAM_PSR=1 appended to
# PPENV (both nodes run the same PPENV), 'env RADIANCE_KVRAM_PSR' appended to ALLOWDIFF. DRYRUN=1: IMGID from $IMGID (default DRYRUN000000) and no
# docker call -- then the diff against IN is printed (it must name exactly those lines).
set -euo pipefail
IN=${1:?IN}; OUT=${2:?OUT}; SLOT=${3:-1081344}; TAG=${TAG:-radiance-local:ds41-kvs-psr-27f82e2f}
if [ "${DRYRUN:-0}" = 1 ]; then ID=${IMGID:-DRYRUN000000}; else ID=$(docker image inspect -f '{{.Id}}' $TAG | sed 's/^sha256://' | cut -c1-12); fi
[ "$(grep -c 'RADIANCE_KVRAM_SLOT_TOKENS=3145728' $IN)" = 1 ] || { echo "IN has not the s19 slot line"; exit 1; }
[ "$(grep -o 'RADIANCE_KVRAM_SLOT_TOKENS=3145728' $IN | wc -l)" = 2 ] || { echo "IN has not exactly two s19 slot entries"; exit 1; }
grep -q '^export IMG=radiance-local:ds41-dev-kvix-b9edb704$' $IN || { echo "IN is not on the KVIX image"; exit 1; }
grep -q 'RADIANCE_KVRAM_PSR' $IN && { echo "IN already names RADIANCE_KVRAM_PSR"; exit 1; }
sed -e "s#^export IMG=radiance-local:ds41-dev-kvix-b9edb704\$#export IMG=$TAG#" \
    -e "s#^export IMGID=[0-9a-f]*\$#export IMGID=$ID#" \
    -e "s#RADIANCE_KVRAM_SLOT_TOKENS=3145728#RADIANCE_KVRAM_SLOT_TOKENS=$SLOT#g" \
    -e "/^export PPENV=/s#\$#\\\\ RADIANCE_KVRAM_PSR=1#" \
    -e "/^export ALLOWDIFF=/s#\$#\\\\,env\\\\ RADIANCE_KVRAM_PSR#" $IN > $OUT
echo "wrote $OUT (IMGID $ID, slot tokens $SLOT); md5 $(md5sum < $OUT | cut -c1-8)"
if [ "${DRYRUN:-0}" = 1 ]; then diff <(tr ' ' '\n' < $IN) <(tr ' ' '\n' < $OUT) || true; fi
