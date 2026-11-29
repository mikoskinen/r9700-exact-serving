#!/bin/bash
# hostdg-p3k.sh TAG RANK STAGES [K=V | -K ...] (P3K 29.11.2026, workstation only, no card) -- a host declare (--debug-graph,
# RADIANCE_HOST_DEVICES=4, RADIANCE_DEBUG_VRAM=1) of ONE stage of a --pp-stages chain on the P3K program: image
# radiance-local:ds41-pt-pwd-rsa-63cf3c3d with the P3K bin/radiance (build/p3k/bld, ds41-p3k-core), deepseek41.so (out/arch, ds41-p3k-arch)
# and the KVIX libr4d (tp8/kvix/lib/libr4d-kvix.so = 402f0bc5, the base image's) mounted over it, the DRO file mounted; the AgentX s19
# env (mkenv-p3k.py: run s19-prb0's run-used env + the kit's PPENV + P3's chain edits) and s19's command line (ref19/gpu02/opts.log),
# except: --pp-nodes 3 --pp-rank RANK --pp-stages STAGES --pp-lanes ${LANES:-5} --host-pool-mib ${HPM:-0}, no --pp-cut, the K=V / -K edits.
# Model = the workstation skeleton ~/models/ds41-mx4-sparse; sidecar = the RSA host sidecar (slices of 0-19 + every twin: any stage).
set -u
TAG=$1; RANK=$2; STAGES=$3; shift 3
H=/home/mikoskinen/gpu/ds41/tp8/dev1129/p3k; O=$H/hostdg/out; mkdir -p $O
BIN=${BIN:-/home/mikoskinen/gpu/ds41/exl3/build/p3k/bld/bin/radiance}
ARCH=${ARCH:-$H/out/arch/p3k-ee5ad57e.so}
LIB=${LIB:-/home/mikoskinen/gpu/ds41/tp8/kvix/lib/libr4d-kvix.so}
SIDE=${SIDE:-/home/mikoskinen/gpu/ds41/tp8/rsa-port-1126/side/p108-rsa-w8s-mx4.rad}
LIBREF=${LIBREF:-}   # unset = the image's libref (a card-less declare: rope_table_at_row declared as rope_table, VRAM audit track R)
DRO=/home/mikoskinen/gpu/ds41/tp8/drafter/kit/r252/dro/dro-dch-1116.txt
IMG=${IMG:-radiance-local:ds41-pt-pwd-rsa-63cf3c3d}
case $RANK in 0) XF="--draft-short-from 12" ;; *) XF="" ;; esac
# STAGES = cut:H,T -- the two-node control (--pp-nodes 2 --pp-cut H,T, s19's own form) instead of a chain
case $STAGES in cut:*) PPF="--pp-nodes 2 --pp-rank $RANK --pp-cut ${STAGES#cut:} --pp-lanes ${LANES:-4}" ;;
  *) PPF="--pp-nodes 3 --pp-rank $RANK --pp-stages $STAGES --pp-lanes ${LANES:-5}" ;; esac
python3 -I $H/hostdg/mkenv-p3k.py $O/env-$TAG.env $RANK RADIANCE_IMAGE_ID=p3k-hostdg RADIANCE_WEIGHT_SIDECAR=/side/$(basename $SIDE) \
  -ROCR_VISIBLE_DEVICES "$@" > /dev/null
CN=p3k-dg-$TAG; t0=$(date +%s); docker rm -f $CN > /dev/null 2>&1
nice -n 19 docker run --rm --init --name $CN --network none --memory ${MEM:-12g} --memory-swap ${MEM:-12g} --cpus 4 \
  --env-file $O/env-$TAG.env -e RADIANCE_HOST_DEVICES=4 -e RADIANCE_DEBUG_VRAM=1 \
  -v /home/mikoskinen/models/ds41-mx4-sparse:/models:ro -v $(dirname $SIDE):/side:ro \
  -v $BIN:/opt/radiance/bin/radiance:ro -v $ARCH:/opt/radiance/share/radiance-a8/architectures/deepseek41.so:ro \
  -v $LIB:/opt/radiance/share/radiance-a8/kernels/libr4d.so:ro -v $DRO:/opt/radiance/share/radiance/dro/dro-dch-1116.txt:ro \
  ${LIBREF:+-v $LIBREF:/opt/radiance/share/radiance/kernels/libref.so:ro} \
  --entrypoint /opt/radiance/bin/radiance $IMG \
  --model /models/deepseek-v4.1-flash-1017-mxfp4-official.rad --mm-max-patches 0 --served-model-name deepseek-v4.1-flash \
  --tp 4 --tp-wire exact --placement expert_tiered --host-pool-mib ${HPM:-0} --ngram-placement ram --max-num-seqs ${MAXSEQS:-32} \
  --max-model-len ${MML:-1048576} --max-num-batched-tokens 4160 --kv-cache-dtype bf16 --checkpoint-interval 2048 \
  --num-speculative-tokens 5 --prefix-cache-mib 0 --prefix-cache-ttl 28800 --checkpoint-slots 512 --checkpoint-policy keep-all \
  --prefill-span 2 --prefill-interleave 8 --live --draft-window adaptive --draft-coupling on --gpu-headroom-mib ${HEADROOM:-256} \
  $XF --keep-alive-timeout 1800 $PPF --node-link verbs \
  --host 127.0.0.1 --port 18099 ${FLAGS:-} --debug-graph 2> $O/dg-$TAG.err > $O/dg-$TAG.out
rc=$?; docker rm -f $CN > /dev/null 2>&1
grep -vE '^radiance: dbg (resolve_bands|bands=)|^  weight [01] dtype=' $O/dg-$TAG.err | gzip -1 > $O/dg-$TAG.err.gz; rm -f $O/dg-$TAG.err
gzip -f -1 $O/dg-$TAG.out
echo "p3kdg $TAG rank $RANK stages $STAGES pool ${HPM:-0} lanes ${LANES:-5} (edits: $*): exit $rc, $(( $(date +%s) - t0 )) s, $(zcat $O/dg-$TAG.err.gz | grep -c '^E ') E lines" | tee -a $O/hostdg.log
