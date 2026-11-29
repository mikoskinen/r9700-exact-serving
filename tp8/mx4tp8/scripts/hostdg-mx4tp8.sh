#!/bin/bash
# hostdg-mx4tp8.sh TAG RANK [ENV...] (26.11. MXFP4 TP8, workstation): a TP4 host declare (--debug-graph, RADIANCE_HOST_DEVICES=4, no card)
# of ONE pair node (RANK 0 = leader, 1 = follower; --pp-cut 10,32, --pp-lanes 4) on the MXFP4 skeleton (~/models/ds41-mx4-sparse, header
# = gpu03's container, md5 1c4f97f5 of the first 10 MiB), the pair's ov1 env (tp8-s4 kit ref/ov1/run-used, copied to mx4tp8/cfg) with the
# DLW line removed (no MXFP4 sidecar on the workstation) and RADIANCE_DS41_ETP=0, image IMG (default ds41-dev-eb89cc25 = START A's).
set -u
TAG=$1; RANK=$2; shift 2
IMG=${IMG:-radiance-local:ds41-dev-eb89cc25}
O=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/host; mkdir -p $O
C=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/cfg/run-used/deepseek
grep -v '^RADIANCE_WEIGHT_SIDECAR=\|^RADIANCE_DS41_ETP=' $C/deepseek.env > $O/env-$TAG.env; echo "RADIANCE_DS41_ETP=${ETP:-0}" >> $O/env-$TAG.env
SV=(); [ -n "${SIDE:-}" ] && { SV=(-v $(dirname $SIDE):/side:ro); echo "RADIANCE_WEIGHT_SIDECAR=/side/$(basename $SIDE)" >> $O/env-$TAG.env; }   # SIDE=FILE: a sidecar (header-only sparse copies are enough to declare)
EE=(--env-file $O/env-$TAG.env -e RADIANCE_HOST_DEVICES=4); for e in "$@"; do EE+=(-e "$e"); done
CN=mx4tp8-dg-$TAG; t0=$(date +%s); docker rm -f $CN > /dev/null 2>&1
PEERS=(--pp-nodes 2 --pp-cut 10,32 --pp-peer 127.0.0.1:29599 --node-link tcp --pp-rank $RANK)
nice -n 19 docker run --rm --init --name $CN --network none --memory 24g --memory-swap 24g --cpus 6 "${EE[@]}" \
  -v /home/mikoskinen/models/ds41-mx4-sparse:/models:ro -v $C:/cfg:ro "${SV[@]}" --entrypoint /opt/radiance/bin/radiance $IMG \
  --model /models/deepseek-v4.1-flash-1017-mxfp4-official.rad --mm-max-patches 0 --served-model-name deepseek-v4.1-flash \
  --host 127.0.0.1 --port 18099 --tp 4 --tp-wire exact --placement expert_tiered --host-pool-mib ${HPM:-19456} --ngram-placement ram \
  --max-num-seqs 32 --max-model-len 1048576 --max-num-batched-tokens ${MNBT:-4160} --kv-cache-dtype bf16 --checkpoint-interval 2048 \
  --num-speculative-tokens 5 --prefix-cache-mib 86016 --prefix-cache-ttl 28800 --checkpoint-slots 512 --checkpoint-policy keep-all \
  --prefill-span 2 --prefill-interleave 8 --live --draft-window adaptive --draft-coupling on --gpu-headroom-mib 256 --pp-lanes 4 \
  "${PEERS[@]}" --debug-graph 2> $O/dg-$TAG.err > $O/dg-$TAG.out
rc=$?; docker rm -f $CN > /dev/null 2>&1; gzip -f -1 $O/dg-$TAG.err $O/dg-$TAG.out
echo "dg $TAG rank $RANK ($IMG; env $*): exit $rc, $(( $(date +%s) - t0 )) s, $(zcat $O/dg-$TAG.out.gz | wc -l) graph lines, $(zcat $O/dg-$TAG.err.gz | grep -c '^E ') E lines" | tee -a $O/hostdg.log
