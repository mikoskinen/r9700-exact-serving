#!/bin/bash
# (dev1129 ALL 29.11.: p3k/hostdg/hostbud-p3k.sh with its outputs in all/host/p3k/out; BIN / ARCH / LIB given by the caller)
# hostbud-p3k.sh TAG STAGES|cut:H,T [RANK=K=V ...] (P3K 29.11.2026, workstation only, no card) -- the engine's own VRAM budget a card for
# every node of a chain (or the two-node control): all its processes in ONE throwaway container (--network none, tcp over 127.0.0.1),
# the host backend with 4 fake devices of the R9700's 32,624 MiB (RADIANCE_HOST_VRAM_MIB), the hostdg-p3k.sh files / env / command
# line, but a real start (no --debug-graph): rendezvous 1, then the budget lines ('VRAM budget, per card' and the KV floor), then the
# container is stopped (before weights load: the skeleton model and 4 x 32 GiB of host 'VRAM' would not fit the workstation).
# Edits: '0=K=V' (the leader), '1=-K' (stage 1 unsets K), 'ALL=K=V'. Output out/bud-TAG-rK.log, one line a node into out/hostbud.log.
set -u
TAG=$1; STAGES=$2; shift 2
H=/home/mikoskinen/gpu/ds41/tp8/dev1129/p3k; O=/home/mikoskinen/gpu/ds41/tp8/dev1129/all/host/p3k/out; mkdir -p $O
BIN=${BIN:-/home/mikoskinen/gpu/ds41/exl3/build/p3k/bld/bin/radiance}
ARCH=${ARCH:-$H/out/arch/p3k-ee5ad57e.so}
LIB=${LIB:-/home/mikoskinen/gpu/ds41/tp8/kvix/lib/libr4d-kvix.so}
SIDE=${SIDE:-/home/mikoskinen/gpu/ds41/tp8/rsa-port-1126/side/p108-rsa-w8s-mx4.rad}
DRO=/home/mikoskinen/gpu/ds41/tp8/drafter/kit/r252/dro/dro-dch-1116.txt
IMG=${IMG:-radiance-local:ds41-pt-pwd-rsa-63cf3c3d}
case $STAGES in cut:*) N=2 ;; *) N=$(( $(echo "$STAGES" | tr -cd / | wc -c) + 1 )) ;; esac
CN=all-bud-$TAG; for r in $(seq 0 9); do docker rm -f $CN-$r > /dev/null 2>&1; done; t0=$(date +%s)
# one container a node, sharing the first one's network namespace (loopback only: --network none on node 0)
for r in $(seq 0 $((N - 1))); do
  ED=(); for e in "$@"; do w=${e%%=*}; [ "$w" = ALL ] || [ "$w" = "$r" ] && ED+=("${e#*=}"); done
  python3 -I $H/hostdg/mkenv-p3k.py $O/bud-$TAG-r$r.env $r RADIANCE_IMAGE_ID=p3k-hostbud RADIANCE_WEIGHT_SIDECAR=/side/$(basename $SIDE) \
    RADIANCE_HOST_DEVICES=4 RADIANCE_HOST_VRAM_MIB=32624 RADIANCE_HOST_BUDGET_ONLY=1 RADIANCE_PP_CONNECT_MS=600000 -RADIANCE_DS41_MXF -ROCR_VISIBLE_DEVICES "${ED[@]}" > /dev/null
  [ $r = 0 ] && XF="--draft-short-from 12" || XF=""
  case $STAGES in cut:*) PPF="--pp-nodes 2 --pp-rank $r --pp-cut ${STAGES#cut:} --pp-lanes ${LANES:-4} --pp-peer 127.0.0.1:29600" ;;
    *) PEERS=""; for k in $(seq 0 $((N - 1))); do PEERS="$PEERS${PEERS:+,}127.0.0.1:$((29600 + 8 * k))"; done
       PPF="--pp-nodes $N --pp-rank $r --pp-stages $STAGES --pp-lanes ${LANES:-5} --pp-peers $PEERS" ;; esac
  [ $r = 0 ] && NET="--network none" || NET="--network container:$CN-0"
  docker run -d --init --name $CN-$r $NET --memory ${MEM:-16g} --memory-swap ${MEM:-16g} --cpus 4 --env-file $O/bud-$TAG-r$r.env \
    -v /home/mikoskinen/models/ds41-mx4-sparse:/models:ro -v $(dirname $SIDE):/side:ro \
    -v $BIN:/opt/radiance/bin/radiance:ro -v $ARCH:/opt/radiance/share/radiance-a8/architectures/deepseek41.so:ro \
    -v $LIB:/opt/radiance/share/radiance-a8/kernels/libr4d.so:ro -v $DRO:/opt/radiance/share/radiance/dro/dro-dch-1116.txt:ro \
    --entrypoint /opt/radiance/bin/radiance $IMG \
    --model /models/deepseek-v4.1-flash-1017-mxfp4-official.rad --mm-max-patches 0 --served-model-name deepseek-v4.1-flash \
    --tp 4 --tp-wire exact --placement expert_tiered --host-pool-mib $(eval echo \${HPM$r:-${HPM:-0}}) --ngram-placement disk --max-num-seqs ${MAXSEQS:-32} \
    --max-model-len ${MML:-1048576} --max-num-batched-tokens 4160 --kv-cache-dtype bf16 --checkpoint-interval 2048 \
    --num-speculative-tokens 5 --prefix-cache-mib 0 --prefix-cache-ttl 28800 --checkpoint-slots 512 --checkpoint-policy keep-all \
    --prefill-span 2 --prefill-interleave 8 --live --draft-window adaptive --draft-coupling on --gpu-headroom-mib ${HEADROOM:-256} \
    $XF --keep-alive-timeout 1800 $PPF --node-link tcp --host 127.0.0.1 --port $((18100 + r)) ${FLAGS:-} > /dev/null
  ( docker logs -f $CN-$r > $O/bud-$TAG-r$r.log 2>&1 & )
  sleep 2
done
while :; do
  n=0; for r in $(seq 0 $((N - 1))); do grep -q 'vram_kv' $O/bud-$TAG-r$r.log 2>/dev/null && n=$((n + 1)); grep -q '^E startup stopped' $O/bud-$TAG-r$r.log 2>/dev/null && n=99; done
  [ $n -ge $N ] && break; [ $(( $(date +%s) - t0 )) -gt ${WAIT:-600} ] && break; sleep 3
done
sleep 3; for r in $(seq 0 $((N - 1))); do docker rm -f $CN-$r > /dev/null 2>&1; done
for r in $(seq 0 $((N - 1))); do
  L=$O/bud-$TAG-r$r.log
  echo "p3kbud $TAG node $r ($STAGES, pool ${HPM:-0}; edits $*): $(grep -m1 -oE 'KV floor is the pool that pages [0-9]+ tokens, [0-9.]+ [GM]iB' $L); $(sed -n '/VRAM budget, per card/,/vram_kv/p' $L | grep -E '^ +(activation arena|step staging|static weights|elastic|experts|kv cache|prefill staging)' | awk '{printf "%s %s %s; ", $1, $(NF-1)==""?"":$0~/[0-9]/?"":"", ""}' ) $(( $(date +%s) - t0 )) s" >> $O/hostbud.log
done
for r in $(seq 0 $((N - 1))); do echo "== node $r"; sed -n '/VRAM budget, per card/,/vram_kv/p' $O/bud-$TAG-r$r.log | cut -c1-110; grep -m3 -E 'KV floor|^E ' $O/bud-$TAG-r$r.log | cut -c1-200; done
