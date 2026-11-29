#!/bin/bash
# p3k-stage.sh up|down|status STAGE (P3K 29.11.2026 = tp8/p3/kit/p3-stage.sh with the AgentX s19 command line; runs ON the node: gpu02 for
# stage 0, gpu03 for stages 1 and 2; p3k-up.sh copies it to ~/gpu/ds41/tp8/p3kkit/ and calls it over ssh). DRYRUN=1: prints the docker
# line, runs nothing. One stage of the twelve-card chain as one docker container,
# modelled on the pair kit's run_node (tp8-s4/kit/mx4-lq-run.sh: --network host, kfd / dri / infiniband, render / video groups,
# seccomp off, memlock unlimited, the models / n-gram / cfg mounts, the env file, RADIANCE_IMAGE_ID, RADIANCE_PP_CONNECT_MS).
# Env (p3-up.sh sets them):
#   NAME      the run's name; its dir RUN (default: gpu02 ~/gpu/ds41/exl3-test/runs/xdsm/tp8loop/NAME -- the quick cells' layout --
#             gpu03 ~/gpu/ds41/tp8/p3runs/NAME) holds stageK.env, cfg/ (m16-forms.txt) and the logs
#   IMG       the image (radiance-local:ds41-p3-...), IMGID its id
#   BUSES     this stage's four cards by PCI address (BB:DD, in rank order), mapped to ROCR_VISIBLE_DEVICES=GPU-<unique_id> here
#   STAGES    --pp-stages (default 0-6+35-39/7-13+21-27/14-20+28-34); PEERS --pp-peers (default 10.200.0.2:29517,10.200.0.3:29527,
#             10.200.0.3:29537); LANES (5); HPM (--host-pool-mib, 0); HEADROOM (256); MML (1048576); MDIR (gpu02 ~/models/ds41-mx4-lead,
#             gpu03 ~/models/ds41-mx4); XFLAGS (more flags, this stage's)
# Container names: deepseek (stage 0: the quick cells' name), deepseek-s1, deepseek-s2. HTTP ports 8090 / 8091 / 8092 (the stages
# serve none: their --port is unused). The engine log is captured from the start into RUN/engine-sK.log.gz (TESTING.md 13.11. #4).
# Never touches power, fans, OD or host settings.
set -u
CMD=${1:?up|down|status}; S=${2:?STAGE 0..2}
H=$(hostname -s)
case $S in 0) CN=deepseek; HP=8090; MD=$HOME/models/ds41-mx4-lead; RD=$HOME/gpu/ds41/exl3-test/runs/xdsm/tp8loop/${NAME:-x} ;;
           1|2) CN=deepseek-s$S; HP=$((8090 + S)); MD=$HOME/models/ds41-mx4; RD=$HOME/gpu/ds41/tp8/p3kruns/${NAME:-x} ;;
           *) echo "STAGE 0, 1 or 2"; exit 2 ;; esac
RUN=${RUN:-$RD}; MDIR=${MDIR:-$MD}
case $CMD in
  status) docker ps -a --filter name=^/$CN$ --format '{{.Names}} {{.Image}} {{.Status}}'; exit 0 ;;
  down)   docker stop -t 60 $CN > /dev/null 2>&1; docker rm $CN > /dev/null 2>&1; echo "$H: stage $S ($CN) down"; exit 0 ;;
  up)     ;;
  *) echo "up|down|status"; exit 2 ;;
esac
: ${NAME:?NAME} ${IMG:?IMG} ${BUSES:?BUSES (four BB:DD)}
STAGES=${STAGES:-0-6+35-39/7-13+21-27/14-20+28-34}
PEERS=${PEERS:-10.200.0.2:29517,10.200.0.3:29527,10.200.0.3:29537}
if [ "${DRYRUN:-0}" = 1 ]; then RUN=${DRYDIR:-/tmp/p3k-dry-$NAME}; else
[ -f $RUN/stage$S.env ] || { echo "$H: no $RUN/stage$S.env (p3k-up.sh copies it)"; exit 1; }
[ -n "$(docker ps -aq -f name=^/$CN$)" ] && { echo "$H: a container $CN exists: p3k-stage.sh down $S first"; exit 1; }; fi
SIDE=${SIDE:-$(grep -m1 '^RADIANCE_WEIGHT_SIDECAR=' $RUN/stage$S.env 2>/dev/null | cut -d= -f2)}; SIDE=${SIDE#/models/}   # DRYRUN: p3k-up.sh passes it
[ -n "$SIDE" ] && [ ! -s $MDIR/$SIDE ] && { echo "$H: stage $S's sidecar $MDIR/$SIDE is missing (FORM S19 on gpu03: data-0735.sh first)"; exit 1; }
# the cards by PCI address -> their unique_ids (KFD / HIP order changes with eight cards on gpu03: never HIP indices)
U=""
for b in $BUSES; do
  d=/sys/bus/pci/devices/0000:$b.0
  [ "$(cat $d/vendor 2>/dev/null)" = 0x1002 ] || { echo "$H: $b is no AMD GPU"; exit 1; }
  u=$(cat $d/unique_id 2>/dev/null); [ -n "$u" ] || { echo "$H: $b has no unique_id"; exit 1; }
  U="$U${U:+,}GPU-$u"
done
NIB=$( [ -e /dev/infiniband ] && echo --device /dev/infiniband )
[ "${DRYRUN:-0}" = 1 ] || mkdir -p /dev/shm/ds41ng $RUN/cfg
# P3 round 2: stages 1 and 2 (one host) share their crossings' rings through one tmpfs directory (RADIANCE_PP_CHAIN_LINK=shm in the
# env file; the files are unlinked once both stages are ready, so the directory stays empty while the chain serves)
# + the co-location markers there (RADIANCE_PP_COLOC_DIR; a stage waits on one only with RADIANCE_PP_COLOC_AFTER, the dry check's
# stage 1: '1=RADIANCE_PP_COLOC_AFTER=2' -- stages 1 and 2 on the same four cards size their VRAM one after the other)
SHM=""; [ $S != 0 ] && { [ "${DRYRUN:-0}" = 1 ] || mkdir -p /dev/shm/p3ring; SHM="-v /dev/shm/p3ring:/p3ring -e RADIANCE_PP_CHAIN_SHM_DIR=/p3ring -e RADIANCE_PP_COLOC_DIR=/p3ring"; }
XF=""; [ $S = 0 ] && XF="--draft-short-from 12"
ARGS="--model /models/deepseek-v4.1-flash-1017-mxfp4-official.rad --mm-max-patches 0 --served-model-name deepseek-v4.1-flash --tp 4 \
 --tp-wire exact --placement expert_tiered --host-pool-mib ${HPM:-0} --ngram-placement ram=/ngram --max-num-seqs ${MAXSEQS:-32} \
 --max-model-len ${MML:-1048576} --max-num-batched-tokens ${MNBT:-4160} --kv-cache-dtype bf16 --checkpoint-interval 2048 \
 --num-speculative-tokens 5 --prefix-cache-mib 0 --prefix-cache-ttl 28800 --checkpoint-slots 512 --checkpoint-policy keep-all \
 --prefill-span 2 --prefill-interleave 8 --live --draft-window adaptive --draft-coupling on --gpu-headroom-mib ${HEADROOM:-256} \
 --keep-alive-timeout 1800 $XF --pp-lanes ${LANES:-5} --pp-nodes 3 --pp-rank $S --pp-stages $STAGES --pp-peers $PEERS --node-link verbs \
 --host 127.0.0.1 --port $HP ${XFLAGS:-}"
DRUN="docker run -d --name $CN --init --network host --device /dev/kfd --device /dev/dri $NIB --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --user $(id -u):$(id -g) -v $MDIR:/models:ro -v /dev/shm/ds41ng:/ngram -v $RUN/cfg:/cfg:ro $SHM --env-file $RUN/stage$S.env -e ROCR_VISIBLE_DEVICES=$U -e RADIANCE_IMAGE_ID=${IMGID:-$IMG} -e RADIANCE_PP_CONNECT_MS=3600000 ${STAMP:+-e RADIANCE_AQL_STAMP=$STAMP} $IMG $ARGS"
if [ "${DRYRUN:-0}" = 1 ]; then echo "DRYRUN $H stage $S: sidecar $MDIR/$SIDE ($(stat -c %s $MDIR/$SIDE 2>/dev/null) B), cards $BUSES -> $U"; echo "DRYRUN $H stage $S: $DRUN"; exit 0; fi
echo "$(date '+%F %T') $H: stage $S ($CN) up: image $IMG, cards $BUSES -> $U, $ARGS" | tee -a $RUN/stage$S-start.txt
docker run -d --name $CN --init --network host --device /dev/kfd --device /dev/dri $NIB \
  --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --user $(id -u):$(id -g) \
  -v $MDIR:/models:ro -v /dev/shm/ds41ng:/ngram -v $RUN/cfg:/cfg:ro $SHM \
  --env-file $RUN/stage$S.env -e ROCR_VISIBLE_DEVICES=$U -e RADIANCE_IMAGE_ID=${IMGID:-$IMG} -e RADIANCE_PP_CONNECT_MS=3600000 \
  ${STAMP:+-e RADIANCE_AQL_STAMP=$STAMP} \
  $IMG $ARGS >> $RUN/stage$S-start.txt 2>&1 || { echo "$H: docker run failed: $(tail -2 $RUN/stage$S-start.txt)"; exit 1; }
nohup sh -c "docker logs -f $CN 2>&1 | gzip -1 > $RUN/engine-s$S.log.gz" > /dev/null 2>&1 &
echo "$H: stage $S started ($(docker ps -q -f name=^/$CN$)), log $RUN/engine-s$S.log.gz"
