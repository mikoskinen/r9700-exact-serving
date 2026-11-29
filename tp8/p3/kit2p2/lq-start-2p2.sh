#!/bin/bash
# lq-start-1n.sh NAME [VAR=VALUE ...] (P3 builder 28.11.2026, the owner's 8-cards-one-node test) = loop kit mx4-lq-start.sh (the pair's
# start: one env file a node, follower x8f on gpu03, leader x8l on gpu02) with the two stages on gpu03 ALONE:
#   - ONE env file on gpu03 holding both stages' settings: LPPENV = PPENV + LPPX (the pair's gpu02 leader env), FPPENV = PPENV + FPPX (the
#     pair's gpu03 follower env), HPM_1L = HPM_X8_gpu02 (the leader's --host-pool-mib), HPM_1F = HPM_X8_gpu03, the placement's cards
#     LCARDS_1N / FCARDS_1N, KIT_BUSES = all 8 cards, KIT_NCARDS 8 (the kit's preflight reads 210 W / -50 mV / fans on all 8);
#   - the node script = the staged kit's mx4-lq-run-1n.sh arm x1 (~/gpu/ds41/tp8/p3kit2p2/kit on gpu03: run-8c1n.sh copies it there);
#   - the wait for a previous run looks at gpu03 only.
# Every other line = mx4-lq-start.sh (its defaults, its V keys and exports).
set -u
NAME=${1:?NAME}; shift
KD=gpu/ds41/tp8/p3kit2p2/kit
: ${LCARDS_1N:?LCARDS_1N} ${FCARDS_1N:?FCARDS_1N}
declare -A V=(
  [IMG]=radiance-local:ds41-m56-bf91993d [LINK]=verbs [CUT]=10,32 [XFLAGS]="--pp-lanes 2" [DROP_SWITCHES]=exl3_xr
  [ALLOWDIFF]="env RADIANCE_WEIGHT_SIDECAR,image" [SET_SWITCHES]='{"stage_short": 1025, "stage_pick": 1, "ds41_shexp_lane": 2, "sched_tail_inner": 1, "stage_lone": 1}'
  [CELLS]=vq [KVCHECK]=64 [PPX]="" [LPPX]="" [FPPX]="" )
for a in "$@"; do V[${a%%=*}]="${a#*=}"; done
for k in MDIR_gpu02 MDIR_gpu03 MFILE SIDECAR HPM_X8 HPM_X8_gpu02 HPM_X8_gpu03 MNBT PSPAN PINTER HEADROOM PCM CKI NSPECX ENVSET ENVSET_gpu02 ENVSET_gpu03; do [ -n "${!k:-}" ] && V[$k]="${!k}"; done   # mx4
[ "${DRYRUN:-0}" = 1 ] && b=0 || for i in $(seq 60); do b=0; [ "$(ssh gpu03 'echo $(( $(docker ps -aq -f name=deepseek | wc -l) + $(pgrep -fc "lq-run[.]sh|lq-run-1n[.]sh") ))')" = 0 ] || b=1; [ $b = 0 ] && break; sleep 5; done
[ $b = 0 ] || { echo "a previous run is still up on gpu03 after 5 min: not starting"; exit 1; }
PPENV="RADIANCE_PP_STAGE_MS=600000"
[ "${V[KVCHECK]}" != 0 ] && PPENV="RADIANCE_PP_KV_CHECK=${V[KVCHECK]} $PPENV"
[ -n "${V[PPX]}" ] && PPENV="$PPENV ${V[PPX]}"
id=$(ssh gpu03 "docker image inspect -f '{{.Id}}' ${V[IMG]}" | cut -c8-19)
[ -n "$id" ] || { echo "gpu03 lacks ${V[IMG]}"; exit 1; }
E=/home/mikoskinen/gpu/ds41/tp8/p3/kit2p2/runs/env-$NAME.sh
mkdir -p $(dirname $E)
{
  for k in "${!V[@]}"; do case $k in KVCHECK|PPX|LPPX|FPPX) continue ;; esac; printf 'export %s=%q\n' $k "${V[$k]}"; done
  LH="$PPENV"; [ -n "${V[LPPX]}" ] && LH="$LH ${V[LPPX]}"
  FH="$PPENV"; [ -n "${V[FPPX]}" ] && FH="$FH ${V[FPPX]}"
  printf 'export IMGID=%q\nexport PPENV=%q\nexport LPPENV=%q\nexport FPPENV=%q\n' $id "$PPENV" "$LH" "$FH"
  printf 'export HPM_1L=%q\nexport HPM_1F=%q\nexport LCARDS_1N=%q\nexport FCARDS_1N=%q\n' "${V[HPM_X8_gpu02]:-0}" "${V[HPM_X8_gpu03]:-0}" "$LCARDS_1N" "$FCARDS_1N"
  printf 'export MDIR_1L=%q\n' "${MDIR_1L:-/home/mikoskinen/models/ds41-mx4-lead1n}"
  printf 'export TPN_1N=%q\n' "${TPN_1N:-2}"   # 2P2: TP2 a stage; the kit's checks read gpu03's four direct cards (lq-lib.sh's default)
  [ "${DRYRUN:-0}" = 1 ] && echo 'export DRYRUN=1'
} > $E
scp -q $E gpu03:$KD/env-$NAME.sh; rm -f $E
if [ "${DRYRUN:-0}" = 1 ]; then
  ssh gpu03 "cd $KD && . ./env-$NAME.sh && ./mx4-lq-run-1n.sh $NAME x1" 2>&1 | tail -6
  exit 0
fi
ssh gpu03 "cd $KD && . ./env-$NAME.sh && { nohup setsid ./mx4-lq-run-1n.sh $NAME x1 > ~/gpu/ds41/exl3-test/runs/xdsm/lq-$NAME.out 2>&1 < /dev/null & }" > /dev/null 2>&1 < /dev/null
echo "$(date '+%T') started $NAME on gpu03 alone (2P2: TP2 + TP2 on the four direct cards): $(for k in IMG CUT XFLAGS LINK CELLS; do printf '%s=%s ' $k "${V[$k]}"; done) leader cards $LCARDS_1N, follower cards $FCARDS_1N, PPENV=[$PPENV] leader+[${V[LPPX]}] follower+[${V[FPPX]}] HOLD=${V[HOLD]:-0}"
