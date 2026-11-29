#!/bin/bash
# lq-start.sh NAME [VAR=VALUE ...] (workstation; tp8 loop test side): one eight-card pair of lq-run.sh, gpu03 follower (x8f)
# first, then the gpu02 leader (x8l). Defaults = the loop's base: image IMG (ids per machine from the image), verbs, 2 lanes,
# CUT 10,32, exl3_xr 0, the published pf2 values the S4 lanes runs set, the S4 allow-diff, KV check on (KVCHECK=0 drops it),
# CELLS=vq. LPPX / FPPX = env for the leader (gpu02) / the follower (gpu03) only. VAR=VALUE pairs override / add env for BOTH nodes (e.g. CUT=10,34 XFLAGS="--pp-lanes 3" PPX="RADIANCE_PP_PICK=rr").
# 18.11. 12:03-12:24 the F43 interim ran TI 0; restored to sched_tail_inner 1 after the fix (lq109, ds41-dev-e1753afe). SWX must be an ABSOLUTE path.
# DRYRUN=1 runs the kit's DRYRUN on both and starts nothing.
set -u
NAME=${1:?NAME}; shift
KD=gpu/ds41/tp8-s4/kit
declare -A V=(
  [IMG]=radiance-local:ds41-m56-bf91993d [LINK]=verbs [CUT]=10,32 [XFLAGS]="--pp-lanes 2" [DROP_SWITCHES]=exl3_xr
  [ALLOWDIFF]="env RADIANCE_WEIGHT_SIDECAR,image" [SET_SWITCHES]='{"stage_short": 1025, "stage_pick": 1, "ds41_shexp_lane": 2, "sched_tail_inner": 1, "stage_lone": 1}'
  [CELLS]=vq [KVCHECK]=64 [PPX]="" [LPPX]="" [FPPX]="" )
for a in "$@"; do V[${a%%=*}]="${a#*=}"; done
# wait (<= 5 min) until the previous pair has fully ended on both machines: no container, no lq-run.sh (its keeplogs runs after the stop)
for i in $(seq 60); do b=0; for h in gpu02 gpu03; do [ "$(ssh $h 'echo $(( $(docker ps -aq -f name=deepseek | wc -l) + $(pgrep -fc "lq-run[.]sh") ))')" = 0 ] || b=1; done; [ $b = 0 ] && break; sleep 5; done
[ $b = 0 ] || { echo "a previous pair is still up after 5 min: not starting"; exit 1; }
PPENV="RADIANCE_PP_STAGE_MS=600000"
[ "${V[KVCHECK]}" != 0 ] && PPENV="RADIANCE_PP_KV_CHECK=${V[KVCHECK]} $PPENV"
[ -n "${V[PPX]}" ] && PPENV="$PPENV ${V[PPX]}"
for h in gpu03 gpu02; do
  id=$(ssh $h "docker image inspect -f '{{.Id}}' ${V[IMG]}" | cut -c8-19)
  [ -n "$id" ] || { echo "$h lacks ${V[IMG]}"; exit 1; }
  {
    for k in "${!V[@]}"; do case $k in KVCHECK|PPX|LPPX|FPPX) continue ;; esac; printf 'export %s=%q\n' $k "${V[$k]}"; done
    PH="$PPENV"; [ $h = gpu02 ] && [ -n "${V[LPPX]}" ] && PH="$PH ${V[LPPX]}"; [ $h = gpu03 ] && [ -n "${V[FPPX]}" ] && PH="$PH ${V[FPPX]}"
    printf 'export IMGID=%q\nexport PPENV=%q\n' $id "$PH"
    [ "${DRYRUN:-0}" = 1 ] && echo 'export DRYRUN=1'
  } > /tmp/claude-1000/-home-mikoskinen-gpu/c8e0bc3e-7a4c-491f-804b-e6ccde393dce/scratchpad/lq-env-$h-$NAME.sh
  scp -q /tmp/claude-1000/-home-mikoskinen-gpu/c8e0bc3e-7a4c-491f-804b-e6ccde393dce/scratchpad/lq-env-$h-$NAME.sh $h:$KD/env-$NAME.sh
done
rm -f /tmp/claude-1000/-home-mikoskinen-gpu/c8e0bc3e-7a4c-491f-804b-e6ccde393dce/scratchpad/lq-env-*-$NAME.sh
if [ "${DRYRUN:-0}" = 1 ]; then
  ssh gpu03 "cd $KD && . ./env-$NAME.sh && ./lq-run.sh $NAME-f x8f" 2>&1 | tail -4
  ssh gpu02 "cd $KD && . ./env-$NAME.sh && ./lq-run.sh $NAME x8l" 2>&1 | tail -4
  exit 0
fi
ssh gpu03 "cd $KD && . ./env-$NAME.sh && { nohup setsid ./lq-run.sh $NAME-f x8f > ~/gpu/ds41/exl3-test/runs/xdsm/lq-$NAME-f.out 2>&1 < /dev/null & }" > /dev/null 2>&1 < /dev/null
sleep 5
ssh gpu02 "cd $KD && . ./env-$NAME.sh && { nohup setsid ./lq-run.sh $NAME x8l > ~/gpu/ds41/exl3-test/runs/xdsm/lq-$NAME.out 2>&1 < /dev/null & }" > /dev/null 2>&1 < /dev/null
echo "$(date '+%T') started $NAME: $(for k in IMG CUT XFLAGS LINK CELLS; do printf '%s=%s ' $k "${V[$k]}"; done) PPENV=[$PPENV] leader+[${V[LPPX]}] follower+[${V[FPPX]}] SWX=${V[SWX]:-} HOLD=${V[HOLD]:-0}"
