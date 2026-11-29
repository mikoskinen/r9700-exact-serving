#!/bin/bash
# (dev1129 ALL 29.11.: = small/kit/small-up.sh with IMG default = the combined image (kit/TAG), its node files in gpu03:~/gpu/ds41/tp8/allkit/,
#  ARM Z = the owner's t8Z3 form (TP8, --num-speculative-tokens 0, coupling off: the TP8 base at the cards' cap) and CAPW = the cap gpu03's
#  8 cards have now (kit/capnow.sh, read-only) passed to gs-single.sh, whose check is caps == CAPW (default 210); nothing sets a cap)
# small-up.sh NAME (track small 29.11.2026; run FROM THE WORKSTATION after the owner releases gpu03 and the coordinator shipped the image with
# ship-small.sh) -- ONE engine --tp 8 on gpu03's 8 cards by the OWNER'S harness as it is (gs-scaling/gs-single.sh -> gs-cells.sh ->
# tp8/p3kit8/kit/mx4-qcell2.sh: the same docker line, watchers, switch sets and cells as his gs-t8Z / t8Z2 / t8Z3), sourced with the kit's
# env-t8S.sh (t8Z on the SMALL image; ARM S = coupling on, X = off). The kit files go to gpu03:~/gpu/ds41/tp8/allkit/; the run's files
# are the harness's ($T/runs/xdsm/tp8loop/NAME); read them with small-read.sh NAME. Never touches power / fans / OD / host settings
# (gs-single.sh only checks the 210 W caps); refuses when any container runs on gpu03 or the harness files changed since 29.11. 17:55.
# DRYRUN=1: read-only on gpu03 (docker ps / image inspect, md5s of the harness, free RAM / disk, model + sidecar files): prints every
# scp / ssh line it would run.   Env: ARM (S | X), TAKE (0 | 1: RADIANCE_DS41_FN4_TAKE_UNDECLARED=1 for the drop list), CELLS (override the cell list), IMG (default image/TAG), HARNESS_OK=1 (run on changed md5s)
set -u
NAME=${1:?NAME}
K=$(cd "$(dirname "$0")" && pwd); P=$(dirname $K)
IMG=${IMG:-$(cat $K/../TAG)}; ARM=${ARM:-S}; TAKE=${TAKE:-0}; DRY=${DRYRUN:-0}
L=$K/runs/$NAME; mkdir -p $L
say() { echo "$(date '+%F %T') SMALLUP $NAME $*" | tee -a $L/up.log; }
run() { if [ "$DRY" = 1 ]; then echo "DRYRUN would run: $*" | tee -a $L/dry.log; else eval "$@"; fi; }
no() { say "$( [ "$DRY" = 1 ] && echo 'DRYRUN NOTE' || echo REFUSED ): $*"; [ "$DRY" = 1 ] || exit 1; }
say "ARM $ARM, TAKE $TAKE, image $IMG, TP8 on gpu03 (gs-single.sh with env-t8S.sh)${DRY:+ (DRYRUN=$DRY)}"
case $ARM in S|X|Z) ;; *) say "ARM is S, X or Z"; exit 2 ;; esac
CAPL=$(bash $K/../capnow.sh gpu03) || no "gpu03 cards at mixed caps: $CAPL"
CW=$(echo "$CAPL" | grep -o "CAPW=[0-9]*" | cut -d= -f2); say "power (read-only): $CAPL -> CAPW=$CW for gs-single.sh; references t8Z3 / t8Z2 / the pair ran at 210 W / -50 mV: at another cap run ARM Z first and read S against it"
up=$(ssh -n -o ConnectTimeout=10 gpu03 "docker ps --format '{{.Names}}'" | tr '\n' ' ')
[ -n "${up// /}" ] && no "gpu03 runs [$up] (the owner's tests): free it first"
ssh -n gpu03 "docker image inspect $IMG > /dev/null 2>&1" || no "gpu03 has no $IMG yet (ship-all.sh gpu03)"
ssh -n gpu03 "test -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$NAME" && no "gpu03 already has the run dir tp8loop/$NAME"
# the owner's harness as read 29.11. 17:55 (the kit relies on its env names: TPN CARDS HPM ENVSET DROP_SWITCHES LXFLAGS CELLS_LIST IMG IMGID)
want="20f63e5b gs-scaling/gs-single.sh 6763bdc4 gs-scaling/gs-cells.sh 1c66ff79 gs-scaling/env/t8Z.sh fdb99b1a gs-scaling/env/t4Z.sh 1bc91ad2 tp8/p3kit8/kit/mx4-qcell2.sh"
have=$(ssh -n gpu03 "cd gpu/ds41 && for f in gs-scaling/gs-single.sh gs-scaling/gs-cells.sh gs-scaling/env/t8Z.sh gs-scaling/env/t4Z.sh tp8/p3kit8/kit/mx4-qcell2.sh; do echo \$(md5sum \$f | cut -c1-8) \$f; done" | tr '\n' ' ')
[ "$(echo $have)" = "$(echo $want)" ] && say "harness md5s as read 29.11.: $have" || { [ "${HARNESS_OK:-0}" = 1 ] && say "harness changed (HARNESS_OK=1): $have" || no "the owner's harness changed since 29.11. 17:55: [$have] vs [$want] (HARNESS_OK=1 runs anyway)"; }
say "gpu03: $(ssh -n gpu03 "free -g | awk '/^Mem/{print \"RAM \" \$2 \" GiB, available \" \$7 \" GiB\"}'; echo -n ', root disk free '; df -h --output=avail / | tail -1; echo -n ', model + sidecar + conf: '; ls -la ~/models/ds41-mx4/deepseek-v4.1-flash-1017-mxfp4-official.rad ~/models/ds41-mx4/p30t-i8-w8s-mx4.rad ~/models/ds41-mx4/dspark-conf.f32 2>&1 | awk '{printf \"%s %s; \", \$5, \$NF}'" | tr -d '\n')"
avail=$(ssh -n gpu03 "free -g | awk '/^Mem/{print \$7}'")
[ "${avail:-0}" -lt 300 ] && no "gpu03 has ${avail} GiB available (< 300: t8Z's start had 333 GiB available healthy, 179 GiB anon in the engine)"
CELLV=""; [ -n "${CELLS:-}" ] && CELLV="SMALL_CELLS=$(printf %q "$CELLS")"
run "ssh -n gpu03 'mkdir -p gpu/ds41/tp8/allkit' && scp -q $K/env-t8S.sh gpu03:gpu/ds41/tp8/allkit/"
run "ssh -n gpu03 \"cd gpu/ds41/gs-scaling && SMALL_IMG=$IMG SMALL_NAME=$NAME SMALL_ARM=$ARM SMALL_TAKE=$TAKE CAPW=$CW $CELLV setsid nohup bash -c '. \\\$HOME/gpu/ds41/tp8/allkit/env-t8S.sh && echo IMG \\\$IMG IMGID \\\$IMGID TPN \\\$TPN CARDS \\\$CARDS HPM \\\$HPM && bash gs-single.sh $NAME' > \\\$HOME/gpu/ds41/tp8/allkit/$NAME.out 2>&1 < /dev/null &\""
if [ "$DRY" = 1 ]; then
  # what the env file resolves to on gpu03 (read-only: a subshell sources it with the kit's copy streamed in, prints, exits)
  say "DRYRUN env on gpu03: $(ssh gpu03 "SMALL_IMG=$IMG SMALL_NAME=$NAME SMALL_ARM=$ARM SMALL_TAKE=$TAKE bash -c 'set -u; . /dev/stdin; echo NSPECX=\${NSPECX:-5} TPN=\$TPN CARDS=\$CARDS HPM=\$HPM IMG=\$IMG IMGID=\${IMGID:-none} DROP=\$DROP_SWITCHES REFA1=\$REFA1; echo LXFLAGS=\$LXFLAGS; echo ENVSET=\$ENVSET; echo CELLS=\$CELLS_LIST; echo PPENV-keys \$(echo \$PPENV | wc -w), RSA \$(echo \$PPENV | grep -oE \"RADIANCE_DS41_RSA=[0-9]\"), PRB \$(echo \$PPENV | grep -oE \"RADIANCE_PP_PRB=[0-9]\"), DQR \$(echo \$PPENV | grep -oE \"RADIANCE_DS41_DSPARK_DQR=[0-9]\"), NGP \${NGP:-unset}'" < $K/env-t8S.sh 2>&1 | tr '\n' ' ')"
  exit 0
fi
say "started; follow gpu03:gpu/ds41/exl3-test/runs/xdsm/tp8loop/$NAME/run.log (small-read.sh $NAME)"
