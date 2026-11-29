#!/bin/bash
# p3dry.sh NAME (MXFP4 TP8 agent 2, 26.11.; coordinator 19:0x): THE P3 DRY CHECK on today's 8 cards as ~/gpu/ds41/tp8/p3/README.md section 7 writes
# it (leader TP4 on gpu02, S2 then S1 as two TP4 processes on gpu03's four cards with host pools 15360; image ds41-p3-cf0a40ad-9b3a905e), after
# PREV's DONE; cells a1 / loadid32 / a1b / cold 16k / 64k x2 / 130k (texts vs 35b05c4b / 29099ff3 / 07145608 / af79d11e), then p3-read.sh all, then
# p3-down.sh, then a DONE marker (coordinator 20:2x: image ds41-p3-4c232507-857b19c8, the kit's p3-up.sh, EDITS='1=RADIANCE_PP_COLOC_AFTER=2'),
# then a DONE marker in gpu02 tp8loop/NAME so the next pair start's chain can wait on it. Link S1 <-> S2: EDITS (default: the kit's tcp).
NAME=${1:?NAME}; K=/home/mikoskinen/gpu/ds41/tp8/p3/kit; O=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/p3-$NAME
mkdir -p $O
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q')" ] && [ -z "$(ssh -n gpu03 'docker ps -q')" ]; do sleep 10; done
echo "$(date +%T) p3-up $NAME"
IMG=${P3IMG:-radiance-local:ds41-p3-4c232507-857b19c8} S2_BUSES='c4:00 9d:00 48:00 03:00' S1_BUSES='c4:00 9d:00 48:00 03:00' X2='--gpu-headroom-mib 16640 --host-pool-mib 15360' \
  X1='--gpu-headroom-mib 256 --host-pool-mib 15360' bash ${UPSCRIPT:-$K/p3-up.sh} $NAME > $O/up.out 2>&1; rc=$?
tail -5 $O/up.out | cut -c1-300
if grep -q 'HEALTHY' $O/up.out; then
  # coordinator 19:4x (REVIEW.md F1 / F2): a resume cell (coldnr = the same prompt again without a prefix reset) under the posted switches
  # (pp_snap_head 1), then the same pair under pp_snap_head 0, so a resume that differs from cold names its arm
  bash $K/p3-cells.sh $NAME gs:a1 loadid32:l32 gs:a1b cold16000:c16k cold64000:c64k cold64000:c64kb cold130000:c130k coldnr64000:c64kr \
    'sw:snap0:{"pp_snap_head":0}' cold64000:c64k0 coldnr64000:c64kr0 > $O/cells.out 2>&1
  grep -l 'aborts code 4' $O/*.out 2>/dev/null && echo 'P3 FINDING F2 seen (code-4 receive abort)'
  grep -E 'QCELL (cold|identity|loadid|gs)' $O/cells.out | cut -c20-260
  bash $K/p3-read.sh $NAME all > $O/read-all.out 2>&1
fi
bash $K/p3-down.sh $NAME > $O/down.out 2>&1; cat $O/down.out | cut -c1-300
bash $K/p3-read.sh $NAME all > $O/read-all-after.out 2>&1
ssh -n gpu02 "mkdir -p gpu/ds41/exl3-test/runs/xdsm/tp8loop/$NAME && touch gpu/ds41/exl3-test/runs/xdsm/tp8loop/$NAME/DONE"
echo "$NAME ended up-rc $rc $(date +%T)"
