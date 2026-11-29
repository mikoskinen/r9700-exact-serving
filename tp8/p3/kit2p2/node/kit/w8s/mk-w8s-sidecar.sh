#!/bin/bash
# mk-w8s-sidecar.sh (DRAFTER round 112, lever W8S) -- MDIR/OUT = the node's served weight sidecar KEEP (default p30t-i8-twin.rad: the
# P30t int8 twins + the drafter DLW) copied verbatim + markov_w2's int8 TWIN 'dspark.markov_w2.weight#pf' (w8s-succ.recipe: rtn
# codes=i8 group=256 scale=bf16 = one bf16 scale a 256-wide row; +33.4 MB) made from THIS host's own container (a sidecar serves only
# the container it was written from). One rad-sidecar run (--recipe + --twin + --keep), 4 cores, no card, ~1 min. deepseek41 declares
# the twin only under RADIANCE_DS41_WALK_W8=0 / 1 (leader env); without it the file serves exactly as KEEP.
# Run on each node of the pair (the leader needs it; the follower gets the same name so one SIDEC serves both):
#   IMG=radiance-local:ds41-devpf-d91b9af8 bash mk-w8s-sidecar.sh      (MDIR / MFILE as mk-p30t-sidecar.sh: gpu02 official-vis, gpu03 plain)
# If THIS host's container has no plain 'dspark.markov_w2.weight' the run fails and nothing is written (FALLBACK=link then hard-links
# KEEP under OUT: zero bytes, the follower case). FORCE=1 overwrites OUT.
set -uo pipefail
IMG=${IMG:?IMG=radiance-local:ds41-devpf-...}
HOSTN=$(hostname -s)
MDIR=${MDIR:-$HOME/models/ds41-exl3}
case $HOSTN in
  gpu02) MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw-official-vis.rad} ;;
  *)     MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw.rad} ;;
esac
KEEP=${KEEP:-p30t-i8-twin.rad}; OUT=${OUT:-p30t-i8-w8s.rad}; KD=$(dirname $(readlink -f $0))
RCP=$KD/w8s-succ.recipe
[ -s "$MDIR/$MFILE" ] && [ -s "$MDIR/$KEEP" ] && [ -s "$RCP" ] || { echo "$HOSTN: missing $MDIR/$MFILE, $MDIR/$KEEP or $RCP"; exit 1; }
[ -e "$MDIR/$OUT" ] && [ "${FORCE:-0}" != 1 ] && { echo "$HOSTN: $MDIR/$OUT exists (FORCE=1 overwrites)"; exit 1; }
LOG=$MDIR/${OUT%.rad}.log
docker run --rm --network none --cpus 4 --user $(id -u):$(id -g) -v $MDIR:/models -v $KD:/rcp:ro --entrypoint /opt/radiance/bin/rad-sidecar $IMG \
  /models/$MFILE -o /models/$OUT.tmp --recipe /rcp/w8s-succ.recipe --twin 'dspark.markov_w2.weight' --keep /models/$KEEP -v > $LOG 2>&1
rc=$?
if [ $rc -ne 0 ] || [ ! -s $MDIR/$OUT.tmp ]; then
  rm -f $MDIR/$OUT.tmp
  echo "$HOSTN: rad-sidecar exit $rc: $(tail -3 $LOG | tr '\n' ' ' | cut -c1-400)"
  if [ "${FALLBACK:-}" = link ]; then ln -f $MDIR/$KEEP $MDIR/$OUT && echo "$HOSTN: FALLBACK link: $MDIR/$OUT = $KEEP (no twin)"; fi
  exit 1
fi
mv -f $MDIR/$OUT.tmp $MDIR/$OUT
echo "$HOSTN: $MDIR/$OUT $(stat -c %s $MDIR/$OUT) B (KEEP $(stat -c %s $MDIR/$KEEP) B) md5 $(md5sum < $MDIR/$OUT | cut -c1-8): $(grep -i "markov_w2" $LOG | tail -1 | cut -c1-200) | $(tail -1 $LOG | cut -c1-200)"
