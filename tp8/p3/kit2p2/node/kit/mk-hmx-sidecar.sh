#!/bin/bash
# mk-hmx-sidecar.sh (DRAFTER track round 178, lever HMX) -- MDIR/OUT = the node's served weight sidecar KEEP (default p30t-i8-w8s.rad = BEST's
# SIDEC: the 562 P30t int8 twins '#pf' + the 43 DLW q8_0 entries + W8S's markov twin, every entry kept byte for byte) + ONE made entry
# 'output.weight#pf' = the container's output.weight (q6_K) decoded and quantised to MXFP4 (fp4_e2m1*e8m0[1x32], rtn; --requant --twin), which
# deepseek41's lever HMX serves as the DSpark head under RADIANCE_DS41_DSPARK_HMX (the trunk's head keeps the container's q6_K). A sidecar
# serves only the container it was written from: run it on each node with its own container. One rad-sidecar run, no card, ~1-2 min, ~7.9 GB
# written (+352 MB over KEEP). Usage (NOT while a start serves on this node: it reads the container and writes ~7.9 GB = page cache):
#   IMG=radiance-local:ds41-drafter-hmx-01666678 bash mk-hmx-sidecar.sh       (gpu02 = the leader: makes p30t-i8-hmx.rad)
#   LINK=1 bash mk-hmx-sidecar.sh                                             (gpu03 = the follower: a hard link of KEEP as OUT, zero bytes;
#                                                                              the drafter + its head are the leader's alone)
# FORCE=1 overwrites OUT. Refuses unless the log lists KEEP's entries + 1 made (EXPECT overrides).
set -uo pipefail
HOSTN=$(hostname -s)
MDIR=${MDIR:-$HOME/models/ds41-exl3}
case $HOSTN in
  gpu02) MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw-official-vis.rad} ;;
  *)     MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw.rad} ;;
esac
KEEP=${KEEP:-p30t-i8-w8s.rad}; OUT=${OUT:-p30t-i8-hmx.rad}
[ -s "$MDIR/$MFILE" ] && [ -s "$MDIR/$KEEP" ] || { echo "$HOSTN: missing $MDIR/$MFILE or $MDIR/$KEEP"; exit 1; }
[ -e "$MDIR/$OUT" ] && [ "${FORCE:-0}" != 1 ] && { echo "$HOSTN: $MDIR/$OUT exists (FORCE=1 overwrites)"; exit 1; }
if [ "${LINK:-0}" = 1 ]; then ln -f $MDIR/$KEEP $MDIR/$OUT && echo "$HOSTN: LINK: $MDIR/$OUT = $KEEP ($(stat -c %h $MDIR/$OUT) links)"; exit $?; fi
FREE=$(df -BG --output=avail $MDIR | tail -1 | tr -dc 0-9); NEED=$(( $(stat -c %s $MDIR/$KEEP) / 1073741824 + 2 ))
[ "$FREE" -ge "$NEED" ] || { echo "$HOSTN: only ${FREE} GB free in $MDIR (want >= $NEED)"; exit 1; }
IMG=${IMG:?IMG=radiance-local:...}
LOG=$MDIR/${OUT%.rad}.log
docker run --rm --network none --cpus ${CPUS:-8} --user $(id -u):$(id -g) -v $MDIR:/models --entrypoint /opt/radiance/bin/rad-sidecar $IMG \
  /models/$MFILE -o /models/$OUT.tmp --quant 'output.weight=rtn:codes=fp4_e2m1,group=32,scale=e8m0' --requant --twin 'output.weight' \
  --keep /models/$KEEP -v > $LOG 2>&1 ||
  { rm -f $MDIR/$OUT.tmp; echo "$HOSTN: rad-sidecar failed: $(tail -3 $LOG | tr '\n' ' ' | cut -c1-400)"; exit 1; }
SUM=$(grep '^rad-sidecar: ' $LOG | tail -1)
MADE=$(echo "$SUM" | sed -n 's/.*: \([0-9]*\) entries of .*/\1/p'); KEPT=$(echo "$SUM" | sed -n 's/.* \([0-9]*\) entries kept from .*/\1/p')
TW=$(grep -c '^  output.weight#pf ' $LOG)
if [ "$MADE" != 1 ] || [ "$TW" != 1 ] || { [ -n "${EXPECT:-}" ] && [ "$KEPT" != "$EXPECT" ]; }; then
  rm -f $MDIR/$OUT.tmp; echo "$HOSTN: made $MADE (want 1, output.weight#pf lines $TW), kept $KEPT${EXPECT:+ (want $EXPECT)}: not written"; exit 1; fi
mv -f $MDIR/$OUT.tmp $MDIR/$OUT
echo "$HOSTN: $MDIR/$OUT $(stat -c %s $MDIR/$OUT) B (KEEP $(stat -c %s $MDIR/$KEEP) B) md5 $(md5sum < $MDIR/$OUT | cut -c1-8): made $MADE + kept $KEPT; $(grep '^  output.weight#pf ' $LOG | tr -s ' ' | cut -c1-200)"
