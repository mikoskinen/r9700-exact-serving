#!/bin/bash
# mk-a8b-sidecar.sh (DRAFTER track round 144, levers A8D + folds + A8K on BEST's served sidecar) -- MDIR/OUT = the node's served weight
# sidecar KEEP (default p30t-i8-twin.rad: the 562 P30t int8 twins '#pf' of layers 0-39 + 43 entries of the drafter DLW) with the DSpark
# stages' attention linears q_a / q_b / output_a.g0-7 / output_b of blk.40-42 MADE as rtn int8 + bf16 [1 x 128] (a8d-i8.recipe) in place
# of the DLW's q8_0 copies, + the three attn_kv as int8 TWINS '<blk.4N.attn_kv.weight>#pf' (a8k-kv.recipe; the DLW's q8_0 attn_kv stays
# for the context pass). = mk-a8k-sidecar.sh's set with the P30t twins kept beside it (BEST's start serves ONE sidecar, p30t-i8-twin.rad).
# Two rad-sidecar runs from THIS host's own container (a sidecar serves only the container it was written from), no card, ~1-2 min:
#   (1) the kv twins alone into TW (--twin), (2) the recipe's 33 entries + --keep KEEP narrowed to '*#pf' (the trunk twins), dspark.fc,
#   blk.4?.ffn_* and blk.4?.attn_kv.weight (10 DLW entries) + --keep TW. Expected entries: KEEP 605 - 33 + 33 + 3 = 608.
# Check: with KEEP=dspark-dlw-q8_0-vis.rad (no '#pf' entries) and TW=dspark-a8k-i8-vis-kvtwin.tmp.rad it rebuilds mk-a8k-sidecar.sh's file.
# Run on each node of the pair with the tag image (MDIR / MFILE as mk-w8s-sidecar.sh: gpu02 official-vis, gpu03 plain):
#   IMG=radiance-local:ds41-devpf-a0fa1b26 bash mk-a8b-sidecar.sh
# The drafter's ops are declared on the leader's ranks only; on a node whose container lacks the plain blk.40-42 weights the run fails
# and nothing is written -- FALLBACK=link then hard-links KEEP under OUT (zero bytes: the follower case, one SIDEC name for both nodes).
set -uo pipefail
IMG=${IMG:?IMG=radiance-local:ds41-devpf-...}
HOSTN=$(hostname -s)
MDIR=${MDIR:-$HOME/models/ds41-exl3}
case $HOSTN in
  gpu02) MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw-official-vis.rad} ;;
  *)     MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw.rad} ;;
esac
KEEP=${KEEP:-p30t-i8-twin.rad}; OUT=${OUT:-p30t-i8-a8b.rad}; KD=$(dirname $(readlink -f $0)); TW=${TW:-${OUT%.rad}-kvtwin.tmp.rad}
[ -s "$MDIR/$MFILE" ] && [ -s "$MDIR/$KEEP" ] && [ -s "$KD/a8d-i8.recipe" ] && [ -s "$KD/a8k-kv.recipe" ] || { echo "$HOSTN: missing $MDIR/$MFILE, $MDIR/$KEEP or a recipe in $KD"; exit 1; }
[ -e "$MDIR/$OUT" ] && [ "${FORCE:-0}" != 1 ] && { echo "$HOSTN: $MDIR/$OUT exists (FORCE=1 overwrites)"; exit 1; }
FREE=$(df -BG --output=avail $MDIR | tail -1 | tr -dc 0-9); NEED=$(( $(stat -c %s $MDIR/$KEEP) / 1073741824 + 2 ))
[ "$FREE" -ge "$NEED" ] || { echo "$HOSTN: only ${FREE} GB free in $MDIR (want >= $NEED)"; exit 1; }
fb() { if [ "${FALLBACK:-}" = link ]; then ln -f $MDIR/$KEEP $MDIR/$OUT && echo "$HOSTN: FALLBACK link: $MDIR/$OUT = $KEEP"; fi; exit 1; }
run() { docker run --rm --network none --cpus ${CPUS:-8} --user $(id -u):$(id -g) -v $MDIR:/models -v $KD:/rcp:ro --entrypoint /opt/radiance/bin/rad-sidecar $IMG "$@"; }
LOG=$MDIR/${OUT%.rad}.log
run /models/$MFILE -o /models/$TW --recipe /rcp/a8k-kv.recipe --twin 'blk.4?.attn_kv.weight' -v > $MDIR/${OUT%.rad}-kvtwin.log 2>&1 ||
  { rm -f $MDIR/$TW; echo "$HOSTN: rad-sidecar (twins) failed: $(tail -3 $MDIR/${OUT%.rad}-kvtwin.log | tr '\n' ' ' | cut -c1-400)"; fb; }
run /models/$MFILE -o /models/$OUT.tmp --recipe /rcp/a8d-i8.recipe --keep /models/$KEEP --keep-only '*#pf' --keep-only 'dspark.fc.weight' \
  --keep-only 'blk.4?.ffn_*' --keep-only 'blk.4?.attn_kv.weight' --keep /models/$TW -v > $LOG 2>&1 ||
  { rm -f $MDIR/$OUT.tmp $MDIR/$TW; echo "$HOSTN: rad-sidecar failed: $(tail -3 $LOG | tr '\n' ' ' | cut -c1-400)"; fb; }
mv -f $MDIR/$OUT.tmp $MDIR/$OUT; rm -f $MDIR/$TW
echo "$HOSTN: $MDIR/$OUT $(stat -c %s $MDIR/$OUT) B (KEEP $(stat -c %s $MDIR/$KEEP) B) md5 $(md5sum < $MDIR/$OUT | cut -c1-8): $(tail -1 $LOG | cut -c1-300)"
