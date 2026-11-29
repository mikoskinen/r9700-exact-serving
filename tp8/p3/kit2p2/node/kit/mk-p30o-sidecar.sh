#!/bin/bash
# mk-p30o-sidecar.sh (19.11.2026, tp8 loop PREFILL round 21; P30o's first pair row) -- run on EACH node (gpu02 and gpu03), pair DOWN or idle
# (copies bytes only: ~7 GB read, ~1 min at disk speed, 4 cores): writes MDIR/p30o-official-noshexp.rad = the coordinator side agent's
# ~/models/ds41-exl3-dense8/p30-e4m3-official.rad (562 x fp8_e4m3*e8m0[32x32], the release's own dense bytes) WITHOUT its 80 shared-expert
# entries (ffn_gate_up_shexp / ffn_down_shexp: LinearFP8 does not serve the release's 32-block form yet) = 482 entries, joined with THIS
# node's drafter DLW sidecar (the one its ov1 env names) -- both kept verbatim (rad-sidecar --keep twice, --keep-only narrowing the first).
# The engine opens ONE sidecar; the same file name on both nodes, so a start sets one SIDECAR=p30o-official-noshexp.rad for both.
# Needs: image radiance-local:ds41-devpf-466a063d (its bin/rad-sidecar has --keep-only / a repeatable --keep). FORCE=1 overwrites.
# Prints one summary line; full log in MDIR/p30o-official-noshexp.log.
set -uo pipefail
IMG=${IMG:-radiance-local:ds41-devpf-466a063d}
KIT=${KIT:-$HOME/gpu/ds41/tp8-s4/kit}; REF=$KIT/ref/ov1
HOSTN=$(hostname -s)
MDIR=${MDIR:-$HOME/models/ds41-exl3}; D8=${D8:-$HOME/models/ds41-exl3-dense8}
case $HOSTN in
  gpu02) MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw-official-vis.rad} ;;
  *)     MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw.rad} ;;
esac
DLW=${DLW:-$(grep '^RADIANCE_WEIGHT_SIDECAR=' $REF/run-used/deepseek/deepseek.env | cut -d= -f2 | sed 's#^/models/##')}
OUT=${OUT:-p30o-official-noshexp.rad}; OFF=${OFF:-p30-e4m3-official.rad}
[ -s "$MDIR/$MFILE" ] || { echo "no container $MDIR/$MFILE"; exit 1; }
[ -s "$MDIR/$DLW" ] || { echo "no DLW sidecar $MDIR/$DLW (from $REF's env)"; exit 1; }
[ -s "$D8/$OFF" ] || { echo "no official sidecar $D8/$OFF"; exit 1; }
[ -e "$MDIR/$OUT" ] && [ "${FORCE:-0}" != 1 ] && { echo "$MDIR/$OUT exists (FORCE=1 overwrites)"; exit 1; }
FREE=$(df -BG --output=avail $MDIR | tail -1 | tr -dc 0-9); [ "$FREE" -ge ${MINFREE:-10} ] || { echo "only ${FREE} GB free in $MDIR (want >= ${MINFREE:-10})"; exit 1; }
docker image inspect $IMG > /dev/null 2>&1 || { echo "no image $IMG on $HOSTN"; exit 1; }
t0=$(date +%s)
nice -n 19 docker run --rm --network none --cpus 4 --user $(id -u):$(id -g) -v $MDIR:/models -v $D8:/d8:ro \
  --entrypoint /opt/radiance/bin/rad-sidecar $IMG /models/$MFILE -o /models/$OUT.tmp \
  --keep /d8/$OFF --keep-only 'blk.*.attn_*' --keep-only 'blk.*.engram_kv.weight' --keep /models/$DLW > $MDIR/${OUT%.rad}.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then rm -f $MDIR/$OUT.tmp; echo "$HOSTN: rad-sidecar exit $rc after $(( $(date +%s) - t0 )) s; tail of $MDIR/${OUT%.rad}.log:"; tail -5 $MDIR/${OUT%.rad}.log; exit 1; fi
mv -f $MDIR/$OUT.tmp $MDIR/$OUT
n=$(grep -c '^  .* kept from ' $MDIR/${OUT%.rad}.log); ns=$(grep '^  .* kept from ' $MDIR/${OUT%.rad}.log | grep -c '_shexp\.')
echo "$HOSTN: $MDIR/$OUT $(stat -c %s $MDIR/$OUT) B, md5 $(md5sum < $MDIR/$OUT | cut -c1-8), $(( $(date +%s) - t0 )) s, $n entries kept ($ns shexp: want 0; want 482 + the DLW's 43 = 525) from $OFF + $DLW: $(tail -1 $MDIR/${OUT%.rad}.log | cut -c1-200)"
