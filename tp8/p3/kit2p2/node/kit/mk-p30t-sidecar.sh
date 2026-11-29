#!/bin/bash
# mk-p30t-sidecar.sh (19.11.2026, tp8 loop PREFILL round 22; P30t = the int8 TWIN, FINDINGS F65's one-start bisection) -- run on EACH
# node (gpu02 and gpu03, in parallel), pair DOWN (16 cores, ~4-6 min, as mk-p30-sidecar.sh): writes MDIR/OUT from THIS node's own
# container (a sidecar serves only the container it was written from), holding
#   - the recipe's GGUF dense linears of layers 0-39 decoded and requantised to int8 codes + a bf16 scale a [1 x 128] (rad-sidecar
#     --requant, rule rtn codes=i8 group=128 scale=bf16), where every entry the TWIN globs match is written as '<name>#pf': a twin the
#     engine serves BESIDE the container's GGUF weight (both resident; deepseek41 under RADIANCE_DS41_TWIN issues it for prompt rows,
#     decode rows keep the GGUF launch); an entry no twin glob matches REPLACES the GGUF weight as before (every row int8), and
#   - the node's drafter DLW sidecar copied in verbatim (--keep; its blk.40+ names match no twin glob, so it is served as today).
# Two forms (FORM=):
#   f65  (default) OUT p30t-i8-f65.rad, recipe p30-i8-all.recipe (562 + DLW): attention + Engram as twins, the SHARED EXPERT as a plain
#        int8 replacement (every row: what lq172 ran) -- F65's bisection in ONE start: ds41_twin 0 = only the int8 shared expert,
#        1 / 2 / 4 / 8 = one twinned class on top of it (READY 'PREFILL round 22').
#   twin OUT p30t-i8-twin.rad, recipe p30-i8-all.recipe (562 + DLW): EVERY dense linear of layers 0-39 as a twin, the shared expert
#        too (bit 16, round 22 b) -- the clean twin (decode rows all GGUF) for the speed row.
#   twin20 OUT p30t-i8-twin20.rad, recipe p30-i8-l0-19.recipe (282 + DLW): FORM=twin for layers 0-19 only -- with lever PSK declared
#        (the published env) the twin acts below PSK's first layer only (80637ad / 6c4cd5f), so this holds no twin that never acts.
#   none OUT=<a twin file's name>: the node's DLW alone under that name (--keep, verbatim) -- e.g. on the LEADER (gpu02, the KV-limiting
#        node) with FORM=twin on the follower, so only the follower holds twins (its newcomer body is the c32 bound node's work).
#   off  OUT p30t-off-twin.rad: the RELEASE's own block-FP8 bytes (D8/p30-e4m3-official.rad, the side agent's) narrowed to attention +
#        Engram (482) and kept as TWINS + the DLW: P30o's form for prompt rows only (no requant, ~1 min, 4 cores; the shared expert GGUF).
#   offs OUT p30t-offs-twin.rad (PREFILL round 24, P30o r2 (c)): FORM=off + the release's shared expert (ffn_gate_up_shexp /
#        ffn_down_shexp of layers 0-39, 80) as twins too = every dense linear of layers 0-39 in the release's own bytes (562 + DLW);
#        needs an image whose deepseek41 serves an e8 shared-expert twin (ds41-pp-dev-pf 86816ba on: LinearFP8 `e8`, class 16).
# Needs an image whose bin/rad-sidecar has --twin (radiance-local:ds41-devpf-<the PREFILL round 22 image>). FORCE=1 overwrites.
set -uo pipefail
IMG=${IMG:?IMG=radiance-local:ds41-devpf-...}
KIT=${KIT:-$HOME/gpu/ds41/tp8-s4/kit}; REF=$KIT/ref/ov1
HOSTN=$(hostname -s)
MDIR=${MDIR:-$HOME/models/ds41-exl3}
case $HOSTN in
  gpu02) MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw-official-vis.rad} ;;
  *)     MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw.rad} ;;
esac
DLW=${DLW:-$(grep '^RADIANCE_WEIGHT_SIDECAR=' $REF/run-used/deepseek/deepseek.env | cut -d= -f2 | sed 's#^/models/##')}
FORM=${FORM:-f65}
case $FORM in
  f65)  OUT=${OUT:-p30t-i8-f65.rad};  RCP=${RCP:-$KIT/p30-i8-all.recipe};     RCPMD5=${RCPMD5:-6ca81f90} ;;
  twin) OUT=${OUT:-p30t-i8-twin.rad}; RCP=${RCP:-$KIT/p30-i8-all.recipe}; RCPMD5=${RCPMD5:-6ca81f90} ;;
  twin20) OUT=${OUT:-p30t-i8-twin20.rad}; RCP=${RCP:-$KIT/p30-i8-l0-19.recipe}; RCPMD5=${RCPMD5:-164b2a25} ;;
  off)  OUT=${OUT:-p30t-off-twin.rad}; D8=${D8:-$HOME/models/ds41-exl3-dense8}; OFF=${OFF:-p30-e4m3-official.rad} ;;
  offs) OUT=${OUT:-p30t-offs-twin.rad}; D8=${D8:-$HOME/models/ds41-exl3-dense8}; OFF=${OFF:-p30-e4m3-official.rad}; CPUS=4 ;;
  none) OUT=${OUT:?OUT=the twin file name the start sets}; CPUS=4 ;;
  *) echo "FORM is f65, twin, twin20, none, off or offs"; exit 1 ;;
esac
CPUS=${CPUS:-16}
# the trunk's attention + Engram linears (layers 0-39); never blk.40+ (the drafter's DLW entries)
TW=(--twin 'blk.[0-9].attn_*' --twin 'blk.[1-3][0-9].attn_*' --twin 'blk.[0-9].engram_kv.weight' --twin 'blk.[1-3][0-9].engram_kv.weight')
[ $FORM = twin ] || [ $FORM = twin20 ] || [ $FORM = offs ] && TW=(--twin 'blk.[0-9].*' --twin 'blk.[1-3][0-9].*')   # + the shared expert
if [ $FORM = off ] || [ $FORM = offs ]; then
  [ -s "$D8/$OFF" ] || { echo "no official sidecar $D8/$OFF"; exit 1; }
elif [ $FORM = none ]; then :
else
  [ -s "$RCP" ] || { echo "no recipe $RCP"; exit 1; }
  [ "$(md5sum < $RCP | cut -c1-8)" = "$RCPMD5" ] || { echo "recipe $RCP md5 $(md5sum < $RCP | cut -c1-8), want $RCPMD5"; exit 1; }
fi
[ -s "$MDIR/$MFILE" ] || { echo "no container $MDIR/$MFILE"; exit 1; }
[ -s "$MDIR/$DLW" ] || { echo "no DLW sidecar $MDIR/$DLW (from $REF's env)"; exit 1; }
[ -e "$MDIR/$OUT" ] && [ "${FORCE:-0}" != 1 ] && { echo "$MDIR/$OUT exists (FORCE=1 overwrites)"; exit 1; }
FREE=$(df -BG --output=avail $MDIR | tail -1 | tr -dc 0-9); [ "$FREE" -ge ${MINFREE:-12} ] || { echo "only ${FREE} GB free in $MDIR (want >= ${MINFREE:-12})"; exit 1; }
docker image inspect $IMG > /dev/null 2>&1 || { echo "no image $IMG on $HOSTN"; exit 1; }
t0=$(date +%s)
if [ $FORM = none ]; then
  nice -n 19 docker run --rm --network none --cpus 4 --user $(id -u):$(id -g) -v $MDIR:/models \
    --entrypoint /opt/radiance/bin/rad-sidecar $IMG /models/$MFILE -o /models/$OUT.tmp --keep /models/$DLW > $MDIR/${OUT%.rad}.log 2>&1
elif [ $FORM = off ]; then
  nice -n 19 docker run --rm --network none --cpus 4 --user $(id -u):$(id -g) -v $MDIR:/models -v $D8:/d8:ro \
    --entrypoint /opt/radiance/bin/rad-sidecar $IMG /models/$MFILE -o /models/$OUT.tmp \
    --keep /d8/$OFF --keep-only 'blk.*.attn_*' --keep-only 'blk.*.engram_kv.weight' --keep /models/$DLW "${TW[@]}" > $MDIR/${OUT%.rad}.log 2>&1
elif [ $FORM = offs ]; then
  nice -n 19 docker run --rm --network none --cpus 4 --user $(id -u):$(id -g) -v $MDIR:/models -v $D8:/d8:ro \
    --entrypoint /opt/radiance/bin/rad-sidecar $IMG /models/$MFILE -o /models/$OUT.tmp \
    --keep /d8/$OFF --keep-only 'blk.*.attn_*' --keep-only 'blk.*.engram_kv.weight' --keep-only 'blk.*.ffn_*_shexp.weight' \
    --keep /models/$DLW "${TW[@]}" > $MDIR/${OUT%.rad}.log 2>&1
else
  nice -n 19 docker run --rm --network none --cpus $CPUS --user $(id -u):$(id -g) -v $MDIR:/models -v $(dirname $RCP):/rcp:ro \
    --entrypoint /opt/radiance/bin/rad-sidecar $IMG /models/$MFILE -o /models/$OUT.tmp --requant --keep /models/$DLW "${TW[@]}" \
    --recipe /rcp/$(basename $RCP) > $MDIR/${OUT%.rad}.log 2>&1
fi
rc=$?
if [ $rc -ne 0 ]; then rm -f $MDIR/$OUT.tmp; echo "$HOSTN: rad-sidecar exit $rc after $(( $(date +%s) - t0 )) s; tail of $MDIR/${OUT%.rad}.log:"; tail -5 $MDIR/${OUT%.rad}.log; exit 1; fi
mv -f $MDIR/$OUT.tmp $MDIR/$OUT
NT=$(grep -c '#pf ' $MDIR/${OUT%.rad}.log); NS=$(grep -c 'shexp.weight ' $MDIR/${OUT%.rad}.log); ND=$(grep -c 'blk\.4[0-9]\.' $MDIR/${OUT%.rad}.log)
echo "$HOSTN: $MDIR/$OUT $(stat -c %s $MDIR/$OUT) B, md5 $(md5sum < $MDIR/$OUT | cut -c1-8), $(( $(date +%s) - t0 )) s, FORM $FORM: $NT twin lines, $NS shexp lines (plain), $ND drafter lines (kept, not twinned) -- want f65: 482 / 80 / 43, twin: 562 / 0 / 43, twin20: 282 / 0 / 43, off: 482 / 0 / 43, offs: 562 / 0 / 43 (its 80 shexp entries are twins), none: 0 / 0 / 43; $(tail -1 $MDIR/${OUT%.rad}.log | cut -c1-200)"
