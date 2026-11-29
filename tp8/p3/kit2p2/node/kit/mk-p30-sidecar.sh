#!/bin/bash
# mk-p30-sidecar.sh (18.11.2026, tp8 loop PREFILL round 15; P30 (b), TESTQUEUE line 5's prep) -- run on EACH node (gpu02 and gpu03, in parallel),
# with the pair DOWN (it takes 16 cores for ~4-6 min): writes MDIR/p30-i8-all.rad from THIS node's own container (a sidecar serves only
# the container it was written from: the engine checks sidecar.container_bytes), holding
#   - every GGUF dense linear of layers 0-39 (562 entries: attn_q_a / q_b / kv / output_a.g0-7 / output_b, ffn_gate_up_shexp / down_shexp,
#     engram_kv at layers 1 / 14; q6_K / q5_K / q8_0 in the 2.25 file) decoded and requantised to int8 codes + a bf16 scale a [1 x 128]
#     (rad-sidecar --requant, rule rtn codes=i8 group=128 scale=bf16 = what deepseek41 lw() serves as gemm_nt_q i8a8 after quant_act_i8g), and
#   - the node's drafter DLW sidecar (the one its ov1 env names) copied in verbatim (--keep: the engine opens ONE sidecar file).
# The same file name on both nodes, so the start sets one SIDECAR=p30-i8-all.rad (kit lq-run.sh) for both.
# Needs: image radiance-local:ds41-devpf-50ded1b5 (= ds41-devstk-e4e74a57 + this rad-sidecar; serving files identical), the recipe
# p30-i8-all.recipe beside this script. FORCE=1 overwrites an existing output. Prints one summary line; full log in MDIR/p30-i8-all.log.
set -uo pipefail
IMG=${IMG:-radiance-local:ds41-devpf-50ded1b5}
KIT=${KIT:-$HOME/gpu/ds41/tp8-s4/kit}; REF=$KIT/ref/ov1
HOSTN=$(hostname -s)
MDIR=${MDIR:-$HOME/models/ds41-exl3}
case $HOSTN in
  gpu02) MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw-official-vis.rad} ;;
  *)     MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw.rad} ;;
esac
DLW=${DLW:-$(grep '^RADIANCE_WEIGHT_SIDECAR=' $REF/run-used/deepseek/deepseek.env | cut -d= -f2 | sed 's#^/models/##')}
OUT=${OUT:-p30-i8-all.rad}; RCP=${RCP:-$KIT/p30-i8-all.recipe}; CPUS=${CPUS:-16}
[ -s "$RCP" ] || { echo "no recipe $RCP"; exit 1; }
[ "$(md5sum < $RCP | cut -c1-8)" = "${RCPMD5:-6ca81f90}" ] || { echo "recipe $RCP md5 $(md5sum < $RCP | cut -c1-8), want ${RCPMD5:-6ca81f90}"; exit 1; }
[ -s "$MDIR/$MFILE" ] || { echo "no container $MDIR/$MFILE"; exit 1; }
[ -s "$MDIR/$DLW" ] || { echo "no DLW sidecar $MDIR/$DLW (from $REF's env)"; exit 1; }
[ -e "$MDIR/$OUT" ] && [ "${FORCE:-0}" != 1 ] && { echo "$MDIR/$OUT exists (FORCE=1 overwrites)"; exit 1; }
FREE=$(df -BG --output=avail $MDIR | tail -1 | tr -dc 0-9); [ "$FREE" -ge ${MINFREE:-12} ] || { echo "only ${FREE} GB free in $MDIR (want >= ${MINFREE:-12})"; exit 1; }
docker image inspect $IMG > /dev/null 2>&1 || { echo "no image $IMG on $HOSTN"; exit 1; }
t0=$(date +%s)
nice -n 19 docker run --rm --network none --cpus $CPUS --user $(id -u):$(id -g) -v $MDIR:/models -v $(dirname $RCP):/rcp:ro \
  --entrypoint /opt/radiance/bin/rad-sidecar $IMG /models/$MFILE -o /models/$OUT.tmp --requant --keep /models/$DLW \
  --recipe /rcp/$(basename $RCP) > $MDIR/${OUT%.rad}.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then rm -f $MDIR/$OUT.tmp; echo "$HOSTN: rad-sidecar exit $rc after $(( $(date +%s) - t0 )) s; tail of $MDIR/${OUT%.rad}.log:"; tail -5 $MDIR/${OUT%.rad}.log; exit 1; fi
mv -f $MDIR/$OUT.tmp $MDIR/$OUT
echo "$HOSTN: $MDIR/$OUT $(stat -c %s $MDIR/$OUT) B, md5 $(md5sum < $MDIR/$OUT | cut -c1-8), $(( $(date +%s) - t0 )) s, from $MFILE + kept $DLW: $(tail -1 $MDIR/${OUT%.rad}.log | cut -c1-260)"
