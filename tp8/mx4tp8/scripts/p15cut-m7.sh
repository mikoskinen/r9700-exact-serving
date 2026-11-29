#!/bin/bash
# p15cut-a.sh (MXFP4 TP8 agent 27.11. 14:2x) = p15cut-f.sh with fn4 pp_prb_x 6011 (FLH) + pp_send_ash 0 (the drift fix); use SIMG=radiance-local:ds41-devpf-db11ffbc-mxf.
# p15cut.sh RUN CUT (prefill15 27.11., END-phase owner; COORDINATOR 06:43 (2)) -- ONE pair start of the night's kept form at another
# --pp-cut: cone layers moved from the follower to the leader, whose links idle (and TFL fills its tail) during the follower's END.
# = the pair agent's scripts/mxfv.sh (the LOGGED milestone-2 form as ngchk.sh runs it: radiance-local:ds41-devpf-94f82828-mxf, MXF D3=1,
#   XO 8, fn4 {ds41_sphc_attn 195, pp_prb_x 571, sched_tail_inner 133664, ds41_bi 70, pp_bg_room 0, arena_hold 0, stage_noyield 0},
#   leader RADIANCE_SCHED_SPAN_MIN=8192, PIE 3000, SPAN_TAIL 0, follower FAL 3) with these and only these changes:
#   CUTV = CUT (10,30 / 10,29 / 10,28; 10,31 = the reference); STAMP=0 (no AQL stamps: the stager / PF / P22 / PRB copy lines stay on);
#   SIDECX = p108-rsa-w8s-mx4-1028.rad for 10,28 .. 10,30 (gpu02: LEAN CUT=10,28 = blk.0-9 + 28-42 + dspark, built 27.11. 06:58, md5
#   185596ab, a superset for 10,29 / 10,30 as the 12,32 file served 10,32; gpu03: ONE hard link of its 10,32 lean follower sidecar, which
#   holds 10-31 -- the script makes it if missing, no space), p108-rsa-w8s-mx4-1031.rad for 10,31;
#   FOLX / LEADX = extra follower / leader env (READY-6 arm B: FOLX=RADIANCE_PP_PRB_LAYERS=18 -- the follower's PRB body = layers 10-17,
#   layers 18-19 stream in the body passes' idle link, their slots keep cone units for the END);
#   BOTHX = extra env on both nodes (READY-7: RADIANCE_STAGE_FIRST_NOW=1 = lever PXS);
#   XC = extra cells before the a1 (word-split; READY-6 arm B: lever SA on / off in process for the 16k's 2048-row body passes);
#   cells: c1, c16 x2, c32 (fresh state), idle colds 16k x2, 64k, 130k, 16k, straight 16k, a1 vs the MXF reference, loadid32 LAST.
# DATA (done 27.11.): gpu02's sparse leader copy holds layers 28, 29, 30 (rebuilt from the release + EXL3 official-vis planes; sha256 =
# gpu03's own range = gpu02's read-back: cut30/writelayers.out). The script checks each needed leader layer is not a hole.
# Read: bash ~/gpu/ds41/tp8/prefill15/tools/cutread.sh RUN (END terms + both nodes' last-pass / fill lines) vs START 90 (TTFT, unlogged)
# and START 88 / this kit's 10,31 run (terms, logged).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; K=/home/mikoskinen/gpu/ds41/tp8/loop/kit; P=/home/mikoskinen/gpu/ds41/tp8/prefill15
RUN=${1:?RUN}; CUT=${2:?CUT 10,30 / 10,29 / 10,28 / 10,31}; C1=${CUT#*,}
IMG=${SIMG:-radiance-local:ds41-devpf-94f82828-mxf}; D3V=${D3:-1}; XOS=${XOS:-8}
case $C1 in 28|29|30) SIDE=p108-rsa-w8s-mx4-1028.rad;; 31) SIDE=p108-rsa-w8s-mx4-1031.rad;; *) echo "CUT $CUT: no sidecar planned"; exit 1;; esac
for h in gpu02 gpu03; do ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { echo "$h: no $IMG"; exit 1; }; done
ssh -n gpu02 "test -s ~/models/ds41-mx4-lead/$SIDE" || { echo "gpu02: no ~/models/ds41-mx4-lead/$SIDE"; exit 1; }
ssh -n gpu03 "test -s ~/models/ds41-mx4/$SIDE || ln ~/models/ds41-mx4/p108-rsa-w8s-mx4.rad ~/models/ds41-mx4/$SIDE; ls -li ~/models/ds41-mx4/$SIDE ~/models/ds41-mx4/p108-rsa-w8s-mx4.rad" || { echo "gpu03: no $SIDE"; exit 1; }
Z=$(head -c 1048576 /dev/zero | md5sum | cut -d" " -f1)
for L in $(seq $C1 30); do
  A=$(python3 -c "import json; print(json.load(open('$P/cut31/mx4-L$L.json'))['ranges'][0][0])")
  ssh -n gpu02 "dd if=\$HOME/models/ds41-mx4-lead/deepseek-v4.1-flash-1017-mxfp4-official.rad iflag=skip_bytes,count_bytes skip=$A count=1048576 bs=1M status=none | md5sum" | grep -q "$Z" && { echo "gpu02: leader layer $L looks empty"; exit 1; }
done
sed 's/^ SIDECX=p30t-i8-w8s-mx4.rad \\$/ SIDECX=${SIDECX:-p30t-i8-w8s-mx4.rad} \\/' $K/mx4-relidx.sh > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/p15m7-relidx.sh
[ "$(diff $K/mx4-relidx.sh /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/p15m7-relidx.sh | grep -c '^[<>]')" = 2 ] || { echo "mx4-relidx.sh changed: the SIDECX line not found once"; exit 1; }
X='"pp_prb_x":497531,"sched_tail_inner":133664,"ds41_bi":119,"pp_bg_room":1159729216,"arena_hold":300000,"stage_noyield":0,"pp_send_ash":0'; DR7='{"sched_row_cap":64,"pp_merge":0,"dspark_conf":123006330,"draft_short_blk":4,"draft_occ":17,"draft_dcap":4,"ds41_e2":35,"ds41_wmk":40019,"ds41_argather":64,"dspark_mhr":17237759,"drafter_bf":120}'
SR="{\"ds41_sphc_attn\":195,$X}"
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:r:$SR" "sw:dr:$DR7" c16:1:v1 c16:1:v2 c32:1:v1
   idle:5 cold16000:V1 idle:5 cold16000:V2 idle:5 cold64000:V1 idle:5 cold130000:V1 idle:5 cold16000:V3 coldnc16000:VS ${XC:-} gs:a1v loadid32:V)
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=$XOS RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1 RADIANCE_DS41_RSA=1 RADIANCE_DS41_RSA_MIN_ROWS=4096 RADIANCE_DS41_MXF=1 R4D_MXF_D3=$D3V RADIANCE_DS41_MXF_CHAIN=0${BOTHX:+ $BOTHX}"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
L="RADDL=\"RADIANCE_PP_PRB_IDLE_MS=3000 RADIANCE_PP_SPAN_TAIL=0 RADIANCE_SCHED_SPAN_MIN=8192${LEADX:+ $LEADX}\" "
ENVS="XFPPX=\"RADIANCE_PP_FOL_ARENA=3${FOLX:+ $FOLX}\" MXAD=\"env file RADIANCE_DS41_DRO\" ${L}SIDECX=$SIDE RIMG=$IMG A8=1 STAMP=0 RADDB=\"$V\" CUTV=$CUT HPL=${HPL:-15360} HPF=${HPF:-16384} $M"
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
cd /home/mikoskinen/gpu/ds41/tp8/loop || exit 1
eval "env $ENVS bash /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/p15m7-relidx.sh $RUN" > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out 2>&1
tail -1 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out | cut -c1-140
REFA1=${REFM:-/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx60-mxk/id/a1m.jsonl} bash $S/mxwait2.sh $RUN "${C[@]}"; rc=$?
for h in gpu02:deepseek gpu03:deepseek-fol; do ssh -n ${h%%:*} "docker logs ${h#*:} 2>&1 | grep -E 'layer ranges RADIANCE_DS41_LAYERS|mover: .*slab slots|lever TFL: [0-9]+ units|lever PRB: LEAVE|lever RSA \(tp8' | cut -c1-230 | tail -6"; done
[ "${KEEP:-0}" = 1 ] || ssh -n gpu02 "touch gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/cmd/END"
until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/DONE ]"; do sleep 5; done
echo "$RUN ended rc $rc $(date +%H:%M:%S)"
