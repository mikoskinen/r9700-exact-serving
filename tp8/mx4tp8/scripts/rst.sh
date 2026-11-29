#!/bin/bash
# rst.sh RUN (MXFP4 TP8 agent 27.11. 11:5x; coordinator 11:14 (b) + 11:18 (2) + 11:44): the RUNTIME SWITCH TEST in ONE drifted container,
# logged as mx83-chk / mx118-chk83 (scripts/mxfv.sh: ds41-devpf-94f82828-mxf, {195, 571, 133664, ds41_bi 70}, leader SPAN_MIN 8192,
# PF_TIMELINE + PF_LAYERS 8192 + PF_OPS 2; STAMP 0 to spare gpu02's disk): baseline {kept} + an idle 131k cold, then one switch at a time
# away from and back to its kept value (POSTed on the leader, which carries it to the follower where the switch is the pair's), an idle
# 131k cold after each POST. Each toggle is ONE mx4-qcell2.sh call, so a refused value ends only that call (logged 'REFUSED') and the
# test goes on. Order: sphc_attn first, then the row-sharding switches, then the rest, then the follower-only FEL bits (pp_prb_x + 64:
# the leader's code does not read bit 64) and the boundary write 571 -> 1915 -> 571. a1 last. Read: split130.py on cutread.sh's copy.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:-${1:?RUN}}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN
O=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/rst-$RUN.log
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
# the baseline start: mxfv.sh with KEEP=1 runs its own cells, so give it the baseline only (C is set inside mxfv.sh: use a copy)
sed -e "s#^C=(.*#C=('sw:hb:{\"place_hb\":960}' c1:1:w0 \"sw:r:\$SR\" idle:5 cold130000:B0)#" -e 's#mxfv-relidx.sh#rst-relidx.sh#g' $S/mxfv.sh > $S/rst-mxfv.sh
grep -q "cold130000:B0" $S/rst-mxfv.sh || { echo "C line not replaced"; exit 1; }
(SIMG=radiance-local:ds41-devpf-94f82828-mxf PRBX=571 EXTRA_SW='"ds41_bi":70' LEADX="RADIANCE_SCHED_SPAN_MIN=8192" STAMPX=0 KEEP=1 \
 EXTRA_B="RADIANCE_PP_PF_TIMELINE=1 RADIANCE_DS41_PF_LAYERS=8192 RADIANCE_DS41_PF_OPS=2" RUN=$RUN bash $S/rst-mxfv.sh $RUN > $O.mxfv 2>&1 &)
until ssh -n gpu02 "grep -q 'QCELL cold 130000 B0' $R/run.log 2>/dev/null || [ -e $R/DONE ]"; do sleep 10; done
ssh -n gpu02 "[ -e $R/DONE ]" && { echo "start ended before the baseline cold"; exit 1; }
echo "$(date +%H:%M:%S) baseline B0 done" >> $O
tog() { # LABEL JSON
  ssh -n gpu02 "cd ~/gpu/ds41/tp8-s4/kit && ./mx4-qcell2.sh $RUN 'sw:$1:$2' idle:5 cold130000:$1" > /tmp/rst-$$.txt 2>&1; rc=$?
  if [ $rc = 0 ] && grep -q "QCELL cold 130000 $1" /tmp/rst-$$.txt; then echo "$(date +%H:%M:%S) $1 $2 ok: $(grep -oE '"ttft": [0-9.]+' /tmp/rst-$$.txt | tail -1)" >> $O
  else echo "$(date +%H:%M:%S) $1 $2 REFUSED / failed rc $rc: $(grep -E 'sw |refused|error' /tmp/rst-$$.txt | tail -2 | cut -c1-200)" >> $O; fi; }
tog SA3 '{"ds41_sphc_attn":3}'; tog SA0 '{"ds41_sphc_attn":0}'; tog SA195 '{"ds41_sphc_attn":195}'
tog SP0 '{"ds41_sphc":0}'; tog SP768 '{"ds41_sphc":768}'
tog SG1 '{"ds41_sphc_seg":1}'; tog SG4 '{"ds41_sphc_seg":4}'
tog PK0 '{"ds41_psk":0}'; tog PK4 '{"ds41_psk":4}'
tog X3 '{"pp_prb_x":3}'; tog X571a '{"pp_prb_x":571}'; tog X0 '{"pp_prb_x":0}'; tog X571b '{"pp_prb_x":571}'
tog AH3000 '{"arena_hold":3000}'; tog AH0 '{"arena_hold":0}'
tog NY1 '{"stage_noyield":1}'; tog NY0 '{"stage_noyield":0}'
tog BG1 '{"pp_bg_room":1}'; tog BG0 '{"pp_bg_room":0}'
tog HB0 '{"place_hb":0}'; tog HB960 '{"place_hb":960}'
tog TI1 '{"sched_tail_inner":1}'; tog TI133664 '{"sched_tail_inner":133664}'
tog BI6 '{"ds41_bi":6}'; tog BI70 '{"ds41_bi":70}'
tog XS3 '{"pp_xo_skip":3}'; tog XS0 '{"pp_xo_skip":0}'
tog F635 '{"pp_prb_x":635}'; tog F571 '{"pp_prb_x":571}'; tog F1915 '{"pp_prb_x":1915}'; tog F571z '{"pp_prb_x":571}'
ssh -n gpu02 "cd ~/gpu/ds41/tp8-s4/kit && REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx60-mxk/id/a1m.jsonl ./mx4-qcell2.sh $RUN gs:a1v" 2>&1 | grep -E "QCELL identity" >> $O
ssh -n gpu02 "touch $R/cmd/END"; until ssh -n gpu02 "[ -e $R/DONE ]"; do sleep 5; done
echo "$RUN rst ended $(date +%H:%M:%S)" >> $O
