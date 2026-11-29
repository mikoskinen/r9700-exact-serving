#!/bin/bash
# START 33 (after START 32): M5 without KVWIN = the milestone form (KV_TOKENS 4194304) + KVRAM slot 1052672 + LEND + LEND_PAIR +
# ORPHAN_DROP; quick cells (stamped) + the pfx32 32-stream cell, then END. Compare with START 31 (pool / slot 262144).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx33-m5
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold64000:a1 cold130000:a1 c1:1:a c16:1:a c32:1:a cold64000:a2 c16:1:b)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=4194304 RADIANCE_KVRAM_SLOT_TOKENS=1052672 RADIANCE_KVRAM_LEND=1 RADIANCE_KVRAM_LEND_PAIR=1 RADIANCE_KVRAM_ORPHAN_DROP=1 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12'
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
KEEP=1 PREV=mx32-m6tw0 bash $S/mxchain.sh mx33-m5 "RIMG=radiance-local:ds41-vram-m1-41eedcb6 A8=1 STAMP=1 RADDB=\"$V\" CUTV=12,32 HPL=15360 HPF=13312 $M" "${C[@]}" &
CH=$!
until ssh -n gpu02 "grep -q 'QCELL mb c16-b' ~/$R/run.log 2>/dev/null || [ -e ~/$R/DONE ]"; do sleep 15; done
until ssh -n gpu02 "grep -qE 'QCELL (experts c16-b|cells done)' ~/$R/run.log 2>/dev/null || [ -e ~/$R/DONE ]"; do sleep 10; done
sleep 30
ssh -n gpu02 "[ -e ~/$R/DONE ] || { cd ~/gpu/ds41 && timeout 2400 python3 -I ~/gpu/ds41/tp8-s4/kit/pfx32.py ~/$R/pfx32 --prefixes 8 --streams 32 --depth 100000 --gen 256 > ~/$R/pfx32.txt 2>&1; tail -1 ~/$R/pfx32.txt; python3 -I ~/gpu/ds41/tp8-s4/kit/mx4-expstat.py ~/$R/pfx32/st-w0.json ~/$R/pfx32/st-w1.json 2>&1 | tail -1; docker logs deepseek 2>&1 | grep -E 'kvram|KSL|lend' | tail -4 | cut -c1-220; }"
ssh -n gpu02 "touch ~/$R/cmd/END"
wait $CH
