#!/bin/bash
# nextmxb.sh (MXFP4 TP8 agent 2, 26.11.) = PREFILL TEAM READY-4 (16:25): the clean MXB test, two starts on radiance-local:ds41-pt-mxb-ef81e284 (one layer
# over ds41-vram-m1xo2: the MXB libr4d in its own home). Common form: expert parallel (ETP 0, the kit default) as START 4 / 26 ran it (cut 10,32,
# pools 9728 / 16384), the body VRAM-fed by lever BLP on both nodes (BODY_LAYERS 20 + HEAT_BODY_PIN 1), XO off, STAMP 0.
# ARM=A: a8 (A8=1 = RADIANCE_HOME radiance-a8 + MX_A8 + P64_DS); ARM=B: MXB (RADIANCE_HOME radiance-mxb:radiance-a8:radiance + MX_CAP 65536 + MX_WPB 1).
# Cells: sw hb, c1 w0, cold 16k / 64k / 130k a1, cold 64k a2, gs a1x vs this start's OWN a1 (rule B per arm).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; ARM=${ARM:?ARM A or B}; RUN=${RUN:?RUN}
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold16000:a1 cold64000:a1 cold130000:a1 cold64000:a2 gs:a1x)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_HEAT_BODY_PIN=1 RADIANCE_STAGE_LINE=1'
if [ "$ARM" = A ]; then K='A8=1'; else K=''; V="RADIANCE_HOME=/opt/radiance/share/radiance-mxb:/opt/radiance/share/radiance-a8:/opt/radiance/share/radiance RADIANCE_DS41_MX_CAP=65536 RADIANCE_DS41_MX_WPB=1 $V"; fi
PREV=${PREV:?PREV} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/id/a1.jsonl bash $S/mxchain.sh $RUN "RIMG=radiance-local:ds41-pt-mxb-ef81e284 $K RADDB=\"$V\" CUTV=10,32 HPL=9728 HPF=16384" "${C[@]}"
