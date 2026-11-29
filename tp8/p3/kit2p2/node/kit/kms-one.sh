#!/bin/bash
# kms-one.sh NAME a|b|c (TEST round 5, 26.11.; DECODE READY 02:40 = lever KMS, QUEUE D136, COORD 03:43): lq338-tail's one-node form
# (tail-c.sh = lq336-one210a: env-hero1125-tp4-rel.sh, tp4ref, 210 W / -50 mV, mb one block a cell, no a1, no colds) on
# radiance-local:ds41-dev-f0e55bc7 without KVRAM_TAIL; a = KVRAM on, b = KVRAM on + RADIANCE_KVRAM_STORE16=1, c = KVRAM off.
# Cells: a warm c24 first (lq338: the first one-node cell runs +22 %), then c32, then c24 (labels overwrite: the second c24 is the read).
cd ~/gpu/ds41/tp8-s4/kit && . ./env-hero1125-tp4-rel.sh
export IMG=radiance-local:ds41-dev-f0e55bc7 IMGID=b7935826ac8f
case ${2:?a|b|c} in a) ;; b) export PPENV="$PPENV RADIANCE_KVRAM_STORE16=1" ;; c) export PPENV="$(echo "$PPENV" | sed 's/RADIANCE_KVRAM=1//g')" ;; *) exit 2 ;; esac
export TP4HOLD=0 CELLS=none MBCELLS=1 MBN="24 32 24" MBG=1 SKIPA1=1 CAPW=210 VOFF=-50 NOFANCHK=0 COOLTO=90
echo "KVRAM in env: $(echo "$PPENV" | grep -o 'RADIANCE_KVRAM[A-Z_0-9]*=[^ ]*' | tr '\n' ' ')"
exec ./lq-run.sh ${1:?NAME} tp4ref
