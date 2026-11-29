#!/bin/bash
cd ~/gpu/ds41/tp8-s4/kit && . ./env-hero1125-tp4-rel.sh
export PPENV="$(echo "$PPENV" | sed "s/RADIANCE_KVRAM=1//")" TP4HOLD=0 CELLS=none MBCELLS=1 MBN="16 24 32" MBG=1 SKIPA1=1 CAPW=210 VOFF=-50 NOFANCHK=0 COOLTO=90
echo "KVRAM in env: $(echo "$PPENV" | grep -c KVRAM)"
exec ./lq-run.sh lq336-one210b tp4ref
