#!/bin/bash
# tail-c.sh (TEST round 4, 26.11.; TESTQUEUE 21:35 / READY ADDENDUM 21:35): lq336-one210a's one-node form (KVRAM on, 210 W, mb one block a cell)
# + RADIANCE_KVRAM_TAIL=1 in PPENV = arm c of the KVRAM tail-rule A/B. Cells c24, c32, then c16 (not first).
cd ~/gpu/ds41/tp8-s4/kit && . ./env-hero1125-tp4-rel.sh
export PPENV="$PPENV RADIANCE_KVRAM_TAIL=1" TP4HOLD=0 CELLS=none MBCELLS=1 MBN="24 32 16" MBG=1 SKIPA1=1 CAPW=210 VOFF=-50 NOFANCHK=0 COOLTO=90
echo "KVRAM in env: $(echo "$PPENV" | grep -o 'RADIANCE_KVRAM[A-Z_]*=[^ ]*' | tr '\n' ' ')"
exec ./lq-run.sh ${1:-lq338-tail} tp4ref
