#!/bin/bash
# rcplus.sh RUN (DECODE round 140, 27.11. 22:5x; QUEUE D187; COORDINATOR 22:24 (A) asked for plus points): the residency curve's ONE plus
# point that exists under rule A at zero build = rcm7.sh at today's headroom 256 with mx177-rc's image / env (rcurve.sh c2e51ff7's
# exports) + three KV-side frees on BOTH nodes (each a later entry than the kit's own value, so it wins):
#   RADIANCE_KV_TOKENS=270336        (kit 1081344): the index groups page ~319k tokens instead of 1.28M: ~-110 MiB a card; a prompt
#                                     past the cap is refused (400) -- the cells reach 16k (served context = the owner's call, not this)
#   RADIANCE_KVRAM_SLOT_TOKENS=131072 (kit 262144): the two compressed groups' card slot caches halved: -72 MiB a card (c32's 32
#                                     requests hold ~37k prompt + generated tokens, inside 131072)
#   RADIANCE_PP_WIN_STEPS=4          (kit 6): the window pool's in-flight room 6 -> 4 steps: -171 MiB a follower card (DECODE ANSWER
#                                     08:56; a 16k cold has 4 chunks of <= 4,096)
# = ~+0.34 GiB a follower card (~+80 slab slots a rank), ~+0.3 a leader card. Run AFTER mx177-rc (PREV = its second start).
KD=/home/mikoskinen/gpu/ds41/tp8/dev/r140/kit; RUN=${1:?RUN}
OUT=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/rcplus-$RUN.out
export SIMG=radiance-local:ds41-m7-65e21259-99dd82c8-870a78b4 D3=2 XOS=0
export BOTHX="R4D_MXF_PAD4K=0 RADIANCE_DS41_MX1_MAX=64 RADIANCE_DS41_BI_DBAND=2 RADIANCE_DS41_DKV_GPIECE=2 RADIANCE_RGS_ROWS=64 RADIANCE_DS41_CP64=1 RADIANCE_DS41_ARGATHER_MAX=64 RADIANCE_PP_ARENA_RUNGS_HIGH=2560,3072,3584 RADIANCE_DS41_PF_OPS=3 RADIANCE_DS41_PF_EVERY=16 RADIANCE_KV_TOKENS=270336 RADIANCE_KVRAM_SLOT_TOKENS=131072 RADIANCE_PP_WIN_STEPS=4"
export LEADX="RADIANCE_DS41_DSPARK_SHORT=2,3,1,4 RADIANCE_DS41_DRO=/opt/radiance/share/radiance/dro/dro-dch-1116.txt"
unset FOLX XC
echo "$(date +%H:%M:%S) rcplus $RUN: rcm7-f.sh md5 $(md5sum < /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/rcm7-f.sh | cut -c1-8), image $SIMG" > $OUT
PREV=${PREV:-} RUN=$RUN bash /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/rcm7-f.sh $RUN 256 >> $OUT 2>&1
# the frees are read from the engine logs by rctab.py (KV pool MiB + kv_window blocks a node; mx167 follower: 936 MiB, 1912 blocks)
echo "$(date +%H:%M:%S) rcplus $RUN ended" >> $OUT
