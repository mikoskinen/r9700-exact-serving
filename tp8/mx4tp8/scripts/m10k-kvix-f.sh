#!/bin/bash
# m10k-kvix-f.sh RUN (KVIX, 28.11. ~12:xx; owner ~11:00 'aloita taman koodaus' = the index keys to host memory, lever KVIX)
# = m10k-kv-f.sh (fc79ce63, KVFIX's kit) with the image and the KVIX env only:
#   SIMG default radiance-local:ds41-dev-kvix-b9edb704 (one layer FROM ds41-dev-ars-6fdcc290, 441 layers on gpu02) = bin 9af60f7f (ds41-pp-dev-kvix
#     = ds41-pp-dev-advns 02713a6b's program + KVIX), libr4d 402f0bc5 (ds41-pp-dev-lib-kvix = 57ef05fe's 83bde413 + KVIX), deepseek41.so 0ac1b995
#     (ds41-pp-dev-arch-kvix = e3f42b5a's 99dd82c8 + KVIX); with RADIANCE_KVIX unset each is its base's program (host declares equal).
#   + RADIANCE_KVIX=1 (both nodes): deepseek41 declares kv_index_r* host-backed in the STRICT class (rad_kv_group_host_backed_all): every
#     block in a pinned host mirror a rank, an on-card slot cache of KVIXSLOT tokens a group; every sequence of a step (decode too) wholly
#     resident before the pass, a slot pinned while a live sequence reads it, idle / prefix-cached sessions only in the mirror (their
#     unpinned slots reused oldest first), other lanes' pins released only for room. libr4d's index_score (every form) and entry_store
#     mxfp4 address a block through the residency map (exact: the same bytes).
#   + RADIANCE_KVIX_SLOT_TOKENS=${KVIXSLOT:-4194304} (both nodes; 4 Mi tokens = 32 x 131k in flight): 640 MiB a leader card (160 B a token),
#     480 MiB a follower card (120 B). The latent's slot cache (KVSLOT 524288) and the id space (KVT 25165824) as KVFIX's.
#   KV a card [E]: leader 4.70 -> ~1.68 GiB, follower 3.72 -> ~1.48 GiB (window 435 / 457 MiB + maps 290 MiB + slot caches);
#   pinned host a node [E]: leader 54.4 -> ~69.5 GiB, follower ~65.8 GiB (32.7M: KVT=32700000 -> ~90 / ~85 GiB).
# m10k-kv-f.sh RUN (KVFIX, 28.11. ~11:1x; owner 10:4x 'korjaa kv asiat ja kaynnista uusiksi', 10:5x '25 [M] kuitenkin varmaan minimi')
# = m10k-phs-f.sh (4efbbeab, the FINAL MILESTONE's frozen kit) with the KV env / host pools only:
#   KVT (default 25165824 = 24 Mi tokens): RADIANCE_KV_TOKENS 1081344 -> KVT (both nodes): the KVRAM id space (latent in the pinned host
#     mirrors, 2304 B a token a node; the index keys + residency maps stay on the card: 166 B a token a leader card, 126 a follower card,
#     arch/deepseek41 comp_group: only the latent groups are host-backed). mx207-agx's 1.28M id space let 11 of 32 sessions run
#     (room gate on kv_index_r2, 25-27 waiting).
#   KVSLOT (default 524288): RADIANCE_KVRAM_SLOT_TOKENS 262144 / the STACK's 131072 -> KVSLOT (both): the on-card slot cache, 576 B a token
#     a card; a prompt step makes its whole sequence resident (residency.cpp step 4), 131072 held < 1 p90 session (mx207: 833M prompt
#     blocks read in place, 4,050 sequence evictions in 26 min).
#   HPL / HPF defaults 15360 / 16384 -> 20480 / 20480 MiB a rank: the slab gives ~3.9 / ~3.0 GiB a card to the KV pool, the host pool
#     takes the units it no longer holds.
#   DRYRUN=2: the node DRYRUN (lq-run.sh checks + docker lines on both nodes) instead of DRYRUN=1's echo.
# m10k-phs.sh RUN (DECODE round 145, QUEUE D179 lever PHS) = PREFILL's devpf/r129/m10k.sh (1cbc5d47: the FINAL MILESTONE's form = the kept
# form m10 + D196 + XPZ + K = CBD + BVD + CBL, COORDINATOR 07:43) with TWO changes: (1) SIMG's default = radiance-local:ds41-dev-phs-02713a6b
# (bin 21c15288 = ds41-pp-dev-advns 02713a6b = PREFILL's 1acc2cea merged + D200 CWR's code off + lever PHS; with fn4 stage_noyield's bit
# 512 clear it is 1acc2cea's program; libr4d 57ef05fe = the kept form's m10 lib); (2) before loadid32 an in-process A/B on fn4 stage_noyield
# (each node's own; the follower takes the leader's value and ignores PHS's bit): A {0} = the milestone, B {512} = lever PHS on the leader
# (a BGH-held newcomer's head's first routed layers pre-staged at lever SA's place while the hold lasts), A B A B, each arm c16 x2 + c32 x1
# (BGH holds only while the decode lanes run <= 16 requests: c16 is PHS's cell); then gs:a1p and loadid32 LAST, both under {512}.
# The milestone cells before the A/B are m10k.sh's exactly (they read the final milestone itself on this image). Every other line = m10k.sh.
# m10k.sh RUN (PREFILL round 129, 28.11.; QUEUE P172, COORDINATOR 07:36: 'hand the kept form's fn4 / env to MXFP4 TP8') = the KEPT FORM's frozen kit
# mx4tp8/scripts/m9c-xpz-f.sh (542c8537 = DECODE's r144/kit/m9c-xpz.sh: milestone 10 + D196 + XPZ) with ONE switch, CBK (default 1):
#   CBK=1 = + lever CBD + BVD + CBL = mx200-cbl's arm K on the kept form: on BOTH nodes RADIANCE_DS41_PP_TBAND=1 (the plugin's tail band: the
#   leader declares layer 30 too) and the band's sidecar p108-rsa-w8s-mx4-1028.rad (the leader's layer-30 data checked as cblrun.sh does); the
#   LEADER also RADIANCE_PP_TAIL_BAND=6 RADIANCE_PP_BAND_MAX_ROWS=4160 RADIANCE_PP_BAND_LEND=1 (CBL: layer 30's static weights lent to the slab
#   while no band pass is in flight); the kept switch adds "pp_tband":6 and pp_prb_x PRBX + 16777216 (BVD). Image: SIMG must carry CBL's bin
#   (1acc2cea, md5 0db5680d), default radiance-local:ds41-devpf-1acc2cea-ars (= ds41-dev-ars-6fdcc290 + that bin; its libr4d d2655ce1 =
#   the kept form's 57ef05fe less R4D_AR_TRACE=2, so CBK=0 on it = the kept form's program).
#   CBK=0 = m9c-xpz-f.sh exactly (its sidecar, no band envs, its switches; SIMG then as you give it).
# Not in it: PF timelines / step logs (unlogged milestone cells, as m9c-xpz-f.sh); LRL (fn4 pp_prb_x + 33554432: not kept, mx197 / mx200).
# m9c-xpz.sh RUN (DECODE round 144, QUEUE D201 lever XPZ, zero build): = mx4tp8/scripts/m9c-f.sh (md5 aea32eff, the frozen m9.sh the kept form runs) with ONE change:
# MXENV's RADIANCE_XPREFETCH=1 -> RADIANCE_XPREFETCH=${XPV:-0} on both nodes (the env file). XPV=1 = m9c-f.sh exactly. Why: with RADIANCE_DS41_XP unset the plugin
# links no layer, so the core's expert prefetch predicts nothing, yet it holds its ring (the budget's 'expert prefetch 32.00 MiB') + one hardware queue
# (35.3 MiB; ~6 with lever CWR) a card and records 2 tape host steps a routed layer (xp_step / xp_mark, no-ops). Every other line = m9c-f.sh.
# m9.sh RUN (MXFP4 TP8 agent 28.11. 02:2x; coordinator 02:1x): the MILESTONE-9 start = DECODE's ars.sh 3d7415a9 (frozen ars2-f.sh: m7s + ARS / ARS2 / COU)
# with m7s's UNLOGGED MILESTONE cells (130k / 64k / 16k x2, straights, loadid32 last), KB7 = m7s's + pp_prb_x PRBX (rkf's winner, required) +
# pp_cold_bg 1 + aql_waitk 0 (as every rkr / rkf arm), no FOLX (PRB_WINDOW = a T2 log: unlogged cells), SIMG = the m9 image
# (required; ARS2 is set on with it).
# ars.sh RUN (DECODE round 141, 28.11. 01:0x; QUEUE D189 lever ARS): the KEPT FORM m7s (= tp8/dev/r140/kit/m7s.sh 4aa2550e, ran as mx180-m7s: milestone 7
# + KVRAM_SLOT_TOKENS 131072 + WIN_STEPS 4 + AQL_CODE_USE 1 + SHADOW 8, unlogged) on the ARS image radiance-local:ds41-dev-ars-7a35d6ba (= m7's image
# + libr4d.so e7af57fd: 870a78b4 + lever ARS) with, on BOTH nodes (ARS, default):
#   R4D_AR_SHARE=21299200 (every four-rank P2P bf16 collective key below 4,160 x 5,120 and ar_gather_4rank's f32 keys up to half of it on ONE
#   instance: A -183.5 MiB a follower card, -66.0 a leader card, out of the declare's 739 / 623) and R4D_AR_TRACE=1 (one stderr line per AR
#   instance built: its MiB by part, the card's free VRAM before / after; one per op key the share moved -- startup only, log-only).
# ARS='' = the same image with neither (= 870a78b4's behaviour: keys, launches, arguments).
# + lever COU step 2 (QUEUE D165, zero build; COU, default): RADIANCE_AQL_PRELOAD_SKIP = the modules mx180-m7s's code-use lines read as NEVER
#   launched on any card of the node over all its milestone cells (leader 114 keys = 164.80 MiB a card, list md5 7e90cc7f; follower 120 keys
#   = 177.61 MiB, 41ce173a; tp8/dev/r141/cou/skip-*.txt): the preload leaves them unloaded, a first launch loads one and WARNS ('launched from
#   a module RADIANCE_AQL_PRELOAD_SKIP left unloaded'). COU='' = every module preloaded (as mx180).
# Short cells (the quick screen of the kept form,
# mx180-m7s's cell names): c1 w0, kept, dr, a1x, c16 x3, c32 x2, idle cold 16k x2, loadid32 LAST. Everything else = m7s.sh below.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; K=/home/mikoskinen/gpu/ds41/tp8/loop/kit; RUN=${RUN:-${1:?RUN}}
PRBX=${PRBX:?PRBX = rkf winner pp_prb_x}; CBK=${CBK:-1}
[ "$CBK" = 1 ] && SIMG=${SIMG:-radiance-local:ds41-dev-kvix-b9edb704}   # KVIX: the PHS image's program + KVIX (bin 9af60f7f, lib 402f0bc5, plugin 0ac1b995)
: ${SIMG:?SIMG = the m9 image}; ARS2=${ARS2- R4D_AR_SHARE_SLOT=2}
# HRL=N (default unset = off, like-for-like with mx180-m7s): the LEADER's --gpu-headroom-mib N (MXLX, as rcnode.sh's l2304; the later flag wins)
# = a zero-build margin for the low-VRAM line (DRAFTER NOTE 00:35: leader card 0 under ~24-30 MiB free -> +15 us a dependent launch; mx180-m7s
# ran card 0 at 29 MiB through its c16 cells): HRL=320 keeps ~64 MiB more free on every leader card out of the ~231 MiB a card ARS + COU free.
[ -n "${HRL:-}" ] && export MXLX="--gpu-headroom-mib $HRL${MXLX:+ $MXLX}"
# HRF=N (default unset = off): the FOLLOWER's --gpu-headroom-mib N (MXFX, as rcnode.sh's f2304): mx180-m7s's follower least free was 142 / 168 /
# 168 / 168 MiB over the run at 256, so HRF=192 gives each follower card 64 MiB of slab (~15 slots; the follower's GiB = the c32 / prefill GiB,
# FINDINGS DECODE NOTE 01:12: A c32 ~+0.4 %) and leaves >= ~78 MiB free.
[ -n "${HRF:-}" ] && export MXFX="--gpu-headroom-mib $HRF${MXFX:+ $MXFX}"
# Image (round 141 later, QUEUE D190 lever ARS2): radiance-local:ds41-dev-ars-6fdcc290 (= m7 + libr4d d2655ce1 = ARS + ARS2) when BOTH nodes have it,
# with ARS2 on (R4D_AR_SHARE_SLOT=2: the shared AR instance at half a message a slot, mHC's streams gather in 2 pieces above 2,080 rows;
# ARS2='' = off); else radiance-local:ds41-dev-ars-7a35d6ba (ARS only) with ARS2 off. SIMG overrides (then ARS2 only if you set it).
if [ -z "${SIMG:-}" ]; then
  if ssh -n gpu02 "docker image inspect radiance-local:ds41-dev-ars-6fdcc290 > /dev/null 2>&1" && \
     ssh -n gpu03 "docker image inspect radiance-local:ds41-dev-ars-6fdcc290 > /dev/null 2>&1"; then
    SIMG=radiance-local:ds41-dev-ars-6fdcc290; ARS2=${ARS2- R4D_AR_SHARE_SLOT=2}
  else
    SIMG=radiance-local:ds41-dev-ars-7a35d6ba; ARS2=''
  fi
fi
ARS2=${ARS2:-}; [ "${ARS-unset}" = "" ] && ARS2=''
echo "ars.sh: image $SIMG, ARS='${ARS- R4D_AR_SHARE=21299200 R4D_AR_TRACE=1}' ARS2='$ARS2' COU=${COU-on} HRL=${HRL:-off} HRF=${HRF:-off}"
IMG=$SIMG; CUT=${CUTV:-10,31}
if [ "$CBK" = 1 ]; then SIDE=${SIDECX:-p108-rsa-w8s-mx4-1028.rad}; else SIDE=${SIDECX:-p108-rsa-w8s-mx4-1031.rad}; fi
echo "m10k.sh: CBK=$CBK sidecar $SIDE"
[ "${DRYRUN:-0}" = 1 ] || for h in gpu02 gpu03; do ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { echo "$h: no $IMG"; exit 1; }; done
# CBK=1 (P170 / P172, = cblrun.sh 03320538): the band layer's data on the leader (as tband.sh LCHK=30) and the sidecar on both nodes
if [ "$CBK" = 1 ] && [ "${DRYRUN:-0}" != 1 ]; then
  TB=$(( ${CUT#*,} - 1 ))
  ssh -n gpu02 "test -s ~/models/ds41-mx4-lead/$SIDE" || { echo "gpu02: no ~/models/ds41-mx4-lead/$SIDE"; exit 1; }
  ssh -n gpu03 "test -s ~/models/ds41-mx4/$SIDE" || { echo "gpu03: no ~/models/ds41-mx4/$SIDE (the hard link of p108-rsa-w8s-mx4.rad)"; exit 1; }
  Z=$(head -c 1048576 /dev/zero | md5sum | cut -d" " -f1)
  for LL in $TB 30; do
    A=$(python3 -c "import json; print(json.load(open('/home/mikoskinen/gpu/ds41/tp8/prefill15/cut31/mx4-L$LL.json'))['ranges'][0][0])")
    ssh -n gpu02 "dd if=\$HOME/models/ds41-mx4-lead/deepseek-v4.1-flash-1017-mxfp4-official.rad iflag=skip_bytes,count_bytes skip=$A count=1048576 bs=1M status=none | md5sum" | grep -q "$Z" && { echo "gpu02: leader layer $LL looks empty"; exit 1; }
  done
fi
B=${KB:-'{"ds41_sphc_attn":195,"pp_prb_x":59,"sched_tail_inner":133664,"ds41_bi":70,"pp_bg_room":0,"arena_hold":0}'}
# CBK=1: the kept switch with pp_tband 6 (CBD; = the start's RADIANCE_PP_TAIL_BAND=6) and pp_prb_x + 16777216 (BVD), as mx200-cbl's arm K
if [ "$CBK" = 1 ]; then PX=$((PRBX + 16777216)); TBS='"pp_tband":6,'; else PX=$PRBX; TBS=''; fi
KB7='{'$TBS'"ds41_sphc_attn":195,"pp_prb_x":'$PX',"sched_tail_inner":133664,"ds41_bi":119,"pp_bg_room":1159729216,"arena_hold":300000,"stage_noyield":0,"pp_send_ash":0,"aql_waitk":0,"pp_cold_bg":1}'
DR7=${DR:-'{"sched_row_cap":64,"pp_merge":0,"dspark_conf":123006330,"draft_short_blk":4,"draft_occ":17,"draft_dcap":4,"ds41_e2":35,"ds41_wmk":40019,"ds41_argather":64,"dspark_mhr":17237759,"drafter_bf":120}'}
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:kept:$KB7" "sw:dr:$DR7" gs:a1x c16:1:u1 c16:1:u2 c16:1:u3 c32:1:u1 c32:1:u2
   idle:5 cold130000:U1 idle:5 cold64000:U1 idle:5 cold16000:U1 idle:5 cold130000:U2 idle:5 cold64000:U2 idle:5 cold16000:U2
   coldnc130000:US coldnc64000:US coldnc16000:US
   'sw:pa1:{"stage_noyield":0}' c16:1:pa1 c16:1:pa1b c32:1:pa1 'sw:pb1:{"stage_noyield":512}' c16:1:pb1 c16:1:pb1b c32:1:pb1
   'sw:pa2:{"stage_noyield":0}' c16:1:pa2 c16:1:pa2b c32:1:pa2 'sw:pb2:{"stage_noyield":512}' c16:1:pb2 c16:1:pb2b c32:1:pb2
   gs:a1p loadid32:U)
if [ "$CBK" = 1 ]; then TBV=' RADIANCE_DS41_PP_TBAND=1'; TBL='RADIANCE_PP_TAIL_BAND=6 RADIANCE_PP_BAND_MAX_ROWS=4160 RADIANCE_PP_BAND_LEND=1 '; else TBV=''; TBL=''; fi
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=${KVT:-25165824} RADIANCE_KVRAM_SLOT_TOKENS=${KVSLOT:-524288} RADIANCE_KVIX=1 RADIANCE_KVIX_SLOT_TOKENS=${KVIXSLOT:-4194304} R4D_MX_DJ=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=0 RADIANCE_PP_PRB=1 RADIANCE_DS41_RSA=1 RADIANCE_DS41_RSA_MIN_ROWS=4096 RADIANCE_DS41_MXF=1 R4D_MXF_D3=2 RADIANCE_DS41_MXF_CHAIN=0 R4D_MXF_PAD4K=0 RADIANCE_DS41_MX1_MAX=64 RADIANCE_DS41_BI_DBAND=2 RADIANCE_DS41_DKV_GPIECE=2 RADIANCE_RGS_ROWS=64 RADIANCE_DS41_CP64=1 RADIANCE_DS41_ARGATHER_MAX=64 RADIANCE_PP_ARENA_RUNGS_HIGH=2560,3072,3584${TBV}${STACK- RADIANCE_KVRAM_SLOT_TOKENS=${KVSLOT:-524288} RADIANCE_PP_WIN_STEPS=4 RADIANCE_AQL_CODE_USE=1}${ARS- R4D_AR_SHARE=21299200 R4D_AR_TRACE=1}${ARS2}"
M="MXENV=\"RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=${XPV:-0} RADIANCE_LOG_STEPS${SHADOW- RADIANCE_PLACE_SHADOW_SLOTS=8}\""
COUL=3df15435de92,1d661184cca5,0a9303569f2e,1c8aab11a588,97cb6e3da45d,6155b6d537d8,043d8f31473b,e09cf21536ec,634681baac2b,0d0ecbc33ac8,8031409c3ab1,63be7ad52e72,ed9f19897a5e,8caa1d0494dc,b549835f409c,be14261a54d1,094b3167760b,2012572ff767,a0be205127d0,51eecd45065f,16b0f3708229,2c350d29bea3,0dd856a7d117,8f395ed7ff1f,197fb507b8a2,7f4529c49315,b4ee8dcfb197,f54917f6c55f,82a4f4fe15a3,ec9c21832ea3,6b7599248fe4,b3655a8f52c2,0c4aa3a000f3,cf2ac61bbb1c,a94e333bf94a,efbd212ab184,80e22d7d45e0,9bcbb6a3a2b3,7728d3e89a10,46544a812d09,766a8bab7143,f9b9344a7731,80a0cabe19cb,fb15f6c9e932,38d4bc93072c,30585b4117be,3cfc993cf732,7430176a646a,c4cb3b0d2bd0,6947da39479d,fbd1fa0f0a2b,68ae130eaf90,7bb77b593a4f,8dcb6a0f38eb,2d2d3042af75,a3268db4b992,f661331e299a,0ebc716ffa33,fb3e457bb7b8,256634e954c4,7efaa61d8fc8,10242b94408a,9c969c8a7f68,43a819702e6d,71c6ac27cf11,3d737f4b9731,b22c6184827a,fcfc0406df13,28105cccf6d4,48adb7e22ce6,a30a5be5178f,deb7a1254310,f226f4c854a5,1b752c6c9f2b,a20208660439,0d9e2c3c740d,fdf8772a74b3,16b756d55b77,afae5b9e8505,d8a14e5caa77,0d66b9797629,ae0fa2298145,996e42ca9ed2,831be86cfaf7,70d52ba181dd,44f85fa5f061,7c1055c12355,7b9b1fb2882e,b3fd3853ad5f,f5c23ee2ac90,4297dcf746ad,d60a6d6c8612,d31d5b39144c,d6f1103eb47e,a39141987ad3,fc8ebbd7cc80,8913e553e07d,f9907bb91214,dadfdfa0e255,c94ee0cb87b5,6ef1637f8d19,27892c1eb2ef,9d74a8ab4554,336238747a5b,0480d37c4e9b,113b5959c9e7,85854f1ff171,3f57603177a6,1fd1ea671e86,208fbb517534,c1096867cf74,2a1d97bf78c2,2e3c03d3eb77,11b56c26ffa4
COUF=3df15435de92,1d661184cca5,0a9303569f2e,1c8aab11a588,97cb6e3da45d,8270d8ae29df,6155b6d537d8,043d8f31473b,e09cf21536ec,634681baac2b,0d0ecbc33ac8,8031409c3ab1,63be7ad52e72,ed9f19897a5e,8caa1d0494dc,23920e61d9d9,b549835f409c,be14261a54d1,094b3167760b,2012572ff767,a0be205127d0,51eecd45065f,16b0f3708229,2c350d29bea3,0dd856a7d117,8f395ed7ff1f,197fb507b8a2,7f4529c49315,b4ee8dcfb197,f54917f6c55f,82a4f4fe15a3,ec9c21832ea3,6b7599248fe4,b3655a8f52c2,0c4aa3a000f3,cf2ac61bbb1c,a94e333bf94a,efbd212ab184,80e22d7d45e0,9bcbb6a3a2b3,7728d3e89a10,46544a812d09,4d43c9f92e08,766a8bab7143,f9b9344a7731,80a0cabe19cb,fb15f6c9e932,38d4bc93072c,30585b4117be,3cfc993cf732,7430176a646a,c4cb3b0d2bd0,6947da39479d,fbd1fa0f0a2b,68ae130eaf90,7bb77b593a4f,8dcb6a0f38eb,2d2d3042af75,a3268db4b992,f661331e299a,0ebc716ffa33,fb3e457bb7b8,256634e954c4,7efaa61d8fc8,10242b94408a,9c969c8a7f68,43a819702e6d,71c6ac27cf11,3d737f4b9731,b22c6184827a,fcfc0406df13,28105cccf6d4,48adb7e22ce6,a30a5be5178f,deb7a1254310,f226f4c854a5,1b752c6c9f2b,5ffaa705bb43,a20208660439,0d9e2c3c740d,fdf8772a74b3,16b756d55b77,b2e59fe541a0,afae5b9e8505,d8a14e5caa77,0d66b9797629,ae0fa2298145,996e42ca9ed2,831be86cfaf7,70d52ba181dd,44f85fa5f061,7c1055c12355,7b9b1fb2882e,38b854015798,b3fd3853ad5f,f5c23ee2ac90,4297dcf746ad,d60a6d6c8612,d31d5b39144c,d6f1103eb47e,a39141987ad3,fc8ebbd7cc80,8913e553e07d,f9907bb91214,dadfdfa0e255,c94ee0cb87b5,6ef1637f8d19,27892c1eb2ef,9d74a8ab4554,336238747a5b,0480d37c4e9b,113b5959c9e7,85854f1ff171,3f57603177a6,1fd1ea671e86,208fbb517534,c1096867cf74,2a1d97bf78c2,2e3c03d3eb77,11b56c26ffa4
L="RADDL=\"${TBL}RADIANCE_PP_PRB_IDLE_MS=3000 RADIANCE_PP_SPAN_TAIL=0 RADIANCE_SCHED_SPAN_MIN=8192 RADIANCE_DS41_DSPARK_SHORT=2,3,1,4 RADIANCE_DS41_DRO=/opt/radiance/share/radiance/dro/dro-dch-1116.txt${COU- RADIANCE_AQL_PRELOAD_SKIP=$COUL}\" "
ENVS="XFPPX=\"RADIANCE_PP_FOL_ARENA=3${COU- RADIANCE_AQL_PRELOAD_SKIP=$COUF}${FOLX:+ $FOLX}\" MXAD=\"env file RADIANCE_DS41_DRO\" ${L}SIDECX=$SIDE RIMG=$IMG A8=1 STAMP=0 RADDB=\"$V\" CUTV=$CUT HPL=${HPL:-20480} HPF=${HPF:-20480} $M"
if [ "${DRYRUN:-0}" = 1 ]; then echo "IMG $IMG"; echo "ENVS $ENVS"; echo "MXLX ${MXLX:-} MXFX ${MXFX:-}"; printf '%s\n' "${C[@]}"; exit 0; fi
if [ "${DRYRUN:-0}" = 2 ]; then echo "IMG $IMG"; echo "ENVS $ENVS"; echo "MXLX ${MXLX:-} MXFX ${MXFX:-}"; cd /home/mikoskinen/gpu/ds41/tp8/loop || exit 1; eval "env DRYRUN=1 $ENVS bash $K/mx4-relidxu.sh $RUN"; exit $?; fi
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
cd /home/mikoskinen/gpu/ds41/tp8/loop || exit 1
eval "env $ENVS bash $K/mx4-relidxu.sh $RUN" > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out 2>&1
tail -1 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out | cut -c1-140
# the unlogged check: these must be ABSENT in both containers' env
for h in gpu02:deepseek gpu03:deepseek-fol; do
  until ssh -n ${h%%:*} "docker inspect ${h#*:} > /dev/null 2>&1"; do sleep 5; done
  echo "${h%%:*} log envs present (want none): $(ssh -n ${h%%:*} "docker inspect ${h#*:} --format '{{range .Config.Env}}{{println .}}{{end}}'" | grep -E '^(RADIANCE_AQL_STAMP=[1-9]|RADIANCE_AQL_STAMP_DRAIN|RADIANCE_PP_STAMPS|RADIANCE_DEBUG_MISS_LOG|RADIANCE_PP_PRB_WINDOW|RADIANCE_DS41_PF_|RADIANCE_VRAM_TRACE|RADIANCE_XP_LOG|RADIANCE_STAGE_LINE|RADIANCE_DS41_TK2_STATS|RADIANCE_PP_PF_TIMELINE|RADIANCE_LOG_STEP|RADIANCE_PP_BGRATE_LINE_S|RADIANCE_PC_MISS)' | tr '\n' ' ')"
done
REFA1=${REFM:-/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx60-mxk/id/a1m.jsonl} bash $S/mxwait2.sh $RUN "${C[@]}"; rc=$?
[ "${KEEP:-0}" = 1 ] || ssh -n gpu02 "touch gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/cmd/END"
until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/DONE ]"; do sleep 5; done
echo "$RUN ended rc $rc $(date +%H:%M:%S)"
