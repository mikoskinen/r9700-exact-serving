#!/bin/bash
# dec60.sh RUN (MXFP4 TP8 agent 26.11. 22:4x; coordinator's night order (2)) = p15b.sh's kept form (START 57) on DECODE's ONE image
# radiance-local:ds41-dev-rsamx1-2111e5c8 (= THE ONE STACK IMAGE 04cd8c60-rsaspm + plugin 04df1b63: SPM + TBG + MX1; ALH in the bin), no T1-T4
# (not in this image), stamped + step logs as START 57. Cells = TESTQUEUE 22:08: exactness first (MX1 {70}: a1 + loadid32; MSP {119 + room}:
# a1 + loadid32 + cold 64k), then c16 x2 / c32 under A (kept) / M / S / H / MSH, A' at c32; then the c16-spread probe (order (4)):
# idle colds 130k / 64k, c16 at once, 120 s idle, c16 again.
# p15b.sh RUN (MXFP4 TP8 agent 26.11. 22:1x) = prefill15/kit/p15stack.sh (d91d7fb2-era, 59 lines) with ONLY these changes:
#   image default radiance-local:ds41-p15t-0434490f-2869efae (variant B: timers over THE ONE STACK IMAGE 04cd8c60-rsaspm);
#   PEL + TFL through fn4 pp_prb_x bits 8 / 16 instead of the leader env (engine.cpp prb_head_issued: env OR bits, so the env would
#   make them un-switchable): stack = pp_prb_x 27; X0 arm = pp_prb_x 24 (PWD + PTU off, PEL + TFL on); NEW arm E0 = pp_prb_x 3
#   (PEL + TFL off) at idle cold 130k / 64k / 16k = their off-arm in process. Everything else word for word.
# p15stack.sh RUN (PREFILL15, 26.11. 21:2x; = the pair agent's scripts/mxstack.sh with these and only these changes) -- THE FIX + PROFILING
# START for cold 130k >= 15,000 tok/s on the current kernels, first start after 'GPU03 RELEASED':
#   image   radiance-local:ds41-p15t-b3aaa02b-d0c360fa (prefill15 22:2x, READY-5.md) = ds41-devpf-bd22ee17-rsa (PREFILL r112 20:47: START
#           55's stack + PEL + TFL; fn4 arena_hold 133, pp_prb_x 134) + the log-only timers T2-T4 (unset = bd22ee17-rsa's program, host
#           declares equal); ship: kit/ship15.sh gpu02 (now) / gpu03 (after the release). SIMG=radiance-local:ds41-devpf-bd22ee17-rsa runs
#           the same start without T2-T4 (their envs are then unread; T1 = the miss log is in every core)
#           Variant B: SIMG=radiance-local:ds41-p15t-0434490f-2869efae (the same timers over PREFILL's one stack image 04cd8c60-rsaspm)
#   cut     --pp-cut 10,31 (CUTV): one cone layer to the leader. DATA DONE 21:02 on gpu02 (layer 31 appended, sha256 1ce442f8... = the
#           workstation rebuild from the release + the EXL3 official-vis planes, method proven on layers 9 and 32). Pools as START 55
#           (15360 / 16384: the leader ran 20 trunk layers at 15360 in STARTs 41-44 at cut 12,32, the follower 22 at 16384 at 10,32).
#   sidecar SIDECX=p108-rsa-w8s-mx4-1031.rad on both nodes: gpu02's built 21:05 (LEAN CUT=10,31: blk.0-9 + 31-42 + dspark, 120 slices,
#           md5 c6a00236); gpu03 needs ONE hard link before the start (its 10,32 lean sidecar holds 10-31 = all of 10-30):
#           ssh gpu03 'ln ~/models/ds41-mx4/p108-rsa-w8s-mx4.rad ~/models/ds41-mx4/p108-rsa-w8s-mx4-1031.rad'   (the script checks)
#   env     START 55's + RADIANCE_DS41_RSA_MIN_ROWS=4096 (both; START 55 lost 16k to RSA on 2,048-row passes) + leader
#           RADIANCE_PP_PRB_EARLY_LEAVE=1 RADIANCE_PP_PRB_TAIL_FILL=1 (PEL + TFL) + RADIANCE_PP_STAMPS=/tmp/pp-stamps.csv on both (every
#           pass's host issue-to-done interval, both nodes: the end phase's cross-node critical path; copied out with ctmp-*)
#   fn4     ds41_sphc_attn 195 (RSA), pp_prb_x 3 (PWD + leader PTU), sched_tail_inner 133664 (CONE1's cut back: no cone spill)
#   timers  (READY-5.md; both nodes, log only) T1 RADIANCE_DEBUG_MISS_LOG=/tmp/miss.log (every pass x rank x layer: live / vram / host experts;
#           zc + hkib = what an UNARMED pass reads in place), T2 RADIANCE_PP_PRB_WINDOW=1 (each PRB swap's copies on every rank's card
#           timeline with the next 24 passes and their waits on each layer copy), T3 RADIANCE_DS41_PF_RANKS=4 (PF_LAYERS / PF_OPS=2 on all 4
#           ranks), T4 RADIANCE_DS41_PF_CHUNKS=1 (chunk 0 and n-3 by layer, every chunk's ms); read: tools/t15read.py
# In-process arms switch ONE member off at a time (cold 130k / 64k / 16k; straight colds where the member acts only without idle); the
# full stack is read at the start (F1) and at the end (F2) of the cold block; P2 (cut back off + fn4 stage_full_pick 2 = an armed
# full-plan pass stages only units the last 2 trunk steps routed, the rest in place) prices the armed spill's extra bytes = the two 130k reads for 'twice' and a drift check.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; P=/home/mikoskinen/gpu/ds41/tp8/prefill15/kit; K=/home/mikoskinen/gpu/ds41/tp8/loop/kit; RUN=${RUN:-${1:?RUN}}
IMG=${SIMG:-radiance-local:ds41-dev-rsamx1-2111e5c8}; CUT=${CUTV:-10,31}; SIDE=${SIDECX:-p108-rsa-w8s-mx4-1031.rad}
for h in gpu02 gpu03; do ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { echo "$h: no $IMG (kit/ship15.sh $h, or SIMG=radiance-local:ds41-devpf-bd22ee17-rsa)"; exit 1; }; done
for h in gpu02:ds41-mx4-lead gpu03:ds41-mx4; do
  ssh -n ${h%%:*} "test -s ~/models/${h#*:}/$SIDE" || { echo "${h%%:*}: no ~/models/${h#*:}/$SIDE (see the header)"; exit 1; }
done
Z=$(head -c 1048576 /dev/zero | md5sum | cut -d" " -f1)
ssh -n gpu02 "dd if=\$HOME/models/ds41-mx4-lead/deepseek-v4.1-flash-1017-mxfp4-official.rad iflag=skip_bytes,count_bytes skip=340677267456 count=1048576 bs=1M status=none | md5sum" | grep -q "$Z" && { echo "gpu02 layer 31 looks empty"; exit 1; }
sed 's/^ SIDECX=p30t-i8-w8s-mx4.rad \\$/ SIDECX=${SIDECX:-p30t-i8-w8s-mx4.rad} \\/' $K/mx4-relidx.sh > $P/p15-relidx.sh
[ "$(diff $K/mx4-relidx.sh $P/p15-relidx.sh | grep -c '^[<>]')" = 2 ] || { echo "mx4-relidx.sh changed: the SIDECX line not found once"; exit 1; }
B='{"ds41_sphc_attn":195,"pp_prb_x":27,"sched_tail_inner":133664}'
A='"ds41_bi":6,"pp_bg_room":0,"arena_hold":0'
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:stack:$B"
   'sw:m:{"ds41_bi":70}' gs:a1m loadid32:M
   'sw:msp:{"ds41_bi":119,"pp_bg_room":2101312}' gs:a1s loadid32:S cold64000:S
   "sw:a:{$A}" c16:1:a c16:1:a2 c32:1:a
   'sw:m2:{"ds41_bi":70,"pp_bg_room":0,"arena_hold":0}' c16:1:m c16:1:m2 c32:1:m
   'sw:s:{"ds41_bi":55,"pp_bg_room":2101312,"arena_hold":0}' c16:1:s c16:1:s2 c32:1:s
   'sw:h:{"ds41_bi":6,"pp_bg_room":0,"arena_hold":100}' c16:1:h c16:1:h2 c32:1:h
   'sw:msh:{"ds41_bi":119,"pp_bg_room":2101312,"arena_hold":100}' c16:1:msh c16:1:msh2 c32:1:msh
   "sw:a3:{$A}" c32:1:a3
   idle:5 cold130000:Z idle:5 cold64000:Z c16:1:z0 idle:120 c16:1:z2)
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1 RADIANCE_DS41_RSA=1 RADIANCE_DS41_RSA_MIN_ROWS=4096 RADIANCE_PP_STAMPS=/tmp/pp-stamps.csv"
[ "${NOTIMERS:-1}" = 1 ] || V="$V RADIANCE_DEBUG_MISS_LOG=/tmp/miss.log RADIANCE_PP_PRB_WINDOW=1 RADIANCE_DS41_PF_RANKS=4 RADIANCE_DS41_PF_CHUNKS=1"   # prefill15 T1-T4 (NOTIMERS=1: off)
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
L="RADDL=\"RADIANCE_PP_PRB_IDLE_MS=3000 RADIANCE_PP_SPAN_TAIL=0\" "
ENVS="XFPPX=\"RADIANCE_PP_FOL_ARENA=3\" ${L}SIDECX=$SIDE RIMG=$IMG A8=1 STAMP=1 RADDB=\"$V\" CUTV=$CUT HPL=${HPL:-15360} HPF=${HPF:-16384} $M"
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
cd /home/mikoskinen/gpu/ds41/tp8/loop || exit 1
eval "env $ENVS bash $P/p15-relidx.sh $RUN" > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out 2>&1
tail -1 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out | cut -c1-140
REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxwait2.sh $RUN "${C[@]}"; rc=$?
for h in gpu02:deepseek gpu03:deepseek-fol; do ssh -n ${h%%:*} "docker logs ${h#*:} 2>&1 | grep -E 'lever (RSA \(tp8|TFL|PEL|CONE1)|lever PIE: (ENTER|ADOPT)|lever PRB: (ENTER|LEAVE)|layer ranges|PRB window \(RADIANCE_PP_PRB_WINDOW=|RADIANCE_DS41_PF_(RANKS|CHUNKS)=|miss log:' | cut -c1-250 | tail -9"; done
[ "${KEEP:-0}" = 1 ] || ssh -n gpu02 "touch gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/cmd/END"
until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/DONE ]"; do sleep 5; done
echo "$RUN ended rc $rc $(date +%H:%M:%S)"
