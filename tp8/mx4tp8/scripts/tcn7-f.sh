#!/bin/bash
# tcn7.sh RUN (DRAFTER round 272, 27.11.) -- lever TCN's arm U (the drafter set B + fn4 tape_cap 64) against B ON MILESTONE 7's FORM, ONE
# zero-build start (~20 card min): = mx4tp8/scripts/m7.sh (814617f0, ran as mx165-m7: image, env, KB7, DR7 = B) with these cells only:
# c1 w0, kept KB7, B (DR7) a1x, U a1U (texts vs a1m: rule B), then at each load a warm cell + B U U B: c32 W B U U B, c16 W B U U B.
# Why: mx158-m5x ran the frozen 22598084 copy (cells a1B, no a1U / T / U), so TCN's arms never ran; mx149's D99 tapes lines: B re-records
# 34-35 % (leader) / 42-46 % (follower) of its keyed passes vs X 12 / 14 % (uneven BI_DBAND=2 piece keys overflow the 24-a-lane LRU,
# core/runtime/ctx.h:641); B is milestone 7's drafter set (mx158: B c32 612.7 vs X 605.1 vs Z 597.3 tok/s).
# mile.sh RUN (MXFP4 TP8 agent 27.11. 00:2x; coordinator order (5)) = p15u.sh (UNLOGGED chain: no stamps / timers / step, PF, VRAM, XP,
# stage, TK2, BG-rate, PC-miss logs) on THE NIGHT'S KEPT FORM: radiance-local:ds41-devpf-789648ad-mxf + RADIANCE_DS41_MXF=1 R4D_MXF_D3=1
# (both) + leader RADIANCE_SCHED_SPAN_MIN=8192 + fn4 KB (default {ds41_sphc_attn 195, pp_prb_x 59, sched_tail_inner 133664, ds41_bi 70});
# FOLX = extra follower env. Cells: c1, c16 x3, c32 x2 (fresh state first), idle colds 130k / 64k / 16k x2, straight 130k / 64k / 16k,
# a1 vs START 60's a1m (the MXF rule-B reference), loadid32 LAST (it changes the decode state: COORD 00:0x).
# p15u.sh RUN (MXFP4 TP8 agent 26.11. 22:2x) -- THE OWNER'S UNLOGGED READ: p15b.sh's form (START 57's stack, cut 10,31, the same image
# and envs) ONCE with no logging: no STAMP (RADIANCE_AQL_STAMP), no RADIANCE_PP_STAMPS, no T1-T4 (miss log, PRB window, PF ranks / chunks),
# no RADIANCE_VRAM_TRACE / XP_LOG / STAGE_LINE (both), no RADIANCE_DS41_TK2_STATS / PF_LAYERS / PF_OPS (both), no RADIANCE_PP_PF_TIMELINE /
# RADIANCE_LOG_STEPS / RADIANCE_PP_BGRATE_LINE_S (both, also the env file's RADIANCE_LOG_STEPS=1: ENVSET bare name = unset), no
# RADIANCE_LOG_STEP_HOST / RADIANCE_PC_MISS (leader). Chain: loop/kit/mx4-relidxu.sh -> mx4-sbest54u.sh -> mx4-start-twbu.sh (each = the
# logged script minus those words). KB = the kept form's fn4 JSON (default the stack: RSA 195, pp_prb_x 27, cut back 133664).
# Cells: c1 w0, kept form, c16, c32, idle-entered cold 130k x2 / 64k / 16k, straight 130k / 64k / 16k, a1 hash (gs) vs mx15-a8v2's a1.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; K=/home/mikoskinen/gpu/ds41/tp8/loop/kit; RUN=${RUN:-${1:?RUN}}
IMG=${SIMG:-radiance-local:ds41-m7-65e21259-99dd82c8-870a78b4}; CUT=${CUTV:-10,31}; SIDE=${SIDECX:-p108-rsa-w8s-mx4-1031.rad}
[ "${DRYRUN:-0}" = 1 ] || for h in gpu02 gpu03; do ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { echo "$h: no $IMG"; exit 1; }; done
B=${KB:-'{"ds41_sphc_attn":195,"pp_prb_x":59,"sched_tail_inner":133664,"ds41_bi":70,"pp_bg_room":0,"arena_hold":0}'}
KB7='{"ds41_sphc_attn":195,"pp_prb_x":497531,"sched_tail_inner":133664,"ds41_bi":119,"pp_bg_room":1159729216,"arena_hold":300000,"stage_noyield":0,"pp_send_ash":0}'
DR7=${DR:-'{"sched_row_cap":64,"pp_merge":0,"dspark_conf":123006330,"draft_short_blk":4,"draft_occ":17,"draft_dcap":4,"ds41_e2":35,"ds41_wmk":40019,"ds41_argather":64,"dspark_mhr":17237759,"drafter_bf":120}'}
DU="${DR7/\"sched_row_cap\":64/\"tape_cap\":64,\"sched_row_cap\":64}"; DB="${DR7/\"sched_row_cap\":64/\"tape_cap\":0,\"sched_row_cap\":64}"
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:kept:$KB7" "sw:dr:$DB" gs:a1x "sw:du0:$DU" gs:a1U
   "sw:db1:$DB" c32:1:W32 c32:1:B1 "sw:du1:$DU" c32:1:U1 c32:1:U2 "sw:db2:$DB" c32:1:B2
   c16:1:W16 c16:1:B3 "sw:du3:$DU" c16:1:U3 c16:1:U4 "sw:db4:$DB" c16:1:B4)
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 R4D_MX_DJ=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=0 RADIANCE_PP_PRB=1 RADIANCE_DS41_RSA=1 RADIANCE_DS41_RSA_MIN_ROWS=4096 RADIANCE_DS41_MXF=1 R4D_MXF_D3=2 RADIANCE_DS41_MXF_CHAIN=0 R4D_MXF_PAD4K=0 RADIANCE_DS41_MX1_MAX=64 RADIANCE_DS41_BI_DBAND=2 RADIANCE_DS41_DKV_GPIECE=2 RADIANCE_RGS_ROWS=64 RADIANCE_DS41_CP64=1 RADIANCE_DS41_ARGATHER_MAX=64 RADIANCE_PP_ARENA_RUNGS_HIGH=2560,3072,3584"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1 RADIANCE_LOG_STEPS"'
L="RADDL=\"RADIANCE_PP_PRB_IDLE_MS=3000 RADIANCE_PP_SPAN_TAIL=0 RADIANCE_SCHED_SPAN_MIN=8192 RADIANCE_DS41_DSPARK_SHORT=2,3,1,4 RADIANCE_DS41_DRO=/opt/radiance/share/radiance/dro/dro-dch-1116.txt\" "
ENVS="XFPPX=\"RADIANCE_PP_FOL_ARENA=3${FOLX:+ $FOLX}\" MXAD=\"env file RADIANCE_DS41_DRO\" ${L}SIDECX=$SIDE RIMG=$IMG A8=1 STAMP=0 RADDB=\"$V\" CUTV=$CUT HPL=${HPL:-15360} HPF=${HPF:-16384} $M"
if [ "${DRYRUN:-0}" = 1 ]; then echo "IMG $IMG"; echo "ENVS $ENVS"; printf '%s\n' "${C[@]}"; exit 0; fi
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
