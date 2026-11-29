#!/bin/bash
# flhd.sh RUN (MXFP4 TP8 agent 27.11. 10:4x) = chkd.sh (unlogged) for lever FLH on its image: decode c16 / c32 under {571} / {6011} A F A F in process, then idle colds 130k x2 / 16k x2 / 64k + a1 under {6011}.
# chkd.sh RUN (MXFP4 TP8 agent 27.11. 08:5x, coordinator drift protocol) = chk.sh with the CHECK cells: c1, idle cold 130k x2, 16k x2, 64k, a1 (no c16 / c32 / loadid32).
# chk.sh RUN = ex.sh (UNLOGGED) with the drift-check cells (coordinator 06:2x): c1, c16, c32, idle cold 130k x2 / 64k / 16k, a1.
# long-cold placement test: cells c1, kept switches, idle cold 64k / 130k x2, a1 vs the MXF reference; knobs: SIMG (default the -k image
# radiance-local:ds41-dev-fsamxf-859461d5-k), D3 (1 / 2), BODYL (RADIANCE_PLACE_BODY_LAYERS, default 20), XOS (RADIANCE_XO_SLOTS, default 8),
# NOPRB=1 (no RADIANCE_PP_PRB=1 on either node).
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
IMG=${SIMG:-radiance-local:ds41-dev-fsamxf-859461d5-k}; CUT=${CUTV:-10,31}; SIDE=${SIDECX:-p108-rsa-w8s-mx4-1031.rad}
for h in gpu02 gpu03; do ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { echo "$h: no $IMG"; exit 1; }; done
B=${KB:-'{"ds41_sphc_attn":195,"pp_prb_x":59,"sched_tail_inner":133664,"ds41_bi":70,"pp_bg_room":0,"arena_hold":0}'}
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:kept:$B" c16:1:A1 c32:1:A1 'sw:f1:{"pp_prb_x":6011}' c16:1:F1 c32:1:F1 'sw:a2:{"pp_prb_x":571}' c16:1:A2 c32:1:A2 'sw:f2:{"pp_prb_x":6011}' c16:1:F2 c32:1:F2 idle:5 cold130000:F1 idle:5 cold130000:F2 idle:5 cold16000:F1 idle:5 cold16000:F2 idle:5 cold64000:F gs:a1f)
V="RADIANCE_PLACE_BODY_LAYERS=${BODYL:-20} RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=${XOS:-8} $( [ "${NOPRB:-0}" = 1 ] || printf "RADIANCE_PP_PRB=1 ")RADIANCE_DS41_RSA=1 RADIANCE_DS41_RSA_MIN_ROWS=4096 RADIANCE_DS41_MXF=1 R4D_MXF_D3=${D3:-1} RADIANCE_DS41_MXF_CHAIN=${CHAIN:-0}${XENV:+ $XENV}"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1 RADIANCE_LOG_STEPS"'
L="RADDL=\"RADIANCE_PP_PRB_IDLE_MS=3000 RADIANCE_PP_SPAN_TAIL=0 RADIANCE_SCHED_SPAN_MIN=8192\" "
ENVS="XFPPX=\"RADIANCE_PP_FOL_ARENA=3${FOLX:+ $FOLX}\" ${L}SIDECX=$SIDE RIMG=$IMG A8=1 STAMP=0 RADDB=\"$V\" CUTV=$CUT HPL=${HPL:-15360} HPF=${HPF:-16384} $M"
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
