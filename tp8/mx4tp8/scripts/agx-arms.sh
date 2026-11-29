#!/bin/bash
# agx-arms.sh RUN (AGXARMS 28.11., TESTING.md 28.11. DEEPSEEK PAIR METHOD item 4): ONE held AgentX start = agx-m10kv2.sh (11c8ceee, ran
# mx209-agxkv2: KVFIX start m10k-kv-f.sh + AGXSW once) whose single 20-min harness is replaced by in-process fn4 ARMS, each ARMMIN
# minutes (default 10) of the same harness (c32, DATASET=full, thinking high), in order; before each arm: its switches POSTed and read
# back (agxds.sh's setsw; not in force -> the arms stop, cmd/END), /reset_prefix_cache, a marks.jsonl pair agx-<arm> start / end on
# gpu02; output ~/gpu/agentx/runs/RUN-<arm>/c32. Every arm names ALL varied keys, so no arm inherits the one before.
#   R  = KVFIX2 as is (the reference arm, first)            H = R + heat guard raised (heat_min_gain_x100 600, heat_hyst_x100 250)
#   B  = R + PREFILL 11:33's BGH off (pp_bg_room 2101312)   A = R + arena_hold 360000 (BRP + BRL bits kept, ALH hold 60000 ms)
#   S  = H + B + A stacked                                   R2 = R again (drift bound of the hour)
# ARMS='label=json ...' overrides. DRYRUN=2 = the node DRYRUN + the arm list checked as JSON.
# agx-m10kv2.sh RUN (KVFIX2 28.11.): = agx-m10kv.sh (ce724fd2, ran mx208-agxkv) + before the harness's prefix-cache reset the
# REFERENCE's AgentX arm switches (lq350-sta's fn4 POST at 05:22:05 / its m3b arm 06:56:41, kit/agxds.sh setsw: POST, read back,
# a 2-token request a try until in force) that mx207 / mx208 never set: AGXSW (default) = pc_entry 16 (lever PCE, applied at the
# reset), sched_bi_srpt 20000 (lever SRB: fewest rows left first + a 20-s age bound; SRB_SEAT=1 acts only under it), pc_unrest 3
# (UNR3 overlays), pc_keep 17 (PCK), pp_lbp 0, pp_dha 0, pp_lead_seg 0 (= the reference's). NOT taken from the reference: tape_cap 256
# (VRAM: the leader's least free was 148-207 MiB in mx208) and pp_long_bg 1027 (its 5-lane / 3-BG-lane form; this form runs 4 / 2
# with pp_long_bg 2). AGXSW='' = agx-m10kv.sh exactly. A switch not in force -> no harness, cmd/END.
# agx-m10kv.sh RUN (KVFIX 28.11.): = agx-m10.sh (128c6c43) with (1) KIT's default = m10k-kv-f.sh (the final milestone + the KV fix:
# KVT / KVSLOT / HPL / HPF, see its header), (2) DRYRUN passed through (DRYRUN=2 = the node DRYRUN with docker lines on both nodes),
# (3) the host-RAM stop rule: from the start, every 30 s both nodes' MemAvailable; < MINAV GiB (default 40) on either -> say it,
# cmd/END (the harness is cut, the pair ends). Everything else = agx-m10.sh.
# agx-m10.sh RUN (MXFP4 TP8 agent 28.11. 07:xx; coordinator 07:05, owner 'voisi ainakin sen agentx 32 ajaa'): ONE AgentX c32 start on the
# kept form: KIT (a frozen m9c kit: m9c-f.sh or m9c-xpz-f.sh) with its start env (SIMG / ARS / HRL / PRBX from the caller) and SHORT cells
# (sw hb, c1, kept, dr, a1x = exactness before the harness), KEEP=1 so the server holds; then lq350-sta's harness word for word
# (kit/agxstk.sh: tunnel to gpu02:8090, reset_prefix_cache, EXTRA_INPUTS thinking true + reasoning_effort high, WARMUP_PER_LANE=1,
# AIPERF_HTTP_KEEPALIVE_TIMEOUT=300, DATASET=full, run-agentx.sh URL deepseek-v4.1-flash ds41 32 20 OUT); then cmd/END.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${1:?RUN}; KIT=${KIT:-m10k-kv-f.sh}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN
O=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/agx-$RUN.log; LP=${LP:-18196}; U=http://127.0.0.1:$LP
say() { echo "$(date '+%F %T') $*" | tee -a $O; }
sed -E '/^C=\(/,/loadid32:U\)$/c\C=('"'"'sw:hb:{"place_hb":960}'"'"' c1:1:w0 "sw:kept:$KB7" "sw:dr:$DR7" gs:a1x)' $S/$KIT > $S/agxkit-$RUN.sh
grep -q 'gs:a1x)' $S/agxkit-$RUN.sh || { say "cells not replaced"; exit 1; }
V0='"heat_min_gain_x100":75,"heat_hyst_x100":125'; B0='"pp_bg_room":1159729216'; A0='"arena_hold":300000'
V1='"heat_min_gain_x100":600,"heat_hyst_x100":250'; B1='"pp_bg_room":2101312'; A1='"arena_hold":360000'
ARMS=${ARMS:-"r={$V0,$B0,$A0} h={$V1,$B0,$A0} b={$V0,$B1,$A0} a={$V0,$B0,$A1} s={$V1,$B1,$A1} r2={$V0,$B0,$A0}"}; ARMMIN=${ARMMIN:-10}
[ "${DRYRUN:-0}" != 0 ] && { for a in $ARMS; do python3 -c 'import json,sys; json.loads(sys.argv[1])' "${a#*=}" && echo "arm ${a%%=*} ${a#*=}" || { echo "arm $a: not JSON"; exit 1; }; done; echo "ARMMIN $ARMMIN"
  DRYRUN=$DRYRUN bash $S/agxkit-$RUN.sh $RUN; exit $?; }
say "start $RUN on $KIT (SIMG $SIMG)"
KEEP=1 RUN=$RUN nohup bash $S/agxkit-$RUN.sh $RUN > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/agxkit-$RUN.out 2>&1 & KP=$!
# host-RAM stop rule (KVFIX): MemAvailable >= MINAV GiB on both nodes for the whole start
( MINAV=${MINAV:-40}; while kill -0 $KP 2>/dev/null && ! ssh -n gpu02 "test -e $R/DONE" 2>/dev/null; do sleep 30
    for h in gpu02 gpu03; do a=$(ssh -n $h "awk '/MemAvailable/ {print int(\$2/1048576)}' /proc/meminfo"); [ -n "$a" ] || continue
      if [ "$a" -lt "$MINAV" ]; then say "STOP RULE: $h MemAvailable $a GiB < $MINAV GiB -> cmd/END"; ssh -n gpu02 "mkdir -p $R/cmd; touch $R/cmd/END"; exit 0; fi
    done; done ) &
until ssh -n gpu02 "grep -q 'QCELL identity a1x' $R/run.log 2>/dev/null"; do sleep 15
  ssh -n gpu02 "test -e $R/DONE" && { say "$RUN ended before a1x"; exit 1; }; done
say "$(ssh -n gpu02 "grep 'QCELL identity a1x' $R/run.log | cut -c12-120")"
ssh -n gpu02 "grep -q 'QCELL identity a1x: IDENTICAL: 20 of 20' $R/run.log" || { say "a1x not 20 / 20: no harness"; ssh -n gpu02 "touch $R/cmd/END"; exit 1; }
until ssh -n gpu02 "grep -qE 'HOLD' $R/run.log"; do sleep 10; ssh -n gpu02 "test -e $R/DONE" && { say "ended before HOLD"; exit 1; }; done
ssh -N -o ExitOnForwardFailure=yes -L $LP:127.0.0.1:8090 gpu02 & TP=$!; sleep 3
kill -0 $TP 2>/dev/null || { say "tunnel $LP failed"; ssh -n gpu02 "touch $R/cmd/END"; exit 1; }
AGXSW=${AGXSW-'{"pc_entry":16,"sched_bi_srpt":20000,"pc_unrest":3,"pc_keep":17,"pp_lbp":0,"pp_dha":0,"pp_lead_seg":0}'}
if [ -n "$AGXSW" ]; then
  curl -s -m 30 -o /home/mikoskinen/gpu/ds41/tp8/mx4tp8/agx-$RUN-set.json -X POST $U/admin/fn4 -H 'Content-Type: application/json' -d "$AGXSW"
  ok=0; for i in $(seq 20); do curl -s -m 10 $U/admin/fn4 > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/agx-$RUN-get.json
    python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("switches", {}); sys.exit(0 if all(g.get(k) == v for k, v in w.items()) else 1)' "$AGXSW" /home/mikoskinen/gpu/ds41/tp8/mx4tp8/agx-$RUN-get.json && { ok=1; break; }
    curl -s -m 60 -o /dev/null $U/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; sleep 1; done
  [ $ok = 1 ] || { say "AGXSW $AGXSW NOT in force ($(head -c 300 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/agx-$RUN-set.json)): no harness"; kill $TP 2>/dev/null; ssh -n gpu02 "touch $R/cmd/END"; exit 1; }
  say "AGXSW in force: $AGXSW"
fi
say "fn4 in force: $(curl -s -m 10 $U/admin/fn4 | head -c 600)"
G=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/agx-$RUN
setsw() { local i; curl -s -m 30 -o $G-set.json -X POST $U/admin/fn4 -H 'Content-Type: application/json' -d "$1"
  for i in $(seq 20); do curl -s -m 10 $U/admin/fn4 > $G-get.json
    python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("switches", {}); sys.exit(0 if all(g.get(k) == v for k, v in w.items()) else 1)' "$1" $G-get.json && return 0
    curl -s -m 60 -o /dev/null $U/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; sleep 1
  done; say "setsw $1: NOT in force ($(head -c 300 $G-set.json))"; return 1; }
mark() { ssh -n gpu02 "python3 -c 'import json,sys,time; print(json.dumps({\"section\": \"mb\", \"name\": sys.argv[1], \"ev\": sys.argv[2], \"t\": time.time()}))' $1 $2 >> $R/marks.jsonl"; }
for a in $ARMS; do lb=${a%%=*}; js=${a#*=}
  ssh -n gpu02 "test -e $R/DONE" && { say "pair ended before arm $lb"; break; }
  setsw "$js" || break
  say "arm $lb in force: $js"
  curl -s -m 60 -o /dev/null -X POST -d '' $U/reset_prefix_cache
  mark agx-$lb start; say "arm $lb: harness c32 $ARMMIN min"
  ( cd $HOME/gpu/agentx && EXTRA_INPUTS='{"chat_template_kwargs":{"thinking":true,"reasoning_effort":"high"}}' WARMUP_PER_LANE=1 AIPERF_HTTP_KEEPALIVE_TIMEOUT=300 \
    DATASET=full ./run-agentx.sh $U deepseek-v4.1-flash ds41 32 $ARMMIN $HOME/gpu/agentx/runs/$RUN-$lb > $G-$lb.harness.out 2>&1 ); rc=$?
  mark agx-$lb end
  say "arm $lb harness exit $rc: $(grep -E 'Output Token Throughput \(tokens/sec\)|Request Count' $HOME/gpu/agentx/runs/$RUN-$lb/c32/artifacts/profile_export_console.txt 2>/dev/null | tr -s ' ' | cut -c1-80 | tr '\n' ' ')"
done
kill $TP 2>/dev/null; ssh -n gpu02 "touch $R/cmd/END"; until ssh -n gpu02 "[ -e $R/DONE ]"; do sleep 5; done
say "$RUN ended"
