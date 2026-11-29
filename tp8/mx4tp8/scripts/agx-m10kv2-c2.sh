#!/bin/bash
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
sed -E '/^C=\(/,/loadid32:U\)$/c\C=('"'"'sw:hb:{"place_hb":960}'"'"' c1:1:w0 "sw:kept:$KB7" "sw:dr:$DR7" gs:a1x idle:5 cold130000:U1 idle:5 cold64000:U1 idle:5 cold16000:U1)' $S/$KIT > $S/agxkit-$RUN.sh
grep -q 'cold16000:U1)' $S/agxkit-$RUN.sh || { say "cells not replaced"; exit 1; }
[ "${DRYRUN:-0}" != 0 ] && { DRYRUN=$DRYRUN bash $S/agxkit-$RUN.sh $RUN; exit $?; }
say "start $RUN on $KIT (SIMG $SIMG)"
KEEP=1 RUN=$RUN nohup bash $S/agxkit-$RUN.sh $RUN > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/agxkit-$RUN.out 2>&1 & KP=$!
# host-RAM stop rule (KVFIX): MemAvailable >= MINAV GiB on both nodes for the whole start
( MINAV=${MINAV:-40}; while kill -0 $KP 2>/dev/null && ! ssh -n gpu02 "test -e $R/DONE" 2>/dev/null; do sleep 30
    for h in gpu02 gpu03; do a=$(ssh -n $h "awk '/MemAvailable/ {print int(\$2/1048576)}' /proc/meminfo"); [ -n "$a" ] || continue
      if [ "$a" -lt "$MINAV" ]; then say "STOP RULE: $h MemAvailable $a GiB < $MINAV GiB -> cmd/END"; ssh -n gpu02 "mkdir -p $R/cmd; touch $R/cmd/END"; exit 0; fi
    done; done ) &
until ssh -n gpu02 "grep -q 'QCELL cold 16000 U1' $R/run.log 2>/dev/null"; do sleep 15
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
curl -s -m 60 -o /dev/null -X POST -d '' $U/reset_prefix_cache
ssh -n gpu02 "python3 -c 'import json,time; print(json.dumps({\"section\": \"mb\", \"name\": \"agx-c32\", \"ev\": \"start\", \"t\": time.time()}))' >> $R/marks.jsonl"
say "harness c32 20 min"
( cd $HOME/gpu/agentx && EXTRA_INPUTS='{"chat_template_kwargs":{"thinking":true,"reasoning_effort":"high"}}' WARMUP_PER_LANE=1 AIPERF_HTTP_KEEPALIVE_TIMEOUT=300 \
  DATASET=full ./run-agentx.sh $U deepseek-v4.1-flash ds41 32 20 $HOME/gpu/agentx/runs/$RUN > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/agx-$RUN.harness.out 2>&1 ); rc=$?
ssh -n gpu02 "python3 -c 'import json,time; print(json.dumps({\"section\": \"mb\", \"name\": \"agx-c32\", \"ev\": \"end\", \"t\": time.time()}))' >> $R/marks.jsonl"
say "harness exit $rc: $(tail -3 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/agx-$RUN.harness.out | tr '\n' ' ' | cut -c1-600)"
kill $TP 2>/dev/null; ssh -n gpu02 "touch $R/cmd/END"; until ssh -n gpu02 "[ -e $R/DONE ]"; do sleep 5; done
say "$RUN ended"
