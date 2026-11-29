#!/bin/bash
# prbagx.sh RUN P|PB|C|C2|L (PRB track dev1129, 29.11.2026; round 2: image ds41-prb-8a183112 = d0847b9b + lever LLP, start L): ONE held AgentX c32 start on the handover's s-run form (HANDOVER-2026-11-29 section 2:
# the tp8-s4 kit's mx4-lq-run.sh x8f on gpu03 + x8l on gpu02 from a per-node env file, HOLD=1), image radiance-local:ds41-prb-8a183112,
# then the handover's client posts (run1.sh's four fn4 blobs, read from s19-prb0's leader log: ref/s19-prb0-run1-posts.txt) and per ARM
# one more fn4 blob, /reset_prefix_cache and the AgentX harness (agentx-harness 1.0.14 via ~/gpu/agentx/run-agentx.sh: scenario agentx,
# c32, DATASET=full, WARMUP_PER_LANE=1, ARMMIN profiling minutes, thinking high, keep-alive 300) over a tunnel to gpu02:8090; then cmd/END.
#   P = env-prbP.sh = s16-bt1m's env (RADIANCE_PP_PRB=1, STEP_BT 1M) with the new image; ARMS default
#       'gl={"pp_prb_x":1163892603} g={"pp_prb_x":90150779}' = lever PLG K 1 (+ PLG-L) over the developer's 23041915 -- PRB enters only
#       while no request decodes (gl: a held body also leaves once more than 2 decode). Vs s19 / s21 (PRB=0: 206.5 / 189.1 out tok/s).
#       No PRB-on reference arm first on purpose: an unbounded PRB arm drains the slab (s16: 63 % -> 14 %) and would poison the arms after it.
#   PB = env-prbPB.sh = P + RADIANCE_PP_PRB_KEEP_FROM=20 on both nodes (lever PHK: PRB's host copies only for the resident units of
#       layers >= 20, its victims), arm gl only; own quantity: the 'lever PHK' bring-up line (units / GiB not pinned a rank), run.log's
#       'memory healthy' used / available (P-form s16: 452.2 / 84.0 GB on the leader; PRB=0 s19: 310.0 / 226.1), PRB's ENTER units in
#       (s16: 5459 over the leader's ranks); AgentX as gl (PHK moves no byte a pass reads).
#   C = env-prbC.sh = s19-prb0's env with RADIANCE_STEP_BT_TOKENS=131072 (both nodes) and the new image (lever SBF fixes SBT's refusal
#       livelock); ARMS default 'c={"pp_prb_x":0}' (= s19's fifth post). Vs s19 (BT 1M: 206.5 / 473); own quantity: experts GiB a card
#       (budget line, s5b 20.70 vs s19 19.95), 'step is refused' lines (must be 0), lever SBT trims / rows held, lever SBF lines.
#   C2 = env-prbC2.sh = the same at RADIANCE_STEP_BT_TOKENS=262144 (s24's T: leader step staging 352 MiB, experts 20.59 GiB; fewer
#       trims beside a 690k row: lane 0 keeps ~12 of 32 rows instead of ~6), arm 'c2={"pp_prb_x":0}'.
#   L = env-prbL.sh = C2 + RADIANCE_STEP_BT_LANE_TOKENS=131072,0 + RADIANCE_PP_LONG_LANE=1 (both nodes; lever LLP, round 2): decode lane 0 at
#       T 131072 (54.7 MiB slab vs 102.7 at C2's 262144), lane 1 NOT capped (240.3 MiB = s19's), BG lanes at C2's 262144 (25.9 MiB each) =
#       346.7 MiB a leader card (s19 817.1, C2 218.7, C 116.7; card logs' 'step batch' lines); a request whose prompt + min(max_tokens,
#       16384) passes 131072 (20 % of s19's chat requests) homes on lane 1, WST / decode-lane lends never put such rows in lane 0 -> no
#       decode lane trims. Arm 'l={"pp_prb_x":0}'. Read vs C2 (same BG lanes) and s19 / s21; own quantities: the 'lever LLP-H ... over the
#       run' line (requests sent, lends kept home), 'lever SBT at the stop' lines (lanes 0 / 1 must have none), experts GiB a card.
# Env: ARMS='label=json ...', ARMMIN (default 20 = the handover's 1200 s), INSTALL=1 (copy the two env files into tp8-s4/kit on both
# nodes first -- the only node writes besides the run itself), DRYRUN=1 (no node write, no start: local checks + each node's read-only
# facts; NODEDRY=1 adds mx4-lq-run.sh DRYRUN=1 on each node with the env passed inline, which writes nothing -- at the release).
set -uo pipefail
RUN=${1:?RUN}; F=${2:?P, PB, C, C2 or L}; K=/home/mikoskinen/gpu/ds41/tp8/dev1129/prb/kit; KN=/home/mikoskinen/gpu/ds41/tp8-s4/kit
case $F in P) ENVF=env-prbP.sh; ARMS=${ARMS:-'gl={"pp_prb_x":1163892603} g={"pp_prb_x":90150779}'} ;;
           PB) ENVF=env-prbPB.sh; ARMS=${ARMS:-'gl={"pp_prb_x":1163892603}'} ;;
           C) ENVF=env-prbC.sh; ARMS=${ARMS:-'c={"pp_prb_x":0}'} ;;
           C2) ENVF=env-prbC2.sh; ARMS=${ARMS:-'c2={"pp_prb_x":0}'} ;;
           L) ENVF=env-prbL.sh; ARMS=${ARMS:-'l={"pp_prb_x":0}'} ;; *) echo "P, PB, C, C2 or L"; exit 1 ;; esac
ARMMIN=${ARMMIN:-20}; TAG=radiance-local:ds41-prb-8a183112; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN
O=$K/agx-$RUN.log; LP=${LP:-18197}; U=http://127.0.0.1:$LP; G=$K/agx-$RUN
say() { echo "$(date '+%F %T') $*" | tee -a $O; }
# ---- local checks (always)
for n in gpu02 gpu03; do [ -s $K/$n/$ENVF ] || { echo "no $K/$n/$ENVF"; exit 1; }
  d=$(diff <(tr ' ' '\n' < $K/$n/env-s19-prb0.sh) <(tr ' ' '\n' < $K/$n/$ENVF) | grep '^>' | tr '\n' ' ')
  case $F in P) w='> IMG=radiance-local:ds41-prb-8a183112 > IMGID=SETBYKIT > RADIANCE_PP_PRB=1\ ' ;;
             PB) w='> IMG=radiance-local:ds41-prb-8a183112 > IMGID=SETBYKIT > RADIANCE_PP_PRB=1\ > RADIANCE_PP_PRB_KEEP_FROM=20\ ' ;;
             C) w='> IMG=radiance-local:ds41-prb-8a183112 > IMGID=SETBYKIT > RADIANCE_STEP_BT_TOKENS=131072\ ' ;;
             C2) w='> IMG=radiance-local:ds41-prb-8a183112 > IMGID=SETBYKIT > RADIANCE_STEP_BT_TOKENS=262144\ ' ;;
             L) w='> IMG=radiance-local:ds41-prb-8a183112 > IMGID=SETBYKIT > RADIANCE_STEP_BT_TOKENS=262144\ > RADIANCE_STEP_BT_LANE_TOKENS=131072\,0\ > RADIANCE_PP_LONG_LANE=1\ ' ;; esac
  [ "$d" = "$w" ] || { echo "$n $ENVF differs from s19's env by [$d], not [$w]"; exit 1; }; done
mapfile -t POSTS < $K/ref/s19-prb0-run1-posts.txt
[ ${#POSTS[@]} = 5 ] || { echo "ref/s19-prb0-run1-posts.txt: ${#POSTS[@]} lines, not 5"; exit 1; }
for js in "${POSTS[@]:0:4}"; do python3 -c 'import json,sys; json.loads(sys.argv[1])' "$js" || { echo "post not JSON: $js"; exit 1; }; done
for a in $ARMS; do python3 -c 'import json,sys; json.loads(sys.argv[1])' "${a#*=}" || { echo "arm $a: not JSON"; exit 1; }; done
[ -x $HOME/gpu/agentx/run-agentx.sh ] || { echo "no run-agentx.sh"; exit 1; }
if [ "${DRYRUN:-0}" != 0 ]; then
  echo "DRYRUN $RUN $F: env $ENVF (gpu02 $(md5sum < $K/gpu02/$ENVF | cut -c1-8) / gpu03 $(md5sum < $K/gpu03/$ENVF | cut -c1-8)) = s19's env + [$w]"
  echo "  run1 posts 1-4: $(for js in "${POSTS[@]:0:4}"; do echo -n "${js:0:40}... "; done)"
  for a in $ARMS; do echo "  arm ${a%%=*} ${a#*=} for $ARMMIN min"; done
  for n in gpu03 gpu02; do
    id=$(ssh -n -o BatchMode=yes $n "docker image inspect -f '{{.Id}}' $TAG 2>/dev/null | cut -c8-19")
    echo "  $n: image $TAG ${id:-NOT YET SHIPPED (kit/ship-prb.sh $n)}; base ars-6fdcc290 $(ssh -n $n "docker image inspect -f ok radiance-local:ds41-dev-ars-6fdcc290 2>/dev/null || echo MISSING"); $(ssh -n $n "df -h / | tail -1 | awk '{print \$4}'") free; containers $(ssh -n $n 'docker ps -q | wc -l'); kit $(ssh -n $n "md5sum < $KN/mx4-lq-run.sh | cut -c1-8; test -e $KN/$ENVF && echo '(env installed)' || echo '(env not installed: INSTALL=1)'" | tr '\n' ' '); run dir $(ssh -n $n "test -e ~/$R && echo EXISTS || echo free")"
    arm=x8f; [ $n = gpu02 ] && arm=x8l
    # NODEDRY=1 (at the release; it runs the kit's preflight on the node, which reads the cards' power / fan state): mx4-lq-run.sh's
    # DRYRUN with the env file's exports inline (nothing written on the node); before the ship the KVIX image stands in for the tag
    if [ "${NODEDRY:-0}" = 1 ]; then
      si=""; [ -z "$id" ] && { si="IMG=radiance-local:ds41-dev-kvix-b9edb704"; id=$(ssh -n $n "docker image inspect -f '{{.Id}}' radiance-local:ds41-dev-kvix-b9edb704 | cut -c8-19"); echo "    $n: KVIX image $id stands in (not shipped yet)"; }
      ssh $n "cd $KN && (set -a; eval \"\$(cat)\"; set +a; $si IMGID=$id DRYRUN=1 ./mx4-lq-run.sh $RUN $arm 2>&1 | head -5)" < $K/$n/$ENVF 2>/dev/null | sed "s/^/    $n DRYRUN: /" || true
    fi
  done
  exit 0
fi
# ---- the start
if [ "${INSTALL:-0}" = 1 ]; then for n in gpu02 gpu03; do scp -q $K/$n/$ENVF $n:$KN/$ENVF || { say "install $n failed"; exit 1; }; done; say "installed $ENVF on both nodes"; fi
for n in gpu02 gpu03; do ssh -n $n "test -s $KN/$ENVF" || { say "$n has no $KN/$ENVF (INSTALL=1)"; exit 1; }; done
ID2=$(ssh -n gpu02 "docker image inspect -f '{{.Id}}' $TAG | cut -c8-19"); ID3=$(ssh -n gpu03 "docker image inspect -f '{{.Id}}' $TAG | cut -c8-19")
[ -n "$ID2" ] && [ -n "$ID3" ] || { say "image $TAG missing (gpu02 '$ID2' gpu03 '$ID3'): kit/ship-prb.sh first"; exit 1; }
say "start $RUN ($F, $ENVF) image $TAG gpu02 $ID2 / gpu03 $ID3; arms $ARMS; $ARMMIN min each"
ssh -n gpu03 "cd $KN && set -a && . ./$ENVF && set +a && IMGID=$ID3 nohup ./mx4-lq-run.sh $RUN x8f > /tmp/prbagx-$RUN-fol.out 2>&1 &"
sleep 20
ssh -n gpu02 "cd $KN && set -a && . ./$ENVF && set +a && IMGID=$ID2 nohup ./mx4-lq-run.sh $RUN x8l > /tmp/prbagx-$RUN-lead.out 2>&1 &"
# host-RAM stop rule (as agx-m10kv.sh): MemAvailable >= MINAV GiB (default 40) on both nodes for the whole start, else cmd/END
( MINAV=${MINAV:-40}; while ! ssh -n gpu02 "test -e ~/$R/DONE" 2>/dev/null; do sleep 30
    for h in gpu02 gpu03; do a=$(ssh -n $h "awk '/MemAvailable/ {print int(\$2/1048576)}' /proc/meminfo"); [ -n "$a" ] || continue
      if [ "$a" -lt "$MINAV" ]; then say "STOP RULE: $h MemAvailable $a GiB < $MINAV GiB -> cmd/END"; ssh -n gpu02 "mkdir -p ~/$R/cmd; touch ~/$R/cmd/END"; exit 0; fi
    done; done ) &
until ssh -n gpu02 "grep -q 'HOLD: polling' ~/$R/run.log 2>/dev/null"; do sleep 15
  ssh -n gpu02 "test -e ~/$R/DONE" && { say "$RUN ended before HOLD: $(ssh -n gpu02 "tail -3 ~/$R/run.log")"; exit 1; }; done
say "HOLD reached: $(ssh -n gpu02 "grep -E 'HEALTHY|a1-vs-ref|engine error lines' ~/$R/run.log | cut -c1-160 | tr '\n' ' '")"
ssh -N -o ExitOnForwardFailure=yes -L $LP:127.0.0.1:8090 gpu02 & TP=$!; sleep 3
kill -0 $TP 2>/dev/null || { say "tunnel $LP failed"; ssh -n gpu02 "touch ~/$R/cmd/END"; exit 1; }
setsw() { local i; curl -s -m 30 -o $G-set.json -X POST $U/admin/fn4 -H 'Content-Type: application/json' -d "$1"
  for i in $(seq 20); do curl -s -m 10 $U/admin/fn4 > $G-get.json
    python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("switches", {}); sys.exit(0 if all(g.get(k) == v for k, v in w.items()) else 1)' "$1" $G-get.json && return 0
    curl -s -m 60 -o /dev/null $U/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; sleep 1
  done; say "setsw $1: NOT in force ($(head -c 300 $G-set.json))"; return 1; }
mark() { ssh -n gpu02 "python3 -c 'import json,sys,time; print(json.dumps({\"section\": \"agx\", \"name\": sys.argv[1], \"ev\": sys.argv[2], \"t\": time.time()}))' $1 $2 >> ~/$R/marks.jsonl"; }
for js in "${POSTS[@]:0:4}"; do setsw "$js" || { kill $TP; ssh -n gpu02 "touch ~/$R/cmd/END"; exit 1; }; done
say "run1 posts 1-4 in force"
for a in $ARMS; do lb=${a%%=*}; js=${a#*=}
  ssh -n gpu02 "test -e ~/$R/DONE" && { say "pair ended before arm $lb"; break; }
  setsw "$js" || break
  say "arm $lb in force: $js"
  curl -s -m 60 -o /dev/null -X POST -d '' $U/reset_prefix_cache
  mark agx-$lb start; say "arm $lb: harness c32 $ARMMIN min"
  ( cd $HOME/gpu/agentx && EXTRA_INPUTS='{"chat_template_kwargs":{"thinking":true,"reasoning_effort":"high"}}' WARMUP_PER_LANE=1 AIPERF_HTTP_KEEPALIVE_TIMEOUT=300 \
    DATASET=full ./run-agentx.sh $U deepseek-v4.1-flash ds41 32 $ARMMIN $HOME/gpu/agentx/runs/$RUN-$lb > $G-$lb.harness.out 2>&1 ); rc=$?
  mark agx-$lb end
  say "arm $lb harness exit $rc: $(grep -E 'Output Token Throughput \(tokens/sec\)|Request Count' $HOME/gpu/agentx/runs/$RUN-$lb/c32/artifacts/profile_export_console.txt 2>/dev/null | tr -s ' ' | cut -c1-80 | tr '\n' ' ')"
done
kill $TP 2>/dev/null; ssh -n gpu02 "mkdir -p ~/$R/cmd; touch ~/$R/cmd/END"; until ssh -n gpu02 "[ -e ~/$R/DONE ]"; do sleep 5; done
say "$RUN ended; read: bash $K/readprb.sh $RUN (own quantities, prbcost per arm, client numbers)"
